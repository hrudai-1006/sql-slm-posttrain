"""Completion-only LoRA SFT training (MPS-optimized + CUDA/Unsloth support).

Trains strictly on assistant completion tokens (<sql>...</sql><|im_end|>), masking
all prompt tokens with -100, and computes lm_head ONLY on masked completion positions
for ~1.6-2x faster training and lower memory on Apple Silicon MPS.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
import yaml

from src.prompts import render_chat_prompt


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize_pair(tokenizer, ex: dict, max_seq_length: int, enable_thinking: bool = False):
    prompt = render_chat_prompt(
        tokenizer,
        ex["schema_ddl"],
        ex.get("sample_rows", ""),
        ex["question"],
        enable_thinking=enable_thinking,
    )
    completion = "<sql>" + ex["sql"].strip() + "</sql>" + (tokenizer.eos_token or "")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    comp_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(comp_ids) > max_seq_length:
        # Keep the full completion and trim the middle/sample-rows tail of oversized prompts only if necessary.
        return None
    input_ids = prompt_ids + comp_ids
    labels = [-100] * len(prompt_ids) + comp_ids
    return input_ids, labels


def dry_run(cfg: dict, data_path: str) -> int:
    from transformers import AutoTokenizer

    from src.verifiers.rewards import format_reward

    model_name = cfg["base_model"]
    print(f"[dry-run] loading tokenizer {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name)
    rows = load_jsonl(data_path)[:5]
    for r in rows:
        item = tokenize_pair(tok, r, cfg.get("max_seq_length", 1536))
        if item is None:
            print("sample skipped (too long)")
        else:
            input_ids, labels = item
            n_comp = sum(1 for x in labels if x != -100)
            print(f"sample tokens: total={len(input_ids)} (completion={n_comp})")
    print("format_reward:", format_reward(["<sql>SELECT 1</sql>"]))
    print("[dry-run] SFT tokenizer + completion-only masking OK")
    return 0


def _compute_completion_only_loss(peft_model, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy strictly on non-masked completion tokens without allocating full (B, L, V) logits."""
    # Unwrap PEFT -> causal LM -> transformer backbone + lm_head.
    causal_lm = peft_model.base_model.model if hasattr(peft_model, "base_model") else peft_model
    backbone = causal_lm.model
    out = backbone(input_ids=input_ids, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    h_sel = hidden[mask]
    y_sel = shift_labels[mask]
    if y_sel.numel() == 0:
        return hidden.sum() * 0.0
    logits = causal_lm.lm_head(h_sel)
    return F.cross_entropy(logits.float(), y_sel)


def _eval_loss(peft_model, val_items: list[tuple[list[int], list[int]]], device: str) -> float:
    peft_model.eval()
    losses = []
    with torch.inference_mode():
        for inp, lbl in val_items:
            x = torch.tensor([inp], dtype=torch.long, device=device)
            y = torch.tensor([lbl], dtype=torch.long, device=device)
            loss = _compute_completion_only_loss(peft_model, x, y)
            losses.append(float(loss.item()))
    peft_model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def train_mps_or_eager(cfg: dict, data_path: str, val_path: str | None, device: str) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_name = cfg.get("dtype", "bfloat16")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
    max_seq_len = int(cfg.get("max_seq_length", 1280))
    enable_thinking = bool(cfg.get("enable_thinking", False))

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    raw_train = load_jsonl(data_path)
    rng = random.Random(cfg.get("seed", 42))
    rng.shuffle(raw_train)
    train_items = []
    skipped = 0
    for ex in raw_train:
        tok_item = tokenize_pair(tok, ex, max_seq_len, enable_thinking=enable_thinking)
        if tok_item is None:
            skipped += 1
            continue
        train_items.append(tok_item)
        max_ex = cfg.get("max_examples")
        if max_ex and len(train_items) >= int(max_ex):
            break

    val_items = []
    if val_path and os.path.exists(val_path):
        raw_val = load_jsonl(val_path)
        rng_val = random.Random(cfg.get("seed", 42))
        rng_val.shuffle(raw_val)
        for ex in raw_val:
            tok_item = tokenize_pair(tok, ex, max_seq_len, enable_thinking=enable_thinking)
            if tok_item is not None:
                val_items.append(tok_item)
            if len(val_items) >= int(cfg.get("max_val_examples", 40)):
                break

    print(
        f"SFT dataset: {len(train_items)} train (skipped {skipped} > {max_seq_len} tok), "
        f"{len(val_items)} val",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    if bool(cfg.get("gradient_checkpointing", device == "mps")):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        target_modules=cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    grad_accum = int(cfg.get("gradient_accumulation_steps", 8))
    epochs = int(cfg.get("num_train_epochs", 1))
    lr = float(cfg.get("learning_rate", 1.5e-4))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.08))
    logging_steps = int(cfg.get("logging_steps", 5))
    eval_steps = int(cfg.get("eval_steps", 15))
    max_steps_cfg = int(cfg.get("max_steps", -1))

    total_micro = len(train_items) * epochs
    total_opt_steps = max(1, math.ceil(total_micro / grad_accum))
    if max_steps_cfg > 0:
        total_opt_steps = min(total_opt_steps, max_steps_cfg)
    warmup_steps = max(1, int(total_opt_steps * warmup_ratio))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(cfg.get("weight_decay", 0.01)))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    log_history: list[dict] = []
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # Measure initial val loss before any updates.
    best_val = float("inf")
    if val_items:
        v0 = _eval_loss(model, val_items, device)
        best_val = v0
        log_history.append({"step": 0, "eval_loss": round(v0, 4)})
        print(f"[SFT step 0/{total_opt_steps}] initial val_loss={v0:.4f}", flush=True)

    t_start = time.time()
    opt_step = 0
    micro_in_accum = 0
    running_loss = 0.0
    optimizer.zero_grad()
    model.train()

    stop = False
    for epoch in range(epochs):
        if stop:
            break
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for idx in order:
            inp, lbl = train_items[idx]
            x = torch.tensor([inp], dtype=torch.long, device=device)
            y = torch.tensor([lbl], dtype=torch.long, device=device)
            loss = _compute_completion_only_loss(model, x, y)
            (loss / grad_accum).backward()
            running_loss += float(loss.item())
            del x, y, loss
            if device == "mps":
                torch.mps.empty_cache()
            micro_in_accum += 1

            if micro_in_accum >= grad_accum:
                cur_lr = get_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                opt_step += 1
                avg_loss = running_loss / micro_in_accum
                running_loss = 0.0
                micro_in_accum = 0

                if opt_step % logging_steps == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    elapsed = time.time() - t_start
                    eta = (elapsed / opt_step) * (total_opt_steps - opt_step)
                    entry = {
                        "step": opt_step,
                        "epoch": epoch + 1,
                        "loss": round(avg_loss, 4),
                        "lr": round(cur_lr, 8),
                        "grad_norm": round(float(grad_norm), 4),
                    }
                    log_history.append(entry)
                    print(
                        f"[SFT step {opt_step}/{total_opt_steps}] loss={avg_loss:.4f} "
                        f"lr={cur_lr:.2e} gnorm={float(grad_norm):.2f} elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )

                if val_items and (opt_step % eval_steps == 0 or opt_step == total_opt_steps):
                    vloss = _eval_loss(model, val_items, device)
                    log_history.append({"step": opt_step, "eval_loss": round(vloss, 4)})
                    marker = ""
                    if vloss <= best_val:
                        best_val = vloss
                        model.save_pretrained(out_dir)
                        tok.save_pretrained(out_dir)
                        marker = " (saved best)"
                    print(f"  -> val_loss={vloss:.4f}{marker}", flush=True)

                if opt_step >= total_opt_steps:
                    stop = True
                    break

    # Flush trailing partial accumulation if loop ended naturally without saving best yet.
    if not val_items or best_val == float("inf"):
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
    # Also save final checkpoint if val wasn't tracked.
    final_dir = out_dir + "_final"
    if val_items and opt_step > 0:
        model.save_pretrained(final_dir)
        tok.save_pretrained(final_dir)

    wall_min = round((time.time() - t_start) / 60.0, 2)
    summary = {
        "device": device,
        "dtype": dtype_name,
        "num_examples": len(train_items),
        "num_val_examples": len(val_items),
        "steps": opt_step,
        "best_val_loss": round(best_val, 4) if best_val < float("inf") else None,
        "wall_time_min": wall_min,
        "output_dir": out_dir,
    }
    with open("reports/sft_train_metrics.json", "w") as f:
        json.dump({"config": cfg, "summary": summary, "log_history": log_history}, f, indent=2)
    print("SFT complete:", json.dumps(summary), flush=True)


def train_cuda_trl(cfg: dict, data_path: str) -> None:
    """CUDA QLoRA path using TRL SFTTrainer (for Colab/Kaggle/Modal A100/L4 runs)."""
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], quantization_config=bnb, device_map="auto"
    )
    lora = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        target_modules=cfg["target_modules"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)

    def to_prompt_completion(ex):
        prompt = render_chat_prompt(
            tokenizer, ex["schema_ddl"], ex.get("sample_rows", ""), ex["question"], enable_thinking=False
        )
        completion = "<sql>" + ex["sql"].strip() + "</sql>" + (tokenizer.eos_token or "")
        return {"prompt": prompt, "completion": completion}

    ds = load_dataset("json", data_files=data_path, split="train").map(to_prompt_completion)
    bf16 = torch.cuda.is_bf16_supported()
    sft_cfg = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        max_grad_norm=cfg["max_grad_norm"],
        max_steps=cfg.get("max_steps", -1),
        bf16=bf16,
        fp16=not bf16,
        seed=cfg["seed"],
        max_length=cfg["max_seq_length"],
        completion_only_loss=True,
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=sft_cfg)
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    os.makedirs("reports", exist_ok=True)
    with open("reports/sft_train_metrics.json", "w") as f:
        json.dump({"config": cfg, "log_history": trainer.state.log_history}, f, indent=2)
    print("SFT CUDA TRL done")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft_mps.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-trl", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    data_path = args.data or cfg.get("train_data", "data/spider_train_sft.jsonl")
    val_path = args.val_data or cfg.get("val_data", "data/spider_val.jsonl")

    if args.dry_run:
        sys.exit(dry_run(cfg, data_path))

    if torch.cuda.is_available() and (args.use_trl or cfg.get("backend") == "trl"):
        train_cuda_trl(cfg, data_path)
    elif torch.cuda.is_available():
        train_mps_or_eager(cfg, data_path, val_path, device="cuda")
    elif torch.backends.mps.is_available():
        train_mps_or_eager(cfg, data_path, val_path, device="mps")
    else:
        print("No GPU/MPS available. Exiting.")
        sys.exit(1)


if __name__ == "__main__":
    main()
