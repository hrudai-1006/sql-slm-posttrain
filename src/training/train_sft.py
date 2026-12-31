"""Completion-only LoRA SFT training (batched CUDA + MPS memory-safe support).

Trains strictly on assistant completion tokens (<sql>...</sql><|im_end|>), masking
prompt and padding tokens with -100, and computes lm_head ONLY on completion positions.
Supports auto precision selection (float16 on Turing/T4, bfloat16 on Ampere+/L4/A100/MPS).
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


def resolve_dtype(dtype_name: str, device: str) -> tuple[torch.dtype, str]:
    if dtype_name == "auto":
        if device == "cuda":
            if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8:
                return torch.bfloat16, "bfloat16"
            return torch.float16, "float16"
        if device == "mps":
            return torch.bfloat16, "bfloat16"
        return torch.float32, "float32"
    mapping = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    return mapping[dtype_name], dtype_name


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
    for r in load_jsonl(data_path)[:5]:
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


def _collate_batch(
    items: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(inp) for inp, _ in items)
    bs = len(items)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, (inp, lbl) in enumerate(items):
        n = len(inp)
        input_ids[i, :n] = torch.tensor(inp, dtype=torch.long)
        attn_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbl, dtype=torch.long)
    return input_ids.to(device), attn_mask.to(device), labels.to(device)


def _compute_completion_only_loss(
    peft_model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute cross-entropy strictly on non-masked completion tokens."""
    causal_lm = peft_model.base_model.model if hasattr(peft_model, "base_model") else peft_model
    backbone = causal_lm.model
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    h_sel = hidden[mask]
    y_sel = shift_labels[mask]
    if y_sel.numel() == 0:
        return hidden.sum() * 0.0
    logits = causal_lm.lm_head(h_sel)
    return F.cross_entropy(logits.float(), y_sel)


def _eval_loss(
    peft_model,
    val_items: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: str,
    batch_size: int = 1,
) -> float:
    peft_model.eval()
    losses = []
    # Sort by length to reduce padding during eval.
    ordered = sorted(val_items, key=lambda pair: len(pair[0]))
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start : start + batch_size]
            x, m, y = _collate_batch(batch, pad_id, device)
            loss = _compute_completion_only_loss(peft_model, x, m, y)
            losses.append(float(loss.item()) * len(batch))
    peft_model.train()
    return sum(losses) / len(ordered) if ordered else float("nan")


def _make_length_grouped_batches(
    items: list[tuple[list[int], list[int]]],
    batch_size: int,
    rng: random.Random,
) -> list[list[tuple[list[int], list[int]]]]:
    if batch_size <= 1:
        order = list(items)
        rng.shuffle(order)
        return [[x] for x in order]
    # Group within shuffled mega-batches for minimal padding while preserving randomness.
    pool = list(items)
    rng.shuffle(pool)
    mega = batch_size * 32
    batches = []
    for i in range(0, len(pool), mega):
        chunk = sorted(pool[i : i + mega], key=lambda pair: len(pair[0]))
        for j in range(0, len(chunk), batch_size):
            batches.append(chunk[j : j + batch_size])
    rng.shuffle(batches)
    return batches


def train_mps_or_eager(cfg: dict, data_path: str, val_path: str | None, device: str) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype, dtype_name = resolve_dtype(cfg.get("dtype", "auto"), device)
    max_seq_len = int(cfg.get("max_seq_length", 1280))
    enable_thinking = bool(cfg.get("enable_thinking", False))
    batch_size = int(cfg.get("per_device_train_batch_size", 4 if device == "cuda" else 1))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 4 if device == "cuda" else 8))

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    raw_train = load_jsonl(data_path)
    rng = random.Random(cfg.get("seed", 42))
    rng.shuffle(raw_train)
    train_items = []
    skipped = 0
    max_ex = cfg.get("max_examples")
    for ex in raw_train:
        tok_item = tokenize_pair(tok, ex, max_seq_len, enable_thinking=enable_thinking)
        if tok_item is None:
            skipped += 1
            continue
        train_items.append(tok_item)
        if max_ex and len(train_items) >= int(max_ex):
            break

    val_items = []
    if val_path and os.path.exists(val_path):
        raw_val = load_jsonl(val_path)
        rng_val = random.Random(cfg.get("seed", 42))
        rng_val.shuffle(raw_val)
        max_val = int(cfg.get("max_val_examples", 80))
        for ex in raw_val:
            tok_item = tokenize_pair(tok, ex, max_seq_len, enable_thinking=enable_thinking)
            if tok_item is not None:
                val_items.append(tok_item)
            if len(val_items) >= max_val:
                break

    print(
        f"SFT device={device} dtype={dtype_name} bs={batch_size} accum={grad_accum} "
        f"| {len(train_items)} train (skipped {skipped} > {max_seq_len} tok), {len(val_items)} val",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    if bool(cfg.get("gradient_checkpointing", True)):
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

    epochs = int(cfg.get("num_train_epochs", 1))
    lr = float(cfg.get("learning_rate", 5.0e-5))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.06))
    logging_steps = int(cfg.get("logging_steps", 10))
    eval_steps = int(cfg.get("eval_steps", 50))
    max_steps_cfg = int(cfg.get("max_steps", -1))

    batches_per_epoch = math.ceil(len(train_items) / batch_size)
    total_opt_steps = max(1, math.ceil((batches_per_epoch * epochs) / grad_accum))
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

    eval_bs = min(4, batch_size) if device == "cuda" else 1
    best_val = float("inf")
    if val_items:
        v0 = _eval_loss(model, val_items, pad_id, device, batch_size=eval_bs)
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
        batches = _make_length_grouped_batches(train_items, batch_size, rng)
        for batch in batches:
            x, m, y = _collate_batch(batch, pad_id, device)
            loss = _compute_completion_only_loss(model, x, m, y)
            (loss / grad_accum).backward()
            running_loss += float(loss.item())
            del x, m, y, loss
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
                        f"[SFT step {opt_step}/{total_opt_steps}] ep={epoch+1} loss={avg_loss:.4f} "
                        f"lr={cur_lr:.2e} gnorm={float(grad_norm):.2f} elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )

                if val_items and (opt_step % eval_steps == 0 or opt_step == total_opt_steps):
                    vloss = _eval_loss(model, val_items, pad_id, device, batch_size=eval_bs)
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

    if not val_items or best_val == float("inf") or not os.path.exists(os.path.join(out_dir, "adapter_config.json")):
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)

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
    metrics_out = cfg.get("metrics_out", "reports/sft_train_metrics.json")
    os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
    with open(metrics_out, "w") as f:
        json.dump({"config": cfg, "summary": summary, "log_history": log_history}, f, indent=2)
    print("SFT complete:", json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft_mps.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-trl", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.metrics_out:
        cfg["metrics_out"] = args.metrics_out
    set_seed(int(cfg.get("seed", 42)))
    data_path = args.data or cfg.get("train_data", "data/spider_train_sft_clean.jsonl")
    val_path = args.val_data or cfg.get("val_data", "data/spider_val_clean.jsonl")

    if args.dry_run:
        sys.exit(dry_run(cfg, data_path))

    if torch.cuda.is_available():
        train_mps_or_eager(cfg, data_path, val_path, device="cuda")
    elif torch.backends.mps.is_available():
        train_mps_or_eager(cfg, data_path, val_path, device="mps")
    else:
        print("No GPU/MPS available. Exiting.")
        sys.exit(1)


if __name__ == "__main__":
    main()
