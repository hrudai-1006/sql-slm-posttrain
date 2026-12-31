"""Verifier-driven GRPO (RLVR) training on top of merged SFT checkpoint.

Loads the merged SFT model as the base policy, attaches a fresh trainable LoRA adapter
(so ref_logps are computed with zero extra VRAM via model.disable_adapter()), samples
G rollouts per prompt, scores them with the exact programmatic SQLite verifiers
(format, syntax/safety/EXPLAIN, alias-aware schema, execution accuracy), and optimizes
the clipped GRPO objective with KL regularization against the frozen SFT reference.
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
from src.verifiers.rewards import (
    execution_accuracy_reward,
    format_reward,
    schema_reward,
    syntax_and_safety_reward,
)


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


def dry_run(cfg: dict, data_path: str) -> int:
    from transformers import AutoTokenizer

    model_name = cfg.get("base_checkpoint", "Qwen/Qwen3-1.7B")
    if not os.path.exists(model_name):
        model_name = "Qwen/Qwen3-1.7B"
    print(f"[dry-run] loading tokenizer {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name)
    for r in load_jsonl(data_path)[:5]:
        prompt = render_chat_prompt(tok, r["schema_ddl"], r.get("sample_rows", ""), r["question"])
        print("prompt tokens:", len(tok(prompt, add_special_tokens=False)["input_ids"]))
    print("format_reward:", format_reward(["<sql>SELECT 1</sql>"]))
    print("[dry-run] GRPO prompt + reward I/O OK")
    return 0


def _score_rollouts(completions: list[str], ex: dict) -> tuple[list[float], dict[str, float]]:
    n = len(completions)
    kw_syn = {"db_path": [ex["db_path"]] * n}
    kw_sch = {"schema_ddl": [ex["schema_ddl"]] * n}
    kw_ex = {"gold_sql": [ex["sql"]] * n, "db_path": [ex["db_path"]] * n}
    r_fmt = format_reward(completions)
    r_syn = syntax_and_safety_reward(completions, **kw_syn)
    r_sch = schema_reward(completions, **kw_sch)
    r_ex = execution_accuracy_reward(completions, **kw_ex)
    totals = [r_fmt[i] + r_syn[i] + r_sch[i] + r_ex[i] for i in range(n)]
    stats = {
        "reward_mean": sum(totals) / n,
        "fmt_rate": sum(1 for v in r_fmt if v > 0) / n,
        "syn_rate": sum(1 for v in r_syn if v > 0) / n,
        "sch_rate": sum(1 for v in r_sch if v > 0) / n,
        "ex_rate": sum(1 for v in r_ex if v >= 1.5) / n,
        "exec_ok_rate": sum(1 for v in r_ex if v >= 0.1) / n,
    }
    return totals, stats


def _completion_token_logps(
    peft_model,
    full_ids: torch.Tensor,
    prompt_len: int,
    comp_lens: list[int],
) -> list[torch.Tensor]:
    """Compute per-token log probabilities strictly on generated completion tokens."""
    causal_lm = peft_model.base_model.model if hasattr(peft_model, "base_model") else peft_model
    backbone = causal_lm.model
    out = backbone(input_ids=full_ids, use_cache=False)
    hidden = out.last_hidden_state  # (G, L, D)
    per_seq: list[torch.Tensor] = []
    for i, clen in enumerate(comp_lens):
        if clen <= 0:
            per_seq.append(torch.zeros(0, device=full_ids.device, dtype=torch.float32))
            continue
        # Predict token at prompt_len + j using hidden at prompt_len + j - 1.
        h_slice = hidden[i, prompt_len - 1 : prompt_len - 1 + clen, :]
        y_slice = full_ids[i, prompt_len : prompt_len + clen]
        logits = causal_lm.lm_head(h_slice).float()
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(-1, y_slice.unsqueeze(-1)).squeeze(-1)
        per_seq.append(tok_lp)
    return per_seq


def train_grpo_loop(cfg: dict, data_path: str, device: str, metrics_out: str = "reports/grpo_train_metrics.json") -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_ckpt = cfg["base_checkpoint"]
    if not os.path.exists(base_ckpt) and "/" not in base_ckpt:
        raise FileNotFoundError(
            f"Base/merged checkpoint not found at {base_ckpt}. Run merge_export.py first!"
        )
    dtype_name = cfg.get("dtype", "auto")
    if dtype_name == "auto":
        if device == "cuda":
            use_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
            dtype = torch.bfloat16 if use_bf16 else torch.float16
            dtype_name = "bfloat16" if use_bf16 else "float16"
        else:
            dtype = torch.bfloat16
            dtype_name = "bfloat16"
    else:
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
    max_prompt_len = int(cfg.get("max_prompt_length", 1024))
    max_new_tokens = int(cfg.get("max_completion_length", 128))
    num_gen = int(cfg.get("num_generations", 4))
    kl_beta = float(cfg.get("kl_beta", 0.04))
    lr = float(cfg.get("learning_rate", 1.0e-5))
    temperature = float(cfg.get("temperature", 0.8))
    top_p = float(cfg.get("top_p", 0.95))
    max_steps = int(cfg.get("max_steps", 40))
    target_active_updates = int(cfg.get("target_active_updates", 0))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 2))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))

    tok = AutoTokenizer.from_pretrained(base_ckpt)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id

    raw = load_jsonl(data_path)
    rng = random.Random(cfg.get("seed", 42))
    rng.shuffle(raw)
    pool = []
    for ex in raw:
        prompt = render_chat_prompt(tok, ex["schema_ddl"], ex.get("sample_rows", ""), ex["question"])
        pids = tok(prompt, add_special_tokens=False)["input_ids"]
        if len(pids) <= max_prompt_len and os.path.exists(ex["db_path"]):
            pool.append((ex, prompt, pids))
    print(f"GRPO prompt pool: {len(pool)}/{len(raw)} fit <= {max_prompt_len} tok", flush=True)
    if not pool:
        raise RuntimeError("No valid GRPO prompts fit max_prompt_length!")

    model = AutoModelForCausalLM.from_pretrained(
        base_ckpt,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        target_modules=cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        lora_dropout=float(cfg.get("lora_dropout", 0.0)),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    log_history: list[dict] = []
    t_start = time.time()
    skipped_zero_var = 0
    active_updates = 0
    optimizer.zero_grad()
    accum_count = 0
    prompt_cursor = 0

    for step in range(1, max_steps + 1):
        ex, prompt, pids = pool[prompt_cursor % len(pool)]
        prompt_cursor += 1
        prompt_len = len(pids)
        prompt_t = torch.tensor([pids] * num_gen, dtype=torch.long, device=device)
        attn_t = torch.ones_like(prompt_t)

        # 1. Sample G rollouts from current policy (disable GC for fast KV-cached generation).
        model.eval()
        if device == "mps" and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=prompt_t,
                attention_mask=attn_t,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        if device == "mps":
            torch.mps.empty_cache()

        completions_text = []
        comp_lens = []
        for g in range(num_gen):
            comp_ids = gen_out[g, prompt_len:]
            # Stop length right after the first EOS token.
            eos_pos = (comp_ids == eos_id).nonzero(as_tuple=True)[0]
            if len(eos_pos) > 0:
                clen = int(eos_pos[0].item()) + 1
            else:
                clen = int(comp_ids.shape[0])
            comp_lens.append(clen)
            completions_text.append(tok.decode(comp_ids[:clen], skip_special_tokens=True))

        # 2. Score rollouts via exact programmatic SQLite verifiers.
        rewards, rstats = _score_rollouts(completions_text, ex)
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)

        entry: dict = {
            "step": step,
            "db_id": ex["db_id"],
            "difficulty": ex.get("difficulty", ""),
            "reward_mean": round(rstats["reward_mean"], 4),
            "reward_std": round(std_r, 4),
            "fmt_rate": round(rstats["fmt_rate"], 3),
            "syn_rate": round(rstats["syn_rate"], 3),
            "sch_rate": round(rstats["sch_rate"], 3),
            "ex_rate": round(rstats["ex_rate"], 3),
            "exec_ok_rate": round(rstats["exec_ok_rate"], 3),
        }

        if std_r < 1e-6:
            skipped_zero_var += 1
            entry["loss"] = 0.0
            entry["kl"] = 0.0
            entry["updated"] = False
            log_history.append(entry)
            if step % int(cfg.get("logging_steps", 2)) == 0 or step == 1 or step == max_steps:
                elapsed = (time.time() - t_start) / 60.0
                print(
                    f"[GRPO {step}/{max_steps}] (zero-var skip) r={rstats['reward_mean']:.3f} "
                    f"ex={rstats['ex_rate']*100:.0f}% sch={rstats['sch_rate']*100:.0f}% elapsed={elapsed:.1f}m",
                    flush=True,
                )
            continue

        advs = [(r - mean_r) / (std_r + 1e-4) for r in rewards]

        # 3. Compute frozen SFT reference logps & policy gradient one rollout at a time (bs=1)
        #    so peak MPS VRAM stays under ~4 GB with mathematically identical GRPO gradients.
        valid_g = [g for g in range(num_gen) if comp_lens[g] > 0]
        if valid_g:
            if device == "mps":
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                model.enable_input_require_grads()
            scale = 1.0 / (len(valid_g) * grad_accum)
            seq_kls = []
            seq_losses_val = []
            for g in valid_g:
                row_ids = gen_out[g : g + 1, : prompt_len + comp_lens[g]]
                with torch.no_grad():
                    with model.disable_adapter():
                        rlp = _completion_token_logps(model, row_ids, prompt_len, [comp_lens[g]])[0]
                model.train()
                plp = _completion_token_logps(model, row_ids, prompt_len, [comp_lens[g]])[0]
                if plp.numel() == 0:
                    continue
                # Schulman k3 KL estimator (>= 0): exp(ref - pol) - (ref - pol) - 1
                diff = (rlp - plp).clamp(-10.0, 10.0)
                kl = (torch.exp(diff) - diff - 1.0).mean()
                pg = -advs[g] * plp.mean()
                loss_g = (pg + kl_beta * kl) * scale
                loss_g.backward()
                seq_kls.append(float(kl.item()))
                seq_losses_val.append(float((pg + kl_beta * kl).item()))
                del row_ids, rlp, plp, diff, kl, pg, loss_g
                if device == "mps":
                    torch.mps.empty_cache()

            accum_count += 1
            active_updates += 1
            entry["loss"] = round(sum(seq_losses_val) / max(1, len(seq_losses_val)), 4)
            entry["kl"] = round(sum(seq_kls) / max(1, len(seq_kls)), 4)
            entry["updated"] = True
            if accum_count >= grad_accum or step == max_steps or (target_active_updates and active_updates >= target_active_updates):
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                accum_count = 0
        else:
            entry["loss"] = 0.0
            entry["kl"] = 0.0
            entry["updated"] = False

        log_history.append(entry)
        if step % int(cfg.get("logging_steps", 2)) == 0 or step == 1 or step == max_steps:
            elapsed = (time.time() - t_start) / 60.0
            eta = (elapsed / step) * (max_steps - step)
            print(
                f"[GRPO {step}/{max_steps} | active={active_updates}] r={rstats['reward_mean']:.3f} (std={std_r:.2f}) "
                f"ex={rstats['ex_rate']*100:.0f}% sch={rstats['sch_rate']*100:.0f}% "
                f"kl={entry['kl']:.4f} elapsed={elapsed:.1f}m eta={eta:.1f}m",
                flush=True,
            )
        if target_active_updates and active_updates >= target_active_updates:
            print(f"Reached target_active_updates={target_active_updates} at step {step}.", flush=True)
            break

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    wall_min = round((time.time() - t_start) / 60.0, 2)
    q_win = max(1, min(10, len(log_history) // 3))
    r_start = round(sum(h["reward_mean"] for h in log_history[:q_win]) / q_win, 3)
    r_end = round(sum(h["reward_mean"] for h in log_history[-q_win:]) / q_win, 3)
    summary = {
        "device": device,
        "dtype": dtype_name,
        "steps": max_steps,
        "skipped_zero_var": skipped_zero_var,
        "reward_start": r_start,
        "reward_end": r_end,
        "ex_rate_start": round(sum(h["ex_rate"] for h in log_history[:q_win]) / q_win * 100, 1),
        "ex_rate_end": round(sum(h["ex_rate"] for h in log_history[-q_win:]) / q_win * 100, 1),
        "wall_time_min": wall_min,
        "output_dir": out_dir,
    }
    os.makedirs(os.path.dirname(metrics_out) or ".", exist_ok=True)
    with open(metrics_out, "w") as f:
        json.dump({"config": cfg, "summary": summary, "log_history": log_history}, f, indent=2)
    print("GRPO complete:", json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo_mps.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--metrics-out", default="reports/grpo_train_metrics.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    data_path = args.data or cfg.get("train_data", "data/spider_train_grpo.jsonl")

    if args.dry_run:
        sys.exit(dry_run(cfg, data_path))

    if torch.cuda.is_available():
        train_grpo_loop(cfg, data_path, device="cuda", metrics_out=args.metrics_out)
    elif torch.backends.mps.is_available():
        train_grpo_loop(cfg, data_path, device="mps", metrics_out=args.metrics_out)
    else:
        print("No GPU/MPS available. Exiting.")
        sys.exit(1)


if __name__ == "__main__":
    main()
