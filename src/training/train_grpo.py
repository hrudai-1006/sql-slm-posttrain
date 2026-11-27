"""Verifier-driven GRPO training."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
import yaml

from src.verifiers.rewards import (
    execution_accuracy_reward,
    format_reward,
    schema_reward,
    syntax_and_safety_reward,
)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def dry_run(cfg, data_path="data/train_grpo.jsonl"):
    from transformers import AutoTokenizer

    from src.prompts import build_chat_messages

    model_name = cfg.get("base_checkpoint", "Qwen/Qwen3-1.7B")
    if not os.path.exists(model_name):
        model_name = "Qwen/Qwen3-1.7B"
    print(f"[dry-run] loading tokenizer {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name)
    import json

    rows = []
    with open(data_path) as f:
        for i, line in enumerate(f):
            if i >= 5:
                break
            rows.append(json.loads(line))
    for r in rows:
        msgs = build_chat_messages(r["schema_ddl"], r["sample_rows"], r["question"])
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print("prompt tokens:", len(tok(text)["input_ids"]))
    rr = format_reward(["<sql>SELECT 1</sql>"])
    print("format_reward:", rr)
    print("[dry-run] GRPO prompt + reward I/O OK")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo.yaml")
    parser.add_argument("--data", default="data/train_grpo.jsonl")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    if args.dry_run:
        sys.exit(dry_run(cfg, args.data))

    use_cuda = torch.cuda.is_available()
    use_mps = (not use_cuda) and torch.backends.mps.is_available()
    if not use_cuda and not use_mps:
        print("No GPU available. Exiting.")
        sys.exit(1)

    if use_mps:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # load from sft adapter dir if exists else base
        base = cfg["base_checkpoint"] if os.path.exists(cfg["base_checkpoint"]) else "Qwen/Qwen3-1.7B"
        tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map="mps")
        lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
    else:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=cfg["base_checkpoint"],
                max_seq_length=cfg["max_seq_length"],
                load_in_4bit=True,
            )
            model = FastLanguageModel.get_peft_model(model, r=16, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], lora_alpha=32, lora_dropout=0.05, bias="none", use_gradient_checkpointing="unsloth")
        except Exception as e:
            print("Unsloth fallback:", e)
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            bnb = BitsAndBytesConfig(load_in_4bit=True)
            tokenizer = AutoTokenizer.from_pretrained(cfg["base_checkpoint"])
            model = AutoModelForCausalLM.from_pretrained(cfg["base_checkpoint"], quantization_config=bnb, device_map="auto")
            lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM")
            model = get_peft_model(model, lora)

    from datasets import load_dataset
    from trl import GRPOConfig, GRPOTrainer

    def to_prompt(ex):
        from src.prompts import build_chat_messages

        msgs = build_chat_messages(ex["schema_ddl"], ex["sample_rows"], ex["question"])
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return {
            "prompt": prompt,
            "gold_sql": ex["sql"],
            "schema_ddl": ex["schema_ddl"],
            "db_path": ex["db_path"],
        }

    ds = load_dataset("json", data_files=args.data, split="train")
    ds = ds.map(to_prompt)

    grpo_cfg = GRPOConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        num_generations=cfg["num_generations"],
        beta=cfg["kl_beta"],
        max_prompt_length=cfg["max_prompt_length"],
        max_completion_length=cfg["max_completion_length"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        seed=cfg["seed"],
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        reward_funcs=[format_reward, syntax_and_safety_reward, schema_reward, execution_accuracy_reward],
        args=grpo_cfg,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    os.makedirs("reports", exist_ok=True)
    with open("reports/grpo_train_metrics.json", "w") as f:
        json.dump({"log_history": trainer.state.log_history}, f, indent=2)
    print("GRPO done")


if __name__ == "__main__":
    main()