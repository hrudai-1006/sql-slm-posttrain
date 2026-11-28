"""QLoRA SFT training via Unsloth/TRL."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
import yaml


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def dry_run(cfg, data_path="data/train_sft.jsonl"):
    from transformers import AutoTokenizer

    from src.prompts import build_chat_messages

    model_name = cfg["base_model"]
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
        text += "<sql>" + r["sql"] + "</sql>"
        enc = tok(text, return_tensors="pt")
        print("sample tokens:", enc["input_ids"].shape[1])
    print("[dry-run] tokenizer + prompt formatting OK")
    from src.verifiers.rewards import format_reward

    print("format_reward:", format_reward(["<sql>SELECT 1</sql>"]))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--data", default="data/train_sft.jsonl")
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

        tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
        model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.float16, device_map="mps")
        lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], target_modules=cfg["target_modules"], lora_dropout=cfg["lora_dropout"], bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
    else:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=cfg["base_model"],
                max_seq_length=cfg["max_seq_length"],
                load_in_4bit=True,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg["lora_r"],
                target_modules=cfg["target_modules"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                bias="none",
                use_gradient_checkpointing="unsloth",
            )
        except Exception as e:
            print("Unsloth unavailable, falling back:", e)
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
            tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
            model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map="auto")
            lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], target_modules=cfg["target_modules"], lora_dropout=cfg["lora_dropout"], bias="none", task_type="CAUSAL_LM")
            model = get_peft_model(model, lora)

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    def format_example(ex):
        from src.prompts import build_chat_messages

        msgs = build_chat_messages(ex["schema_ddl"], ex["sample_rows"], ex["question"])
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        text += "<sql>" + ex["sql"] + "</sql>"
        return {"text": text}

    ds = load_dataset("json", data_files=args.data, split="train")
    ds = ds.map(format_example)

    if use_mps:
        bf16 = False
        fp16 = False
    else:
        bf16 = torch.cuda.is_bf16_supported()
        fp16 = not bf16
    sft_cfg = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        eval_steps=cfg["eval_steps"],
        max_grad_norm=cfg["max_grad_norm"],
        max_steps=cfg.get("max_steps", -1),
        bf16=bf16,
        fp16=fp16,
        seed=cfg["seed"],
        dataset_text_field="text",
        max_length=cfg["max_seq_length"],
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=sft_cfg)
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    os.makedirs("reports", exist_ok=True)
    metrics = trainer.state.log_history
    with open("reports/sft_train_metrics.json", "w") as f:
        json.dump({"log_history": metrics}, f, indent=2)
    print("SFT done")


if __name__ == "__main__":
    main()