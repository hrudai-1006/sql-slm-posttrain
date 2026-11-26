"""Merge LoRA adapters and export."""

from __future__ import annotations

import argparse
import os
import sys

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="checkpoints/grpo_adapter")
    parser.add_argument("--out", default="checkpoints/grpo_merged")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"[dry-run] would merge {args.adapter} -> {args.out}")
        return 0
    if not torch.cuda.is_available() and not os.path.exists(args.adapter):
        print("Adapter or CUDA missing; skip.")
        sys.exit(1)
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    merged = model.merge_and_unload()
    os.makedirs(args.out, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print("merged to", args.out)
    return 0


if __name__ == "__main__":
    main()
