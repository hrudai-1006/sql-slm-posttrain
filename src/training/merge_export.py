"""Merge a LoRA adapter into its exact base model and export safetensors."""

from __future__ import annotations

import argparse
import os
import sys

import torch


def merge_adapter(
    base_model: str,
    adapter_dir: str,
    out_dir: str,
    dtype_name: str = "bfloat16",
) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        dtype_name
    ]
    print(f"Merging adapter {adapter_dir} onto base {base_model} ({dtype_name}, CPU)...")
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    merged = model.merge_and_unload()
    os.makedirs(out_dir, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    print(f"Merged model saved to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", default="checkpoints/grpo_adapter")
    parser.add_argument("--out", default="checkpoints/grpo_merged")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"[dry-run] would merge {args.adapter} onto {args.base} -> {args.out}")
        return 0
    if not os.path.exists(args.adapter):
        print(f"Adapter directory missing: {args.adapter}")
        sys.exit(1)
    merge_adapter(args.base, args.adapter, args.out, dtype_name=args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
