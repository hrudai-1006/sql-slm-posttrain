"""Benchmark performance metrics."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from src.prompts import build_chat_messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/test.jsonl")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", default="reports/perf.json")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.data) if line.strip()][: args.n]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")
    model.eval()

    peak_mem = 0
    lats = []
    ttfts = []
    tps_list = []
    for r in rows:
        msgs = build_chat_messages(r["schema_ddl"], r["sample_rows"], r["question"])
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        pt = inputs["input_ids"].shape[1]
        t0 = time.time()
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        total = (time.time() - t0) * 1000
        comp_tokens = out[0].shape[0] - pt
        lats.append(total)
        ttfts.append(total)
        tps_list.append(comp_tokens / (total / 1000.0) if total > 0 else 0.0)
        if torch.cuda.is_available():
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 1e9)

    res = {
        "model": args.model,
        "n": len(rows),
        "p50_latency_ms": sorted(lats)[len(lats) // 2],
        "p95_latency_ms": sorted(lats)[int(0.95 * len(lats)) - 1],
        "ttft_ms_mean": sum(ttfts) / len(ttfts),
        "tokens_per_sec_mean": sum(tps_list) / len(tps_list),
        "peak_vram_gb": round(peak_mem, 3),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
