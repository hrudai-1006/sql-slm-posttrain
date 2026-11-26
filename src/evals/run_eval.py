"""Evaluate variants on frozen test set."""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import yaml

from src.prompts import build_chat_messages, parse_sql
from src.verifiers.sandbox import execution_accuracy
from src.verifiers.sql_checker import schema_valid, syntax_valid


def load_test(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def bootstrap_ci(values, n=1000, seed=42):
    rng = random.Random(seed)
    if not values:
        return 0.0, 0.0
    means = []
    for _ in range(n):
        sample = [rng.choice(values) for _ in range(len(values))]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def gen_transformers(model_path, rows, max_new=256):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()
    preds = []
    latencies = []
    ttfts = []
    for r in rows:
        msgs = build_chat_messages(r["schema_ddl"], r["sample_rows"], r["question"])
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        pt = inputs["input_ids"].shape[1]
        t0 = time.time()
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        total = (time.time() - t0) * 1000
        comp = tok.decode(out[0][pt:], skip_special_tokens=True)
        preds.append(comp)
        latencies.append(total)
        ttfts.append(total)
    return preds, latencies, ttfts


def gen_frontier(model_name, rows, client):
    import asyncio

    async def run():
        preds = []
        lats = []
        ttfts = []
        for r in rows:
            t0 = time.time()
            res = await client.generate_frontier(
                r["schema_ddl"], r["sample_rows"], r["question"], model_name
            )
            total = (time.time() - t0) * 1000
            preds.append(res.get("content", ""))
            lats.append(total)
            ttfts.append(total)
        return preds, lats, ttfts

    return asyncio.run(run())


def evaluate_variant(name, backend, model, rows, cfg):
    if backend == "transformers":
        if not os.path.exists(model) and "/" not in model:
            # could be hf id; try
            pass
        try:
            preds, lats, ttfts = gen_transformers(model, rows)
        except Exception as e:
            print(f"skip {name}: {e}")
            return None
    elif backend == "openai":
        from src.serving.client import UnifiedClient

        client = UnifiedClient()
        api_key = os.getenv("FRONTIER_API_KEY", "")
        if not api_key:
            print(f"skip {name}: no API key")
            return None
        try:
            preds, lats, ttfts = gen_frontier(model, rows, client)
        except Exception as e:
            print(f"skip {name}: {e}")
            return None
    else:
        return None

    ex_vals = []
    format_vals = []
    syntax_vals = []
    schema_vals = []
    for r, comp in zip(rows, preds, strict=False):
        sql = parse_sql(comp)
        fc = 1.0 if (sql is not None and len(comp.strip()) <= 1500) else 0.0
        sv = 1.0 if (sql is not None and syntax_valid(sql)) else 0.0
        scv = 1.0 if (sql is not None and schema_valid(sql, r["schema_ddl"])) else 0.0
        if sql is not None:
            exr = execution_accuracy(sql, r["sql"], r["db_path"])
            exv = float(exr.get("ex", 0))
        else:
            exv = 0.0
        format_vals.append(fc)
        syntax_vals.append(sv)
        schema_vals.append(scv)
        ex_vals.append(exv)

    def mean(x):
        return sum(x) / len(x) if x else 0.0

    lo, hi = bootstrap_ci(ex_vals, n=cfg.get("bootstrap_samples", 1000), seed=cfg.get("seed", 42))
    result = {
        "variant": name,
        "backend": backend,
        "model": model,
        "n": len(rows),
        "ex_pct": round(mean(ex_vals) * 100, 2),
        "ex_ci95": [round(lo * 100, 2), round(hi * 100, 2)],
        "format_pct": round(mean(format_vals) * 100, 2),
        "syntax_pct": round(mean(syntax_vals) * 100, 2),
        "schema_pct": round(mean(schema_vals) * 100, 2),
        "p50_latency_ms": round(sorted(lats)[len(lats) // 2], 2) if lats else 0.0,
        "p95_latency_ms": round(sorted(lats)[int(0.95 * len(lats)) - 1], 2) if lats else 0.0,
        "ttft_ms_mean": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "throughput_tps": None,
    }
    return result, preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--out", default="reports/ablation_results.json")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    # env substitution for model name
    fm = os.getenv("FRONTIER_MODEL_NAME", "gpt-5-mini")
    for v in cfg["variants"]:
        if isinstance(v.get("model"), str):
            v["model"] = v["model"].replace("${FRONTIER_MODEL_NAME}", fm)
    rows = load_test(cfg["test_path"])
    results = []
    preds_map = {}
    for v in cfg["variants"]:
        r = evaluate_variant(v["name"], v["backend"], v["model"], rows, cfg)
        if r is None:
            continue
        res, preds = r
        results.append(res)
        preds_map[v["name"]] = preds
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"results": results, "preds": preds_map}, f, indent=2)
    # save preds for failure analysis
    with open("reports/eval_preds.json", "w") as f:
        json.dump({"rows": rows, "preds": preds_map}, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
