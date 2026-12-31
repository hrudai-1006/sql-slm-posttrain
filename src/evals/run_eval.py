"""Evaluate model variants on frozen contamination-safe SQLite test suites."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter

import torch
import yaml

from src.prompts import parse_sql, render_chat_prompt
from src.verifiers.sandbox import execution_accuracy
from src.verifiers.sql_checker import is_read_only, schema_valid, syntax_valid


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def bootstrap_ci(values: list[float], n: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    if not values:
        return 0.0, 0.0
    k = len(values)
    means = []
    for _ in range(n):
        sample = [rng.choice(values) for _ in range(k)]
        means.append(sum(sample) / k)
    means.sort()
    return means[int(0.025 * n)], means[min(len(means) - 1, int(0.975 * n))]


def classify_failure(pred_sql: str | None, gold_sql: str, error: str | None) -> str:
    if pred_sql is None:
        return "Format / missing <sql> tag"
    if not is_read_only(pred_sql):
        return "Non-read-only / unsafe SQL"
    err = (error or "").lower()
    if "no such column" in err or "no such table" in err:
        return "Hallucinated column or table"
    if "ambiguous column" in err or "syntax" in err or "rejected" in err:
        return "Syntax or ambiguity error"
    if "timeout" in err:
        return "Execution timeout"
    g = gold_sql.lower()
    p = pred_sql.lower()
    if "join" in g and "join" not in p:
        return "Missed JOIN"
    if "join" in g or "join" in p:
        return "JOIN / multi-table logic error"
    if any(kw in g for kw in ("intersect", "union", "except")) or g.count("select") > 1:
        return "Subquery / set-op logic error"
    if "group by" in g or "having" in g:
        return "GROUP BY / HAVING / aggregation error"
    if "order by" in g or "limit" in g:
        return "ORDER BY / LIMIT / column mismatch"
    if "where" in g:
        return "WHERE filter / literal mismatch"
    return "Projection / semantic mismatch"


def gen_transformers(
    model_path: str,
    rows: list[dict],
    max_new: int = 160,
    batch_size: int = 4,
    enable_thinking: bool = False,
) -> tuple[list[str], list[float], list[float]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device = "cuda"
        use_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if use_bf16 else torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    # Sort indices by prompt length to minimize left-padding overhead, then restore order.
    prompts = [
        render_chat_prompt(
            tok,
            r["schema_ddl"],
            r.get("sample_rows", ""),
            r["question"],
            enable_thinking=enable_thinking,
        )
        for r in rows
    ]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    preds = [""] * len(rows)
    latencies = [0.0] * len(rows)
    tps_list = [0.0] * len(rows)

    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_prompts = [prompts[i] for i in batch_idx]
            enc = tok(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(device)
            prompt_len = enc["input_ids"].shape[1]
            t0 = time.perf_counter()
            out = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                use_cache=True,
            )
            if device == "mps":
                torch.mps.synchronize()
            elif device == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / len(batch_idx)
            for bpos, ridx in enumerate(batch_idx):
                gen_ids = out[bpos, prompt_len:]
                text = tok.decode(gen_ids, skip_special_tokens=True)
                preds[ridx] = text
                latencies[ridx] = per_item_ms
                n_tok = int((gen_ids != tok.pad_token_id).sum().item())
                tps_list[ridx] = n_tok / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
            if (start // batch_size + 1) % 5 == 0 or start + batch_size >= len(order):
                print(
                    f"  [{model_path}] {min(start + batch_size, len(order))}/{len(order)} done "
                    f"({per_item_ms:.0f} ms/ex)",
                    flush=True,
                )

    del model
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return preds, latencies, tps_list


def score_predictions(
    name: str,
    backend: str,
    model: str,
    rows: list[dict],
    preds: list[str],
    lats: list[float],
    tps_list: list[float],
    cfg: dict,
) -> tuple[dict, list[dict]]:
    ex_vals: list[float] = []
    fmt_vals: list[float] = []
    syn_vals: list[float] = []
    ro_vals: list[float] = []
    sch_vals: list[float] = []
    by_diff: dict[str, list[float]] = {}
    case_details: list[dict] = []

    for r, comp in zip(rows, preds, strict=False):
        sql = parse_sql(comp)
        fc = 1.0 if (sql is not None and len(comp.strip()) <= 1500) else 0.0
        sv = 1.0 if (sql is not None and syntax_valid(sql)) else 0.0
        rov = 1.0 if (sql is not None and is_read_only(sql)) else 0.0
        scv = 1.0 if (sql is not None and schema_valid(sql, r["schema_ddl"])) else 0.0
        err = None
        if sql is not None and rov == 1.0:
            exr = execution_accuracy(sql, r["sql"], r["db_path"])
            exv = float(exr.get("ex", 0))
            err = exr.get("error")
        else:
            exv = 0.0
            err = "format error" if sql is None else "non-read-only"
        fmt_vals.append(fc)
        syn_vals.append(sv)
        ro_vals.append(rov)
        sch_vals.append(scv)
        ex_vals.append(exv)
        diff = r.get("difficulty", "unknown")
        by_diff.setdefault(diff, []).append(exv)
        case_details.append(
            {
                "sql": sql,
                "raw": comp[:400],
                "ex": int(exv),
                "format": int(fc),
                "syntax": int(sv),
                "read_only": int(rov),
                "schema": int(scv),
                "error": err or "",
                "bucket": "" if exv == 1.0 else classify_failure(sql, r["sql"], err),
            }
        )

    def mean(x: list[float]) -> float:
        return sum(x) / len(x) if x else 0.0

    lo, hi = bootstrap_ci(ex_vals, n=cfg.get("bootstrap_samples", 1000), seed=cfg.get("seed", 42))
    sorted_lats = sorted(lats)
    summary = {
        "variant": name,
        "backend": backend,
        "model": model,
        "n": len(rows),
        "ex_pct": round(mean(ex_vals) * 100, 2),
        "ex_ci95": [round(lo * 100, 2), round(hi * 100, 2)],
        "format_pct": round(mean(fmt_vals) * 100, 2),
        "syntax_pct": round(mean(syn_vals) * 100, 2),
        "read_only_pct": round(mean(ro_vals) * 100, 2),
        "schema_pct": round(mean(sch_vals) * 100, 2),
        "by_difficulty": {
            d: {"n": len(vals), "ex_pct": round(mean(vals) * 100, 2)}
            for d, vals in sorted(by_diff.items())
        },
        "failure_buckets": dict(
            Counter(c["bucket"] for c in case_details if c["ex"] == 0).most_common()
        ),
        "p50_latency_ms": round(sorted_lats[len(sorted_lats) // 2], 2) if sorted_lats else 0.0,
        "p95_latency_ms": round(sorted_lats[max(0, int(0.95 * len(sorted_lats)) - 1)], 2)
        if sorted_lats
        else 0.0,
        "throughput_tps_mean": round(mean(tps_list), 2) if tps_list else 0.0,
    }
    return summary, case_details


def evaluate_suite(
    suite_name: str,
    test_path: str,
    variants: list[dict],
    cfg: dict,
    max_samples: int | None = None,
    batch_size: int = 4,
    max_new: int = 160,
    enable_thinking: bool = False,
) -> tuple[dict, dict]:
    rows = load_jsonl(test_path)
    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]
    print(f"\n=== Evaluating suite '{suite_name}' ({len(rows)} examples from {test_path}) ===", flush=True)

    results = []
    cases: list[dict] = [
        {
            "id": r.get("id", str(i)),
            "db_id": r.get("db_id", ""),
            "domain": r.get("domain", ""),
            "difficulty": r.get("difficulty", ""),
            "question": r["question"],
            "gold_sql": r["sql"],
        }
        for i, r in enumerate(rows)
    ]
    preds_map: dict[str, list[str]] = {}

    for v in variants:
        name = v["name"]
        backend = v["backend"]
        model = v["model"]
        if backend == "transformers":
            if not os.path.exists(model) and "/" not in model:
                print(f"skip {name}: local model path missing ({model})")
                continue
            # Also handle HF cache local paths safely
            preds, lats, tps_list = gen_transformers(
                model,
                rows,
                max_new=max_new,
                batch_size=batch_size,
                enable_thinking=enable_thinking,
            )
        elif backend == "openai":
            api_key = os.getenv("FRONTIER_API_KEY", "")
            if not api_key:
                print(f"skip {name}: no FRONTIER_API_KEY set")
                continue
            import asyncio

            from src.serving.client import UnifiedClient

            client = UnifiedClient()

            async def _run(m=model, cl=client):
                ps, ls = [], []
                for r in rows:
                    t0 = time.perf_counter()
                    res = await cl.generate_frontier(
                        r["schema_ddl"], r.get("sample_rows", ""), r["question"], m
                    )
                    ls.append((time.perf_counter() - t0) * 1000.0)
                    ps.append(res.get("content", ""))
                return ps, ls

            preds, lats = asyncio.run(_run())
            tps_list = [0.0] * len(preds)
        else:
            continue

        summary, details = score_predictions(name, backend, model, rows, preds, lats, tps_list, cfg)
        results.append(summary)
        preds_map[name] = preds
        for c, d in zip(cases, details, strict=True):
            c[f"{name}_sql"] = d["sql"] or ""
            c[f"{name}_ex"] = d["ex"]
            c[f"{name}_format"] = d["format"]
            c[f"{name}_syntax"] = d["syntax"]
            c[f"{name}_schema"] = d["schema"]
            c[f"{name}_bucket"] = d["bucket"]
            c[f"{name}_error"] = d["error"]
        print(
            f"  -> {name}: EX={summary['ex_pct']:.2f}% {summary['ex_ci95']} "
            f"| fmt={summary['format_pct']:.1f}% | syn={summary['syntax_pct']:.1f}% "
            f"| ro={summary['read_only_pct']:.1f}% | sch={summary['schema_pct']:.1f}% "
            f"| p50={summary['p50_latency_ms']:.0f}ms",
            flush=True,
        )

    return (
        {"suite": suite_name, "test_path": test_path, "n": len(rows), "results": results},
        {"suite": suite_name, "test_path": test_path, "rows": rows, "preds": preds_map, "cases": cases},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--out", default="reports/ablation_results.json")
    parser.add_argument("--preds-out", default="reports/eval_preds.json")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    fm = os.getenv("FRONTIER_MODEL_NAME", "")
    variants = []
    for v in cfg["variants"]:
        vv = dict(v)
        if isinstance(vv.get("model"), str) and fm:
            vv["model"] = vv["model"].replace("${FRONTIER_MODEL_NAME}", fm)
        variants.append(vv)

    batch_size = args.batch_size or cfg.get("batch_size", 4)
    max_new = args.max_new_tokens or cfg.get("max_new_tokens", 160)
    enable_thinking = bool(cfg.get("enable_thinking", False))

    suites_cfg = cfg.get("suites") or [
        {"name": "default", "test_path": cfg["test_path"], "max_samples": args.max_samples}
    ]
    all_suites: dict[str, dict] = {}
    all_preds: dict[str, dict] = {}
    for s in suites_cfg:
        sname = s["name"]
        ms = args.max_samples if args.max_samples is not None else s.get("max_samples")
        s_res, s_preds = evaluate_suite(
            sname,
            s["test_path"],
            variants,
            cfg,
            max_samples=ms,
            batch_size=batch_size,
            max_new=max_new,
            enable_thinking=enable_thinking,
        )
        all_suites[sname] = s_res
        all_preds[sname] = s_preds

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # Keep top-level "results" pointing at primary suite for backward compatibility.
    primary_name = suites_cfg[0]["name"]
    with open(args.out, "w") as f:
        json.dump(
            {
                "primary_suite": primary_name,
                "results": all_suites[primary_name]["results"],
                "suites": all_suites,
            },
            f,
            indent=2,
        )
    with open(args.preds_out, "w") as f:
        json.dump(
            {
                "primary_suite": primary_name,
                "suites": all_preds,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {args.out} and {args.preds_out}")


if __name__ == "__main__":
    main()
