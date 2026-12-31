"""Merge grpo_direct and complete the apples-to-apples 4-variant evaluation (max_length=2048).

Re-runs only the 8 dog_kennels rows (previously right-truncated at max_length=1600)
for base/sft/sft_grpo at max_length=2048, runs full spider_test (n=100) and synthetic_ood
(n=50) for grpo_direct at max_length=2048, and recomputes all summary metrics and CIs.
"""

from __future__ import annotations

import json
import os

import yaml

from src.evals.run_eval import (
    classify_failure,
    gen_transformers,
    load_jsonl,
    score_predictions,
)
from src.prompts import parse_sql
from src.verifiers.sandbox import execution_accuracy
from src.verifiers.sql_checker import is_read_only, schema_valid, syntax_valid


def main() -> None:
    cfg = yaml.safe_load(open("configs/eval.yaml"))
    ev = json.load(open("reports/eval_preds.json"))
    ab = json.load(open("reports/ablation_results.json"))

    spider_rows = load_jsonl("data/spider_test_subset.jsonl")[:100]
    synth_rows = load_jsonl("data/test.jsonl")[:50]

    sp_payload = ev["suites"]["spider_test"]
    sy_payload = ev["suites"]["synthetic_ood"]

    # 1. Re-run the 8 dog_kennels rows (previously >1600 tok) for base, sft, sft_grpo at max_length=2048.
    dk_idx = [i for i, r in enumerate(spider_rows) if r["db_id"] == "dog_kennels"]
    dk_rows = [spider_rows[i] for i in dk_idx]
    print(f"Re-scoring {len(dk_rows)} dog_kennels rows at max_length=2048 for base/sft/sft_grpo...", flush=True)

    prior_models = {
        "base": "Qwen/Qwen3-1.7B",
        "sft": "checkpoints/sft_merged",
        "sft_grpo": "checkpoints/grpo_merged",
    }
    for vname, mpath in prior_models.items():
        if vname not in sp_payload["preds"]:
            continue
        p_dk, _, _ = gen_transformers(mpath, dk_rows, max_new=140, batch_size=2, enable_thinking=False)
        for pos, ridx in enumerate(dk_idx):
            comp = p_dk[pos]
            sp_payload["preds"][vname][ridx] = comp
            r = spider_rows[ridx]
            sql = parse_sql(comp)
            fc = 1 if (sql is not None and len(comp.strip()) <= 1500) else 0
            sv = 1 if (sql is not None and syntax_valid(sql)) else 0
            rov = 1 if (sql is not None and is_read_only(sql)) else 0
            scv = 1 if (sql is not None and schema_valid(sql, r["schema_ddl"])) else 0
            if sql is not None and rov == 1:
                exr = execution_accuracy(sql, r["sql"], r["db_path"])
                exv = int(exr.get("ex", 0))
                err = exr.get("error") or ""
            else:
                exv = 0
                err = "format error" if sql is None else "non-read-only"
            c = sp_payload["cases"][ridx]
            c[f"{vname}_sql"] = sql or ""
            c[f"{vname}_ex"] = exv
            c[f"{vname}_format"] = fc
            c[f"{vname}_syntax"] = sv
            c[f"{vname}_schema"] = scv
            c[f"{vname}_error"] = err
            c[f"{vname}_bucket"] = "" if exv == 1 else classify_failure(sql, r["sql"], err)

    # 2. Evaluate grpo_direct on full spider_test (n=100) and synthetic_ood (n=50).
    m_direct = "checkpoints/rlvr_direct_merged"
    print("Evaluating grpo_direct on spider_test (n=100)...", flush=True)
    sp_preds, sp_lats, sp_tps = gen_transformers(m_direct, spider_rows, max_new=140, batch_size=4, enable_thinking=False)
    print("Evaluating grpo_direct on synthetic_ood (n=50)...", flush=True)
    sy_preds, sy_lats, sy_tps = gen_transformers(m_direct, synth_rows, max_new=140, batch_size=4, enable_thinking=False)

    sp_payload["preds"]["grpo_direct"] = sp_preds
    sy_payload["preds"]["grpo_direct"] = sy_preds

    # Recompute exact summary metrics for all 4 variants across both suites (preserving prior latency stats where available).
    def rebuild_suite(sname, rows, payload, new_lats=None, new_tps=None):
        old_by_v = {r["variant"]: r for r in ab["suites"][sname]["results"]}
        new_results = []
        for v in cfg["variants"]:
            vname = v["name"]
            if vname not in payload["preds"]:
                continue
            preds = payload["preds"][vname]
            if vname == "grpo_direct":
                lats, tps = new_lats, new_tps
            else:
                old = old_by_v.get(vname, {})
                lats = [old.get("p50_latency_ms", 0.0)] * len(rows)
                tps = [old.get("throughput_tps_mean", 0.0)] * len(rows)
            summary, details = score_predictions(vname, v["backend"], v["model"], rows, preds, lats, tps, cfg)
            if vname != "grpo_direct" and vname in old_by_v:
                summary["p50_latency_ms"] = old_by_v[vname]["p50_latency_ms"]
                summary["p95_latency_ms"] = old_by_v[vname]["p95_latency_ms"]
                summary["throughput_tps_mean"] = old_by_v[vname].get("throughput_tps_mean", 0.0)
            new_results.append(summary)
            for c, d in zip(payload["cases"], details, strict=True):
                c[f"{vname}_sql"] = d["sql"] or ""
                c[f"{vname}_ex"] = d["ex"]
                c[f"{vname}_format"] = d["format"]
                c[f"{vname}_syntax"] = d["syntax"]
                c[f"{vname}_schema"] = d["schema"]
                c[f"{vname}_bucket"] = d["bucket"]
                c[f"{vname}_error"] = d["error"]
            print(
                f"  [{sname}] {vname}: EX={summary['ex_pct']:.2f}% {summary['ex_ci95']} "
                f"| fmt={summary['format_pct']:.1f}% | syn={summary['syntax_pct']:.1f}% "
                f"| ro={summary['read_only_pct']:.1f}% | sch={summary['schema_pct']:.1f}%",
                flush=True,
            )
        ab["suites"][sname]["results"] = new_results

    rebuild_suite("spider_test", spider_rows, sp_payload, sp_lats, sp_tps)
    rebuild_suite("synthetic_ood", synth_rows, sy_payload, sy_lats, sy_tps)
    ab["results"] = ab["suites"]["spider_test"]["results"]

    os.makedirs("reports", exist_ok=True)
    with open("reports/ablation_results.json", "w") as f:
        json.dump(ab, f, indent=2)
    with open("reports/eval_preds.json", "w") as f:
        json.dump(ev, f, indent=2)
    print("Updated reports/ablation_results.json and reports/eval_preds.json")


if __name__ == "__main__":
    main()
