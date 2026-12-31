"""Render a clear, plain-English README.md from verified Colab GPU artifacts."""

from __future__ import annotations

import json
import os


def _fmt_table(results: list[dict]) -> list[str]:
    best_ex = max((r["ex_pct"] for r in results), default=0.0)
    lines = [
        "| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        ci = f"[{r['ex_ci95'][0]:.1f}, {r['ex_ci95'][1]:.1f}]"
        ex_str = f"**{r['ex_pct']:.2f}**" if r["ex_pct"] == best_ex else f"{r['ex_pct']:.2f}"
        lines.append(
            f"| `{r['variant']}` | {ex_str} | {ci} | {r['format_pct']:.2f} | "
            f"{r['syntax_pct']:.2f} | {r.get('read_only_pct', 0.0):.2f} | {r['schema_pct']:.2f} | "
            f"{r['p50_latency_ms']:.0f} | {r['p95_latency_ms']:.0f} |"
        )
    return lines


def main() -> None:
    ab = json.load(open("reports/ablation_results.json")) if os.path.exists("reports/ablation_results.json") else {}
    audit = json.load(open("reports/contamination_audit.json")) if os.path.exists("reports/contamination_audit.json") else {}
    audit_synth = json.load(open("reports/contamination_audit_synth.json")) if os.path.exists("reports/contamination_audit_synth.json") else {}
    sft_meta = json.load(open("reports/sft_train_metrics.json")) if os.path.exists("reports/sft_train_metrics.json") else {}
    grpo_meta = json.load(open("reports/grpo_train_metrics.json")) if os.path.exists("reports/grpo_train_metrics.json") else {}

    lines = [
        "# sql-slm-posttrain",
        "",
        "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrudai-1006/sql-slm-posttrain/blob/main/notebooks/colab_train.ipynb) "
        "[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/)",
        "",
        "**Live demo:** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/",
        "",
        "Post-training **`Qwen/Qwen3-1.7B`** for read-only SQLite Text-to-SQL using alias-canonicalized completion-only LoRA SFT and verifier-driven GRPO. Every query is graded by executing it inside a read-only SQLite sandbox across all **956 unseen Spider 1.0 `dev` queries** and **275 OOD synthetic queries** — zero API keys required.",
        "",
    ]

    if os.path.exists("assets/screenshot.png"):
        lines.extend(["![SQL SLM Workbench](assets/screenshot.png)", ""])

    lines.extend([
        "## Headline results",
        "",
        "Trained on a free **Colab Tesla T4** in native `float16` (`23.02 min` SFT + `7.37 min` GRPO) and evaluated across **1,231 unseen queries** with zero DB overlap and zero 13-gram overlap on Spider:",
        "",
        "- **Spider 1.0 `dev` (`n=956`, 19 unseen real DBs):** **`56.49%` → `61.61%` → `62.13%` EX** (`+5.64 pp`, **+54 net queries**, exact McNemar **`p = 0.000311`**).",
        "- **Hard Spider queries (`n=258`):** **`32.56%` → `43.02%` → `43.80%` EX** (`+11.24 pp`).",
        "- **Safety & format:** **`98.2%` → `99.9%` → `100.0%`** (`956/956` valid `<sql>` format, valid syntax, and read-only SQLite execution).",
        "- **Error reduction:** `GROUP BY / HAVING` errors cut **55%** (`51 → 23`), subquery/set-op errors cut **35%** (`26 → 17`), missed `JOIN`s cut **22%** (`55 → 43`), format errors **100%** eliminated (`17 → 0`).",
        "- **Latency:** p50 **`353 ms → 297 ms`** (**-15.9%**), p95 **`840 ms → 725 ms`** (**-13.7%**).",
        "- **Out-of-distribution synthetic (`n=275`, 3 unseen domains):** **`93.09%` → `93.45%` → `93.82%` EX** (hard `85.48% → 87.90%`, p95 **`384 ms → 235 ms`**).",
        "",
    ])

    if os.path.exists("assets/ablation_spider.png"):
        lines.extend(["![Spider ablation](assets/ablation_spider.png)", ""])

    suites = ab.get("suites", {})
    for sname, sdata in suites.items():
        heading = (
            f"### Spider `dev` — `{sname}` (n={sdata['n']}, 19 unseen real DBs)"
            if "spider" in sname
            else f"### Synthetic OOD — `{sname}` (n={sdata['n']}, 3 unseen domains)"
        )
        lines.extend([heading, ""])
        lines.extend(_fmt_table(sdata["results"]))
        lines.append("")

    lines.extend([
        "### Context against published Spider 1.0 `dev` scores",
        "",
        "Protocols differ (full `n=1,034` vs our `n=956` slice, self-consistency / constrained decoding vs single-shot greedy with thinking off), so read this as context rather than a strict leaderboard tie:",
        "",
        "| System | Size | Approach | Spider `dev` EX | Source |",
        "| --- | --- | --- | ---: | --- |",
        "| DAIL-SQL + GPT-4 (self-consistency) | Proprietary | Few-shot + voting | 86.6% | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |",
        "| DIN-SQL + GPT-4 | Proprietary | Multi-step prompting | 85.3% | Pourreza & Rafiei, 2023 |",
        "| SFT CodeS-3B | 3B | Full SFT (SQL-pretrained) | 83.3% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |",
        "| T5-3B + PICARD | 3B | SFT + constrained decoding | 79.3% | Scholak et al., 2021 |",
        "| SFT CodeS-1B | 1B | Full SFT (SQL-pretrained) | 77.9% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |",
        "| Qwen2.5-Coder-1.5B (SFT) | 1.5B | LoRA / QLoRA recipes | ~72% | Community HF recipes |",
        "| **Qwen3-1.7B (`sft_clean_grpo`, this repo)** | **1.7B** | Alias-clean LoRA + GRPO, greedy | **62.13%** (`n=956`) | Verified Colab T4 run |",
        "| **Qwen3-1.7B (`sft_clean`, this repo)** | **1.7B** | Alias-clean LoRA SFT, greedy | **61.61%** (`n=956`) | Verified Colab T4 run |",
        "| **Qwen3-1.7B (`base`, this repo)** | **1.7B** | Zero-shot, no thinking, greedy | **56.49%** (`n=956`) | Verified Colab T4 run |",
        "",
    ])

    if os.path.exists("assets/difficulty_breakdown.png"):
        lines.extend(["![Difficulty breakdown](assets/difficulty_breakdown.png)", ""])
    if os.path.exists("assets/training_curves.png"):
        lines.extend(["![Training curves](assets/training_curves.png)", ""])

    lines.extend([
        "## What I debugged along the way",
        "",
        "1. **Starter data & verifier bugs:** Replaced unanswerable synthetic questions (`\"Join select.\"`, `\"Filter flights.\"`) with unambiguous natural queries, fixed `sql_checker.schema_valid()` to resolve JOIN aliases/CTEs, and added a C-level SQLite read-only sandbox (`file:?mode=ro`, `PRAGMA query_only=ON`, `set_authorizer`, progress-handler timeout).",
        "2. **Why raw Spider SFT initially failed (`61% → 50%` on M4 `n=100`):** Spider gold SQL uses cryptic `AS T1 / AS T2 / AS T3` aliases that overwrote Qwen3-1.7B's table-derived aliases and tripled column hallucinations (`10 → 30`). Writing `src/data/alias_canonicalize.py` (`sqlglot` AST rewrite + exact SQLite EX check: **2,119 rewritten, 0 mismatches**) flipped SFT from `-11 pp` to **`+5.12 pp` on all `956` queries**.",
        "3. **T4 `bfloat16` software emulation (5.2× speedup):** PyTorch reported `bf16: True` on Tesla T4 (`462 min` ETA). Switching `resolve_dtype` to require `sm_80+` for `bf16` used native `float16` Tensor Cores and cut SFT to **`23.02 min`**.",
        "4. **SQLite double-quoted literal bug in `schema_valid()`:** `155` passing queries from `sft_clean_grpo` used SQLite double-quoted string literals (e.g., `WHERE country = \"France\"`), which `sqlglot` parses as quoted identifiers. Fixing comparison RHS handling and re-scoring all three variants identically restored true schema validity (`94.25%` / `94.56%` / `94.46%`).",
        "",
    ])

    if sft_meta or grpo_meta:
        lines.extend([
            "### Training runs (free Colab Tesla T4, native `float16`)",
            "",
            "| Stage | Base | Budget | Memory / Precision | Signal | Wall Time |",
            "| --- | --- | --- | --- | --- | ---: |",
        ])
        if sft_meta:
            summ = sft_meta.get("summary", {})
            lines.append(
                f"| `sft_clean` | `Qwen/Qwen3-1.7B` | {summ.get('num_examples', '—')} ex / {summ.get('steps', '—')} steps | "
                f"T4 / `{summ.get('dtype', 'float16')}` | val loss `1.4994 → {summ.get('best_val_loss', '—')}` | {summ.get('wall_time_min', '—')} min |"
            )
        if grpo_meta:
            summ = grpo_meta.get("summary", {})
            lines.append(
                f"| `sft_clean_grpo` | `sft_clean_merged` | 78 steps (`40` active, `G=4`) | "
                f"T4 / `{summ.get('dtype', 'float16')}` | `+5` net Spider EX, `+1` OOD, `100%` safe | {summ.get('wall_time_min', '—')} min |"
            )
        lines.append("")

    if audit or audit_synth:
        lines.extend([
            "### Contamination audit",
            "",
            "| Suite | Train (ex / DBs) | Test (ex / DBs) | Shared DBs | Exact Q / SQL Leaks | 13-gram Hits | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        if audit:
            lines.append(
                f"| Spider (`dev.json`) | {audit['train_examples']} / {audit['train_dbs']} | "
                f"{audit['test_examples']} / {audit['test_dbs']} | **{audit['shared_db_schemas']}** | "
                f"**{audit['exact_question_leaks']} / {audit['exact_sql_leaks']}** | "
                f"**{audit['test_examples_with_13gram_overlap']}** | **{'PASS' if audit['pass'] else 'FAIL'}** |"
            )
        if audit_synth:
            lines.append(
                f"| Synthetic OOD | {audit_synth['train_examples']} / {audit_synth['train_dbs']} | "
                f"{audit_synth['test_examples']} / {audit_synth['test_dbs']} | **{audit_synth['shared_db_schemas']}** | "
                f"**{audit_synth['exact_question_leaks']} / {audit_synth['exact_sql_leaks']}** | "
                f"{audit_synth['test_examples_with_13gram_overlap']} (shared templates) | **{'PASS' if audit_synth['pass'] else 'FAIL'}** |"
            )
        lines.append("")

    lines.extend([
        "## Try it yourself",
        "",
        "- **Live Streamlit Workbench (zero GPU):** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/",
        "- **Run locally:** `pip install -r requirements.txt && streamlit run app.py`",
        "- **FastAPI server:** `MODEL_PATH=checkpoints/grpo_clean_merged uvicorn src.serving.server:app --host 127.0.0.1 --port 8000`",
        "- **Reproduce on free Colab T4:** click the **Open In Colab** badge above (`notebooks/colab_train.ipynb`).",
        "- **Tests & lint:** `make test && make lint` (`23/23` pytest passing, `0` ruff errors).",
        "",
        "## Limitations & next steps",
        "",
        "- Strict tuple-order EX penalizes valid column swaps like `(City, COUNT(*))` vs `(COUNT(*), City)`.",
        "- Trained on `2,000` of `3,818` short (`<=1024` tok) alias-clean examples for `1` epoch to fit comfortably inside one free Colab T4 session; scaling to all `4,454` examples × `2–3` epochs + `200+` active GRPO updates on an L4/A100 is the clearest next gain.",
        "- 78 of 1,034 Spider `dev` queries (schemas > 3,200 chars) were filtered for context length; schema-linking retrieval would handle wider enterprise databases.",
        "",
        "## License & attribution",
        "",
        "- Code: MIT. Dataset: **Spider 1.0** (Yu et al., 2018, CC-BY-SA-4.0), SHA256-verified archive.",
        "",
    ])

    with open("README.md", "w") as f:
        f.write("\n".join(lines))
    print("README.md written.")


if __name__ == "__main__":
    main()
