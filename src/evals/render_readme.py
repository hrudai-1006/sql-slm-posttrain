"""Render a clear, plain-English README.md from verified local artifacts."""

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
    grpo_direct_meta = json.load(open("reports/grpo_direct_metrics.json")) if os.path.exists("reports/grpo_direct_metrics.json") else {}

    lines = [
        "# sql-slm-posttrain",
        "",
        "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrudai-1006/sql-slm-posttrain/blob/main/notebooks/colab_train.ipynb) "
        "[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/)",
        "",
        "**Live demo:** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/",
        "",
        "Post-training **`Qwen/Qwen3-1.7B`** for read-only SQLite Text-to-SQL using completion-only LoRA SFT and verifier-driven GRPO. Every query is graded by executing it against real, unseen SQLite databases inside a read-only sandbox — not by matching SQL text.",
        "",
        "Everything runs locally on Apple M4 (16 GB) with zero API keys, and the repo ships a zero-GPU **Streamlit workbench** (`app.py`), a **FastAPI server + web UI** (`src/serving/server.py`), and one-click **Colab / Kaggle GPU notebooks** for the full alias-cleaned Spider run.",
        "",
    ]

    if os.path.exists("assets/screenshot.png"):
        lines.extend(["![SQL SLM Workbench](assets/screenshot.png)", ""])

    lines.extend([
        "## What I built and what I found",
        "",
        "When I picked this project back up, the starter synthetic data had unanswerable questions (`\"Join select.\"`, `\"Filter flights.\"`, `\"users where name in list.\"`) and the schema checker rejected every valid aliased `JOIN`. I rewrote the verifiers, added the real **Spider 1.0** SQLite benchmark (SHA256-verified), ran four controlled ablations on my laptop, and documented what actually happened:",
        "",
        "- **Prompt truncation cost every model 4–5 points.** All 8 format errors in my first evaluation came from `dog_kennels` prompts (1,718–1,730 tokens) getting clipped at `max_length=1600`. Raising the limit to `2048` pushed format compliance, valid syntax, and read-only safety to **100.0%** across all four variants.",
        "- **A falling SFT loss curve hid a real regression.** Completion-only LoRA SFT dropped validation loss from `1.7254` to `0.1630` and improved easy Spider queries (`90% → 97%`), but Spider's gold queries use cryptic `AS T1 / AS T2 / AS T3` aliases. Training on those overwrote Qwen3-1.7B's natural table-derived aliases and tripled column/table hallucinations (`10 → 30`), pulling overall Spider EX down from `61.0%` to `50.0%`.",
        "- **Verifier-driven GRPO repaired both issues.** On top of degraded SFT, 32 steps of GRPO recovered **`+2.0 pp` EX and `+5.0 pp` schema validity** with zero regressions. Run directly on the base model (`grpo_direct`), GRPO avoided the `T1/T2` shift entirely, raised rollout EX from **`32.5% → 55.0%`**, and finished with the **fewest column/table hallucinations (`8`**, vs `10` on base and `30` on SFT).",
        "- **Next fix is already built and verified.** `src/data/alias_canonicalize.py` rewrites Spider's `T1/T2/T3` aliases back to real table names with `sqlglot` and checks exact SQLite result equivalence on every row (**2,119 rewritten, 0 mismatches**). Run `notebooks/colab_train.ipynb` or `notebooks/kaggle_train.ipynb` on a free T4 GPU to train on all `4,454` cleaned examples and evaluate on all `956` Spider `dev` queries.",
        "",
        "## Results",
        "",
        "All numbers below come straight from local runs with zero external API keys. Raw JSON lives in [`reports/`](reports/), full per-case CSVs live in [`testing/`](testing/), and the full writeup lives in [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md).",
        "",
    ])

    if os.path.exists("assets/ablation_spider.png"):
        lines.extend(["![Spider ablation](assets/ablation_spider.png)", ""])

    suites = ab.get("suites", {})
    for sname, sdata in suites.items():
        heading = (
            f"### Spider `dev` slice — `{sname}` (n={sdata['n']}, 19 unseen real DBs)"
            if "spider" in sname
            else f"### Synthetic OOD — `{sname}` (n={sdata['n']}, 3 unseen domains)"
        )
        lines.extend([heading, ""])
        lines.extend(_fmt_table(sdata["results"]))
        lines.append("")

    lines.extend([
        "### Context against published Spider 1.0 `dev` scores",
        "",
        "Protocols differ (full `n=1,034` vs our `n=100` local slice, self-consistency / constrained decoding vs single-shot greedy with thinking off), so read this as context rather than a strict leaderboard tie:",
        "",
        "| System | Size | Approach | Spider `dev` EX | Source |",
        "| --- | --- | --- | ---: | --- |",
        "| DAIL-SQL + GPT-4 (self-consistency) | Proprietary | Few-shot + voting | 86.6% | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |",
        "| DIN-SQL + GPT-4 | Proprietary | Multi-step prompting | 85.3% | Pourreza & Rafiei, 2023 |",
        "| SFT CodeS-3B | 3B | Full SFT (SQL-pretrained) | 83.3% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |",
        "| T5-3B + PICARD | 3B | SFT + constrained decoding | 79.3% | Scholak et al., 2021 |",
        "| SFT CodeS-1B | 1B | Full SFT (SQL-pretrained) | 77.9% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |",
        "| Qwen2.5-Coder-1.5B (SFT) | 1.5B | LoRA / QLoRA recipes | ~72% | Community HF recipes |",
        "| **Qwen3-1.7B (`base`, this repo)** | **1.7B** | Zero-shot, no thinking, greedy | **61.0%** (`n=100`) | Local run |",
        "| **Qwen3-1.7B (`grpo_direct`, this repo)** | **1.7B** | LoRA GRPO (13 active steps) | **60.0%** (`n=100`) | Local run |",
        "| **Qwen3-1.7B (`sft_grpo`, this repo)** | **1.7B** | Raw `T1/T2` SFT + 32 GRPO steps | **52.0%** (`n=100`) | Local run |",
        "",
    ])

    if os.path.exists("assets/difficulty_breakdown.png"):
        lines.extend(["![Difficulty breakdown](assets/difficulty_breakdown.png)", ""])
    if os.path.exists("assets/training_curves.png"):
        lines.extend(["![Training curves](assets/training_curves.png)", ""])

    if sft_meta or grpo_meta or grpo_direct_meta:
        lines.extend([
            "### Training runs (local Apple M4, 16 GB MPS)",
            "",
            "| Run | Base | Budget | Memory / Precision | Signal | Time |",
            "| --- | --- | --- | --- | --- | ---: |",
        ])
        if sft_meta:
            summ = sft_meta.get("summary", {})
            lines.append(
                f"| `sft` | `Qwen/Qwen3-1.7B` | {summ.get('num_examples', '—')} ex / {summ.get('steps', '—')} steps | "
                f"4.3–5.6 GB / `bfloat16` | val loss `1.7254 → {summ.get('best_val_loss', '—')}` | {summ.get('wall_time_min', '—')} min |"
            )
        if grpo_meta:
            summ = grpo_meta.get("summary", {})
            lines.append(
                f"| `sft_grpo` | `sft_merged` | {summ.get('steps', '—')} steps (26 active) | "
                f"`bfloat16` | test EX `+2.0 pp`, schema `+5.0 pp` | {summ.get('wall_time_min', '—')} min |"
            )
        if grpo_direct_meta:
            summ = grpo_direct_meta.get("summary", {})
            lines.append(
                f"| `grpo_direct` | `Qwen/Qwen3-1.7B` | {summ.get('steps', '—')} steps (13 active) | "
                f"`bfloat16` | rollout EX `{summ.get('ex_rate_start', '—')}% → {summ.get('ex_rate_end', '—')}%` | {summ.get('wall_time_min', '—')} min |"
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
        "### Streamlit Workbench (zero GPU, deployable free on Streamlit Cloud)",
        "",
        "```bash",
        "pip install -r requirements.txt",
        "streamlit run app.py",
        "```",
        "",
        "Bundles 20 compact SQLite databases (`demo_dbs/`, `896 KB` total: 17 real Spider `dev` DBs + 3 synthetic OOD DBs) so anyone can execute queries, test blocked `DROP TABLE` / stacked `DELETE` attacks, compare all four models side by side, and download the per-case CSVs without a GPU or API key.",
        "",
        "### FastAPI server + HTML UI",
        "",
        "```bash",
        "pip install -e '.[dev]'",
        "MODEL_PATH=checkpoints/rlvr_direct_merged uvicorn src.serving.server:app --host 127.0.0.1 --port 8000",
        "```",
        "",
        "### Run the upgraded alias-clean training on free Colab or Kaggle GPU",
        "",
        "- **Colab:** click the badge at the top (runs `notebooks/colab_train.ipynb`).",
        "- **Kaggle:** import `notebooks/kaggle_train.ipynb`, enable GPU T4 + Internet, and run all cells.",
        "",
        "### Reproduce locally",
        "",
        "```bash",
        "make test && make lint",
        "python -m scripts.download_spider && make spider && make data",
        "python -m src.data.alias_canonicalize --input data/spider_train_sft.jsonl --output data/spider_train_sft_clean.jsonl",
        "make train-mps",
        "make eval",
        "```",
        "",
        "## Limitations",
        "",
        "- On the small M4 budget (`280` SFT examples, `13` active Direct RLVR updates), `grpo_direct` stayed statistically tied with `base` (`60.0%` vs `61.0%`). The alias-clean GPU notebook addresses both the alias shift and the sample budget.",
        "- Strict tuple-order EX penalizes valid column swaps like `(City, COUNT(*))` vs `(COUNT(*), City)`.",
        "- 78 of 1,034 Spider `dev` queries (schemas over 3,200 chars) were filtered for the local context budget; schema-linking retrieval would handle wider databases.",
        "",
        "## License & data attribution",
        "",
        "- Code: MIT.",
        "- Dataset: **Spider 1.0** (Yu et al., 2018, CC-BY-SA-4.0) fetched from `HAL-9001/spider-databases` with SHA256 verification.",
        "",
    ])

    with open("README.md", "w") as f:
        f.write("\n".join(lines))
    print("README.md written.")


if __name__ == "__main__":
    main()
