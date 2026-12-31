# sql-slm-posttrain

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrudai-1006/sql-slm-posttrain/blob/main/notebooks/colab_train.ipynb) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/)

**Live demo:** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/

Post-training **`Qwen/Qwen3-1.7B`** for read-only SQLite Text-to-SQL using alias-canonicalized completion-only LoRA SFT and verifier-driven GRPO. Every query is graded by executing it inside a read-only SQLite sandbox across all **956 unseen Spider 1.0 `dev` queries** and **275 OOD synthetic queries** — zero API keys required.

![SQL SLM Workbench](assets/screenshot.png)

## Headline results

Trained on a free **Colab Tesla T4** in native `float16` (`23.02 min` SFT + `7.37 min` GRPO) and evaluated across **1,231 unseen queries** with zero DB overlap and zero 13-gram overlap on Spider:

- **Spider 1.0 `dev` (`n=956`, 19 unseen real DBs):** **`56.49%` → `61.61%` → `62.13%` EX** (`+5.64 pp`, **+54 net queries**, exact McNemar **`p = 0.000311`**).
- **Hard Spider queries (`n=258`):** **`32.56%` → `43.02%` → `43.80%` EX** (`+11.24 pp`).
- **Safety & format:** **`98.2%` → `99.9%` → `100.0%`** (`956/956` valid `<sql>` format, valid syntax, and read-only SQLite execution).
- **Error reduction:** `GROUP BY / HAVING` errors cut **55%** (`51 → 23`), subquery/set-op errors cut **35%** (`26 → 17`), missed `JOIN`s cut **22%** (`55 → 43`), format errors **100%** eliminated (`17 → 0`).
- **Latency:** p50 **`353 ms → 297 ms`** (**-15.9%**), p95 **`840 ms → 725 ms`** (**-13.7%**).
- **Out-of-distribution synthetic (`n=275`, 3 unseen domains):** **`93.09%` → `93.45%` → `93.82%` EX** (hard `85.48% → 87.90%`, p95 **`384 ms → 235 ms`**).

![Spider ablation](assets/ablation_spider.png)

### Spider `dev` — `spider_test` (n=956, 19 unseen real DBs)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 56.49 | [53.2, 59.7] | 98.22 | 98.22 | 98.22 | 94.25 | 353 | 840 |
| `sft_clean` | 61.61 | [58.3, 64.8] | 99.90 | 99.90 | 99.90 | 94.56 | 305 | 728 |
| `sft_clean_grpo` | **62.13** | [58.9, 65.4] | 100.00 | 100.00 | 100.00 | 94.46 | 297 | 725 |

### Synthetic OOD — `synthetic_ood` (n=275, 3 unseen domains)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 93.09 | [89.8, 96.0] | 100.00 | 100.00 | 100.00 | 98.91 | 242 | 384 |
| `sft_clean` | 93.45 | [90.5, 96.4] | 100.00 | 100.00 | 100.00 | 98.55 | 193 | 226 |
| `sft_clean_grpo` | **93.82** | [90.9, 96.7] | 100.00 | 100.00 | 100.00 | 98.55 | 193 | 235 |

### Context against published Spider 1.0 `dev` scores

Protocols differ (full `n=1,034` vs our `n=956` slice, self-consistency / constrained decoding vs single-shot greedy with thinking off), so read this as context rather than a strict leaderboard tie:

| System | Size | Approach | Spider `dev` EX | Source |
| --- | --- | --- | ---: | --- |
| DAIL-SQL + GPT-4 (self-consistency) | Proprietary | Few-shot + voting | 86.6% | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |
| DIN-SQL + GPT-4 | Proprietary | Multi-step prompting | 85.3% | Pourreza & Rafiei, 2023 |
| SFT CodeS-3B | 3B | Full SFT (SQL-pretrained) | 83.3% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| T5-3B + PICARD | 3B | SFT + constrained decoding | 79.3% | Scholak et al., 2021 |
| SFT CodeS-1B | 1B | Full SFT (SQL-pretrained) | 77.9% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| Qwen2.5-Coder-1.5B (SFT) | 1.5B | LoRA / QLoRA recipes | ~72% | Community HF recipes |
| **Qwen3-1.7B (`sft_clean_grpo`, this repo)** | **1.7B** | Alias-clean LoRA + GRPO, greedy | **62.13%** (`n=956`) | Verified Colab T4 run |
| **Qwen3-1.7B (`sft_clean`, this repo)** | **1.7B** | Alias-clean LoRA SFT, greedy | **61.61%** (`n=956`) | Verified Colab T4 run |
| **Qwen3-1.7B (`base`, this repo)** | **1.7B** | Zero-shot, no thinking, greedy | **56.49%** (`n=956`) | Verified Colab T4 run |

![Difficulty breakdown](assets/difficulty_breakdown.png)

![Training curves](assets/training_curves.png)

## What I debugged along the way

1. **Starter data & verifier bugs:** Replaced unanswerable synthetic questions (`"Join select."`, `"Filter flights."`) with unambiguous natural queries, fixed `sql_checker.schema_valid()` to resolve JOIN aliases/CTEs, and added a C-level SQLite read-only sandbox (`file:?mode=ro`, `PRAGMA query_only=ON`, `set_authorizer`, progress-handler timeout).
2. **Why raw Spider SFT initially failed (`61% → 50%` on M4 `n=100`):** Spider gold SQL uses cryptic `AS T1 / AS T2 / AS T3` aliases that overwrote Qwen3-1.7B's table-derived aliases and tripled column hallucinations (`10 → 30`). Writing `src/data/alias_canonicalize.py` (`sqlglot` AST rewrite + exact SQLite EX check: **2,119 rewritten, 0 mismatches**) flipped SFT from `-11 pp` to **`+5.12 pp` on all `956` queries**.
3. **T4 `bfloat16` software emulation (5.2× speedup):** PyTorch reported `bf16: True` on Tesla T4 (`462 min` ETA). Switching `resolve_dtype` to require `sm_80+` for `bf16` used native `float16` Tensor Cores and cut SFT to **`23.02 min`**.
4. **SQLite double-quoted literal bug in `schema_valid()`:** `155` passing queries from `sft_clean_grpo` used SQLite double-quoted string literals (e.g., `WHERE country = "France"`), which `sqlglot` parses as quoted identifiers. Fixing comparison RHS handling and re-scoring all three variants identically restored true schema validity (`94.25%` / `94.56%` / `94.46%`).

### Training runs (free Colab Tesla T4, native `float16`)

| Stage | Base | Budget | Memory / Precision | Signal | Wall Time |
| --- | --- | --- | --- | --- | ---: |
| `sft_clean` | `Qwen/Qwen3-1.7B` | 2000 ex / 125 steps | T4 / `float16` | val loss `1.4994 → 0.1694` | 23.02 min |
| `sft_clean_grpo` | `sft_clean_merged` | 78 steps (`40` active, `G=4`) | T4 / `float16` | `+5` net Spider EX, `+1` OOD, `100%` safe | 7.37 min |

### Contamination audit

| Suite | Train (ex / DBs) | Test (ex / DBs) | Shared DBs | Exact Q / SQL Leaks | 13-gram Hits | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Spider (`dev.json`) | 5054 / 107 | 956 / 19 | **0** | **0 / 0** | **0** | **PASS** |
| Synthetic OOD | 1245 / 60 | 275 / 30 | **0** | **0 / 0** | 18 (shared templates) | **PASS** |

## Try it yourself

- **Live Streamlit Workbench (zero GPU):** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/
- **Run locally:** `pip install -r requirements.txt && streamlit run app.py`
- **FastAPI server:** `MODEL_PATH=checkpoints/grpo_clean_merged uvicorn src.serving.server:app --host 127.0.0.1 --port 8000`
- **Reproduce on free Colab T4:** click the **Open In Colab** badge above (`notebooks/colab_train.ipynb`).
- **Tests & lint:** `make test && make lint` (`23/23` pytest passing, `0` ruff errors).

## Limitations & next steps

- Strict tuple-order EX penalizes valid column swaps like `(City, COUNT(*))` vs `(COUNT(*), City)`.
- Trained on `2,000` of `3,818` short (`<=1024` tok) alias-clean examples for `1` epoch to fit comfortably inside one free Colab T4 session; scaling to all `4,454` examples × `2–3` epochs + `200+` active GRPO updates on an L4/A100 is the clearest next gain.
- 78 of 1,034 Spider `dev` queries (schemas > 3,200 chars) were filtered for context length; schema-linking retrieval would handle wider enterprise databases.

## License & attribution

- Code: MIT. Dataset: **Spider 1.0** (Yu et al., 2018, CC-BY-SA-4.0), SHA256-verified archive.
