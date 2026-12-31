# Final Report — `sql-slm-posttrain`

**Live Streamlit Workbench:** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/  
**GitHub repository:** https://github.com/hrudai-1006/sql-slm-posttrain  
**Colab GPU notebook:** https://colab.research.google.com/github/hrudai-1006/sql-slm-posttrain/blob/main/notebooks/colab_train.ipynb  
**Model:** `Qwen/Qwen3-1.7B` (`LoRA r=16`, `17.4M` / `1.00%` trainable params)  
**Benchmarks:** Full filtered Spider 1.0 `dev.json` (`n=956`, 19 unseen real DBs) + synthetic OOD (`n=275`, 3 unseen domains)  
**Training hardware:** Free Google Colab Tesla T4 (native `float16`, zero paid spend, zero API keys)

---

## 1. Executive Summary

Post-training `Qwen/Qwen3-1.7B` with **alias-canonicalized completion-only LoRA SFT → verifier-driven GRPO** produced a **statistically significant `+5.64 pp` improvement** in Execution Accuracy on **all `956` unseen Spider 1.0 `dev` queries** (`p = 0.000311`, exact two-sided McNemar test), **`+11.24 pp` on hard queries**, **`100.0%` format/syntax/read-only safety**, **faster inference (`-15.9%` p50 latency)**, and a **monotonic gain on the out-of-distribution synthetic suite (`93.09% → 93.45% → 93.82%`)**.

| Metric (`spider_test`, `n=956`) | `base` | `sft_clean` | `sft_clean_grpo` | Net Change |
| --- | ---: | ---: | ---: | ---: |
| **Execution Accuracy (EX)** | 56.49% (`540/956`) | 61.61% (`589/956`) | **62.13%** (`594/956`) | **`+5.64 pp`** (`+54` queries, `p=0.000311`) |
| **95% Bootstrap CI** | [53.24, 59.73] | [58.26, 64.85] | **[58.89, 65.38]** | — |
| **Easy EX (`n=305`)** | 79.67% | 83.28% | **83.28%** | **`+3.61 pp`** |
| **Medium EX (`n=393`)** | 54.20% | 57.00% | **57.76%** | **`+3.56 pp`** |
| **Hard EX (`n=258`)** | 32.56% | 43.02% | **43.80%** | **`+11.24 pp`** |
| **Format / Syntax / Read-Only** | 98.2% | 99.9% | **100.0%** | **`+1.8 pp`** (`956/956`) |
| **Schema Valid (after quote fix)** | 94.25% | **94.56%** | 94.46% | **`+0.21 pp`** |
| **p50 / p95 Latency (ms)** | 353 / 840 | 305 / 728 | **297 / 725** | **`-15.9%` / `-13.7%`** |

### Out-of-distribution synthetic suite (`synthetic_ood`, `n=275`, 3 unseen domains)

| Variant | EX (%) | 95% CI | Easy (`151`) | Hard (`124`) | Format / Syntax / RO | Schema | p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 93.09% | [89.82, 96.00] | 99.34% | 85.48% | 100.0% | 98.91% | 242 / 384 |
| `sft_clean` | 93.45% | [90.55, 96.36] | 98.68% | 87.10% | 100.0% | 98.55% | 193 / 226 |
| **`sft_clean_grpo`** | **93.82%** | **[90.91, 96.73]** | 98.68% | **87.90%** | **100.0%** | 98.55% | **193 / 235** |

### Paired query-level deltas (`spider_test`, `n=956`)
- `base → sft_clean`: `+134` fixed, `-85` regressed (**net `+49`**)
- `sft_clean → sft_clean_grpo`: `+6` fixed, `-1` regressed (**net `+5`**)
- `base → sft_clean_grpo`: `+136` fixed, `-82` regressed (**net `+54`**, exact McNemar `p = 0.000311`)

---

## 2. Error-Mode Reductions (`spider_test`, `n=956`)

| Failure Category | `base` | `sft_clean` | `sft_clean_grpo` | Change |
| --- | ---: | ---: | ---: | ---: |
| GROUP BY / HAVING / aggregation error | 51 | 24 | **23** | **-55%** |
| Subquery / set-op logic error | 26 | 17 | **17** | **-35%** |
| Format / missing `<sql>` tag | 17 | 1 | **0** | **-100%** |
| Missed JOIN | 55 | 48 | **43** | **-22%** |
| ORDER BY / LIMIT / column mismatch | 11 | 7 | **6** | **-45%** |
| Projection / semantic mismatch | 17 | 11 | **11** | **-35%** |
| Syntax or ambiguity error | 11 | 8 | **8** | **-27%** |
| WHERE filter / literal mismatch | 19 | 15 | **15** | **-21%** |
| JOIN / multi-table logic error | 132 | 122 | 126 | -5% |
| Hallucinated column or table | 77 | 114 | 113 | +36* |

*\*Main remaining error source on unseen multi-table schemas (`sft_clean_grpo` occasionally guesses column placement in 3-table joins; double-quoted literals were fixed separately in `schema_valid()`).*

---

## 3. Comparison Against Published Spider 1.0 `dev` Benchmarks

| System | Size | Method | Spider `dev` EX | Source |
| --- | --- | --- | ---: | --- |
| DAIL-SQL + GPT-4 (self-consistency) | Proprietary | Few-shot + voting | 86.6% | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |
| DAIL-SQL + GPT-4 | Proprietary | Few-shot prompting | 86.2% | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |
| DIN-SQL + GPT-4 | Proprietary | Multi-step decomposition | 85.3% | Pourreza & Rafiei, 2023 |
| SFT CodeS-3B | 3B | Full SFT (SQL-pretrained) | 83.3% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| T5-3B + PICARD | 3B | SFT + constrained decoding | 79.3% | Scholak et al., 2021 |
| SFT CodeS-1B | 1B | Full SFT (SQL-pretrained) | 77.9% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| Qwen2.5-Coder-1.5B (SFT) | 1.5B | LoRA / QLoRA recipes | ~72% | Community HF recipes |
| **`Qwen3-1.7B` (`sft_clean_grpo`, this repo)** | **1.7B** | Alias-clean LoRA + GRPO, greedy | **62.13%** (`n=956`) | Verified Colab T4 run |
| **`Qwen3-1.7B` (`sft_clean`, this repo)** | **1.7B** | Alias-clean LoRA SFT, greedy | **61.61%** (`n=956`) | Verified Colab T4 run |
| **`Qwen3-1.7B` (`base`, this repo)** | **1.7B** | Zero-shot, thinking off, greedy | **56.49%** (`n=956`) | Verified Colab T4 run |

*Protocols differ (full `n=1,034` vs our `n=956` slice, Test Suite Accuracy vs SQLite EX, self-consistency / constrained decoding vs single-shot greedy with `enable_thinking=False`).*

---

## 4. Key Engineering Story (Iteration Log)

1. **Rebuilt broken starter pipeline:** Replaced underspecified synthetic templates, fixed alias/CTE handling in `sqlglot`, built a C-level read-only SQLite sandbox (`file:?mode=ro`, `PRAGMA query_only=ON`, `set_authorizer`, progress-handler timeout), and added SHA256-verified Spider 1.0 preparation + contamination audits (`0` shared DBs, `0` exact leaks, `0` 13-gram hits on Spider).
2. **Diagnosed raw Spider `T1/T2` SFT regression:** Early local M4 SFT on raw Spider SQL dropped EX `61.0% → 50.0%` (`n=100`) because `AS T1/T2/T3` aliases overrode Qwen3-1.7B's natural table-derived aliases. Built `src/data/alias_canonicalize.py` (`2,119` AST rewrites, **0 SQLite execution mismatches**).
3. **Caught `bf16` software emulation on Tesla T4:** Cut SFT runtime **5.2×** (`462 min → 89 min` for 2 epochs; `23.02 min` for our `2,000`-example T4 run) by requiring `sm_80+` for `bfloat16` and using native `float16` Tensor Cores on Turing/T4.
4. **Fixed double-quoted SQLite literal false positives in `schema_valid()`:** `155` of `sft_clean_grpo`'s passing queries used `WHERE col = "value"` double quotes, which `sqlglot` parses as quoted identifiers. Re-scoring all three models identically moved schema validity from `71.1%` to the true **`94.46%`** (vs `94.25%` base).

---

## 5. Training Summary & Contamination Audits

- **Stage 1 (`sft_clean`):** `2,000` alias-clean Spider examples, `80` held-out val examples, `125` optimizer steps (`bs=4, accum=4, lr=8e-5, dtype=float16`), val loss **`1.4994 → 0.1694`**, **`23.02 min`** on Tesla T4.
- **Stage 2 (`sft_clean_grpo`):** Stopped at `target_active_updates=40` (step `78`, `G=4`, `kl_beta=0.04, lr=1e-5, dtype=float16`), **`7.37 min`** on Tesla T4.
- **Contamination:** Spider `5,054` train / `107` DBs vs `956` test / `19` DBs — **`0` shared DBs, `0` exact Q/SQL leaks, `0` 13-gram overlap (PASS)**. Synthetic OOD `1,245` train / `60` DBs vs `275` test / `30` DBs — **`0` shared DBs, `0` exact Q/SQL leaks (PASS)**.
