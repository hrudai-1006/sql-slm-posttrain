# Final Report — `sql-slm-posttrain`

**Model:** `Qwen/Qwen3-1.7B` (post-trained with completion-only LoRA SFT and verifier-driven GRPO)  
**Primary benchmark:** Official Spider 1.0 `dev.json` SQLite databases (CC-BY-SA-4.0, SHA256 verified)  
**Live Streamlit demo:** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/  
**Secondary benchmark:** Rewritten, unambiguous synthetic OOD suite (`retail`, `education`, `travel`)  
**Hardware used for completed runs:** Local Apple M4 (16 GB RAM, MPS, zero API keys, zero cloud spend)

---

## 1. Executive Summary

I built and ran a full post-training, verification, evaluation, and serving pipeline for narrow Text-to-SQL on `Qwen/Qwen3-1.7B`. Instead of stopping at a green loss curve, I evaluated every checkpoint by actually executing generated SQL against unseen SQLite databases inside a read-only sandbox.

**What worked:**
- Every model variant reached **100.0% `<sql>` format compliance, 100.0% valid SQLite syntax, and 100.0% read-only safety** once right-truncation at `max_length=1600` was fixed to `2048`.
- **Completion-only LoRA SFT** dropped held-out validation loss by **90.6%** (`1.7254 → 0.1630`) in `24.86 min` on a 16 GB laptop (driver memory cut from `12.4 GB → 4.3–5.6 GB` via gradient checkpointing and explicit cache clearing), lifting **easy** Spider EX from `90%` to `97%`.
- **Verifier-driven GRPO** repaired degraded SFT in just 32 steps (`+2.0 pp` EX, `+5.0 pp` schema validity, `+2` fixed / `0` regressed) and, when run directly on base (`grpo_direct`), lifted rollout EX from `32.5% → 55.0%` and achieved the **fewest hallucinated columns/tables** of all four models (`8` vs `10` base, `30` SFT, `27` SFT+GRPO).
- Built and verified an AST alias canonicalizer (`src/data/alias_canonicalize.py`) that rewrote **2,119** Spider `AS T1/T2/T3` queries back to readable table names with **0 execution mismatches**.

**What still lags (honest gap):**
- Under the small local M4 compute budget (`280` SFT examples, `13` active Direct RLVR updates), neither post-trained model cleanly beat the `61.0%` zero-shot base model on Spider `n=100` (`grpo_direct`: `60.0%`, overlapping 95% CIs `[51.0, 69.0]` vs `[52.0, 70.0]`). The alias-clean GPU pipeline is packaged in `notebooks/colab_train.ipynb` and `notebooks/kaggle_train.ipynb` to run all `4,454` examples + `160` GRPO steps + full `n=956` `dev` evaluation.

---

## 2. Verified Local Evaluation Tables (`max_length=2048`)

### Spider 1.0 `dev` slice (`spider_test`, `n=100`, 19 unseen real DBs)

| Variant | EX (%) | 95% Bootstrap CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | Hallucinated Col/Table | Easy / Med / Hard EX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base` (`Qwen/Qwen3-1.7B`) | **61.00** | [52.0, 70.0] | 100.0 | 100.0 | 100.0 | **97.0** | 10 | 90% / 63% / 29% |
| `sft` (`checkpoints/sft_merged`) | 50.00 | [41.0, 60.0] | 100.0 | 100.0 | 100.0 | 61.0 | 30 | **97%** / 42% / 14% |
| `sft_grpo` (`checkpoints/grpo_merged`) | 52.00 | [42.0, 62.0] | 100.0 | 100.0 | 100.0 | 66.0 | 27 | **97%** / 47% / 14% |
| `grpo_direct` (`checkpoints/rlvr_direct_merged`) | **60.00** | [51.0, 69.0] | 100.0 | 100.0 | 100.0 | **96.0** | **8** | 90% / 60% / 29% |

### Out-of-distribution synthetic suite (`synthetic_ood`, `n=50`, 3 unseen domains)

| Variant | EX (%) | 95% Bootstrap CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **92.00** | [84.0, 98.0] | 100.0 | 100.0 | 100.0 | **98.0** |
| `sft` | 86.00 | [76.0, 94.0] | 100.0 | 100.0 | 100.0 | 90.0 |
| `sft_grpo` | 84.00 | [72.0, 94.0] | 100.0 | 100.0 | 100.0 | 90.0 |
| `grpo_direct` | **92.00** | [84.0, 98.0] | 100.0 | 100.0 | 100.0 | **98.0** |

### Contamination Audits

| Suite | Train (ex / DBs) | Test (ex / DBs) | Shared DBs | Exact Q / SQL Leaks | 13-gram Hits | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Spider (`dev.json`) | 5,054 / 107 | 956 / 19 | **0** | **0 / 0** | **0** | **PASS** |
| Synthetic OOD | 1,245 / 60 | 275 / 30 | **0** | **0 / 0** | 18 (shared phrasing templates) | **PASS** |

---

## 3. Comparison Against Public Spider 1.0 `dev` Benchmarks

To put `60.0%–61.0%` into honest public perspective, here is how well-known systems score on Spider 1.0 `dev` Execution Accuracy:

| System | Parameters | Method | Spider `dev` EX | Source |
| --- | --- | --- | ---: | --- |
| **DAIL-SQL + GPT-4 (+ self-consistency)** | Proprietary | Few-shot prompting + voting | **86.6%** | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |
| **DAIL-SQL + GPT-4** | Proprietary | Few-shot prompting | **86.2%** | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |
| **DIN-SQL + GPT-4** | Proprietary | Multi-step decomposition | **85.3%** | Pourreza & Rafiei, 2023 |
| **SFT CodeS-3B** | 3B | Full SFT on SQL-pretrained base | **83.3%** | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| **T5-3B + PICARD** | 3B | Full SFT + constrained decoding | **79.3%** | Scholak et al., 2021 |
| **SFT CodeS-1B** | 1B | Full SFT on SQL-pretrained base | **77.9%** | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| **Qwen2.5-Coder-1.5B (SFT recipes)** | 1.5B | Task-specific LoRA/QLoRA | **~72%** | Published HF community recipes |
| **`Qwen3-1.7B` — this repo (`base`)** | 1.7B | Zero-shot, thinking off, greedy | **61.0%** (`n=100`) | Verified local run |
| **`Qwen3-1.7B` — this repo (`grpo_direct`)** | 1.7B | LoRA GRPO (13 active steps, M4) | **60.0%** (`n=100`) | Verified local run |
| **`Qwen3-1.7B` — this repo (`sft_grpo`)** | 1.7B | Raw `T1/T2` SFT + 32 GRPO steps | **52.0%** (`n=100`) | Verified local run |

**Caveats on fair comparison:**
- Published Spider scores evaluate on all `1,034` `dev` queries (several use Test Suite Accuracy or self-consistency / schema-linking / constrained decoding). Our completed local slice covers `100` stratified queries across `19` unseen DBs (excluding the 78 widest schemas > 3,200 chars), single-shot greedy decoding, and `enable_thinking=False`.
- The gap between our `60–61%` and `CodeS-1B` (`77.9%`) / `CodeS-3B` (`83.3%`) is expected given compute and training data: CodeS performs full SQL-centric continued pretraining + full-parameter SFT over tens of thousands of examples, whereas our completed M4 run used `280` raw-alias LoRA SFT examples and `13` active Direct RLVR steps.
- Importantly, **`60–61%` locally with 1.7B weights, zero API fees, 100% read-only enforcement, and full reproducibility** is a practical starting point for local analytics copilots — and running the alias-clean full-Spider GPU notebook targets closing the gap toward the ~72–78% small-model SFT range.

---

## 4. Root-Cause Findings & Fix

1. **Why naive SFT dropped 11 pp (`61% → 50%`):** Spider's gold queries write `SELECT T2.name FROM singer AS T1 JOIN singer_in_concert AS T2 ...`. Aggressive LoRA SFT (`lr=1.5e-4`) forced Qwen3-1.7B away from semantic aliases (`singer.Name`, `airlines a`) and tripled column/table hallucinations (`10 → 30`).
2. **Why `format_pct` was initially `92%`:** All 8 failures were `dog_kennels` prompts of `1,718–1,730` tokens truncated at `max_length=1600`. Increasing `max_length` to `2048` lifted every model to **100.0% format/syntax/read-only safety**.
3. **Alias canonicalization fix (`src/data/alias_canonicalize.py`):** Rewrote `T1/T2/T3` aliases back to real table names with `sqlglot` AST transforms and verified exact SQLite result equivalence:
   - `spider_train_sft_clean.jsonl`: `1,598 / 4,454` rewritten, **0 mismatches**
   - `spider_train_grpo_clean.jsonl`: `295 / 600` rewritten, **0 mismatches**
   - `spider_val_clean.jsonl`: `226 / 582` rewritten, **0 mismatches**
4. **Remaining error modes on `grpo_direct` (`40/100` failures):** `JOIN / multi-table logic` (12), `Hallucinated col/table` (8), `Missed JOIN` (8), `GROUP BY / HAVING` (5), `ORDER BY / column-order mismatch` (2), `Subquery / set-op` (2), `WHERE` (2), `Syntax/ambiguity` (1). Strict tuple-order EX also marks valid column swaps like `(City, COUNT(*))` vs `(COUNT(*), City)` as failures.

---

## 5. How to Reproduce & Scale on Free Colab / Kaggle GPU

- **Live interactive demo (zero GPU, Streamlit Cloud):** Run `streamlit run app.py` (or deploy directly from `https://github.com/hrudai-1006/sql-slm-posttrain`). Uses 20 bundled SQLite databases in `demo_dbs/` (`896 KB` total).
- **FastAPI Workbench:** `MODEL_PATH=checkpoints/rlvr_direct_merged uvicorn src.serving.server:app --host 127.0.0.1 --port 8000` (verified safe SQL execution in `0.76 ms` and blocked `DROP TABLE` in `0.03 ms`).
- **Full alias-clean GPU run (Colab T4/L4 or Kaggle T4):** Open `notebooks/colab_train.ipynb` or `notebooks/kaggle_train.ipynb`, enable GPU, and run all cells (`configs/sft_clean_gpu.yaml` → merge → `configs/grpo_clean_gpu.yaml` → merge → `configs/eval_full_gpu.yaml` on all `956` Spider `dev` queries + `275` OOD queries).
- **Tests & lint:** `PYTHONPATH=. pytest -v` (`20 passed`) and `ruff check .` (`0 errors`).
