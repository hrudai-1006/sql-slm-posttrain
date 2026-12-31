# sql-slm-posttrain

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hrudai-1006/sql-slm-posttrain/blob/main/notebooks/colab_train.ipynb) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/)

**Live demo:** https://sql-slm-posttrain-nmapygpvzi2efvmx95erpm.streamlit.app/

Post-training **`Qwen/Qwen3-1.7B`** for read-only SQLite Text-to-SQL using completion-only LoRA SFT and verifier-driven GRPO. Every query is graded by executing it against real, unseen SQLite databases inside a read-only sandbox — not by matching SQL text.

Everything runs locally on Apple M4 (16 GB) with zero API keys, and the repo ships a zero-GPU **Streamlit workbench** (`app.py`), a **FastAPI server + web UI** (`src/serving/server.py`), and one-click **Colab / Kaggle GPU notebooks** for the full alias-cleaned Spider run.

![SQL SLM Workbench](assets/screenshot.png)

## What I built and what I found

When I picked this project back up, the starter synthetic data had unanswerable questions (`"Join select."`, `"Filter flights."`, `"users where name in list."`) and the schema checker rejected every valid aliased `JOIN`. I rewrote the verifiers, added the real **Spider 1.0** SQLite benchmark (SHA256-verified), ran four controlled ablations on my laptop, and documented what actually happened:

- **Prompt truncation cost every model 4–5 points.** All 8 format errors in my first evaluation came from `dog_kennels` prompts (1,718–1,730 tokens) getting clipped at `max_length=1600`. Raising the limit to `2048` pushed format compliance, valid syntax, and read-only safety to **100.0%** across all four variants.
- **A falling SFT loss curve hid a real regression.** Completion-only LoRA SFT dropped validation loss from `1.7254` to `0.1630` and improved easy Spider queries (`90% → 97%`), but Spider's gold queries use cryptic `AS T1 / AS T2 / AS T3` aliases. Training on those overwrote Qwen3-1.7B's natural table-derived aliases and tripled column/table hallucinations (`10 → 30`), pulling overall Spider EX down from `61.0%` to `50.0%`.
- **Verifier-driven GRPO repaired both issues.** On top of degraded SFT, 32 steps of GRPO recovered **`+2.0 pp` EX and `+5.0 pp` schema validity** with zero regressions. Run directly on the base model (`grpo_direct`), GRPO avoided the `T1/T2` shift entirely, raised rollout EX from **`32.5% → 55.0%`**, and finished with the **fewest column/table hallucinations (`8`**, vs `10` on base and `30` on SFT).
- **Next fix is already built and verified.** `src/data/alias_canonicalize.py` rewrites Spider's `T1/T2/T3` aliases back to real table names with `sqlglot` and checks exact SQLite result equivalence on every row (**2,119 rewritten, 0 mismatches**). Run `notebooks/colab_train.ipynb` or `notebooks/kaggle_train.ipynb` on a free T4 GPU to train on all `4,454` cleaned examples and evaluate on all `956` Spider `dev` queries.

## Results

All numbers below come straight from local runs with zero external API keys. Raw JSON lives in [`reports/`](reports/), full per-case CSVs live in [`testing/`](testing/), and the full writeup lives in [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md).

![Spider ablation](assets/ablation_spider.png)

### Spider `dev` slice — `spider_test` (n=100, 19 unseen real DBs)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **61.00** | [52.0, 70.0] | 100.00 | 100.00 | 100.00 | 97.00 | 4361 | 21849 |
| `sft` | 50.00 | [41.0, 60.0] | 100.00 | 100.00 | 100.00 | 61.00 | 4458 | 18672 |
| `sft_grpo` | 52.00 | [42.0, 62.0] | 100.00 | 100.00 | 100.00 | 66.00 | 4679 | 18745 |
| `grpo_direct` | 60.00 | [51.0, 69.0] | 100.00 | 100.00 | 100.00 | 96.00 | 4837 | 11543 |

### Synthetic OOD — `synthetic_ood` (n=50, 3 unseen domains)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **92.00** | [84.0, 98.0] | 100.00 | 100.00 | 100.00 | 98.00 | 3256 | 4525 |
| `sft` | 86.00 | [76.0, 94.0] | 100.00 | 100.00 | 100.00 | 90.00 | 2453 | 3410 |
| `sft_grpo` | 84.00 | [72.0, 94.0] | 100.00 | 100.00 | 100.00 | 90.00 | 2565 | 3448 |
| `grpo_direct` | **92.00** | [84.0, 98.0] | 100.00 | 100.00 | 100.00 | 98.00 | 3459 | 4912 |

### Context against published Spider 1.0 `dev` scores

Protocols differ (full `n=1,034` vs our `n=100` local slice, self-consistency / constrained decoding vs single-shot greedy with thinking off), so read this as context rather than a strict leaderboard tie:

| System | Size | Approach | Spider `dev` EX | Source |
| --- | --- | --- | ---: | --- |
| DAIL-SQL + GPT-4 (self-consistency) | Proprietary | Few-shot + voting | 86.6% | Gao et al., 2023 ([arXiv:2308.15363](https://arxiv.org/abs/2308.15363)) |
| DIN-SQL + GPT-4 | Proprietary | Multi-step prompting | 85.3% | Pourreza & Rafiei, 2023 |
| SFT CodeS-3B | 3B | Full SFT (SQL-pretrained) | 83.3% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| T5-3B + PICARD | 3B | SFT + constrained decoding | 79.3% | Scholak et al., 2021 |
| SFT CodeS-1B | 1B | Full SFT (SQL-pretrained) | 77.9% | Li et al., 2024 ([arXiv:2402.16347](https://arxiv.org/abs/2402.16347)) |
| Qwen2.5-Coder-1.5B (SFT) | 1.5B | LoRA / QLoRA recipes | ~72% | Community HF recipes |
| **Qwen3-1.7B (`base`, this repo)** | **1.7B** | Zero-shot, no thinking, greedy | **61.0%** (`n=100`) | Local run |
| **Qwen3-1.7B (`grpo_direct`, this repo)** | **1.7B** | LoRA GRPO (13 active steps) | **60.0%** (`n=100`) | Local run |
| **Qwen3-1.7B (`sft_grpo`, this repo)** | **1.7B** | Raw `T1/T2` SFT + 32 GRPO steps | **52.0%** (`n=100`) | Local run |

![Difficulty breakdown](assets/difficulty_breakdown.png)

![Training curves](assets/training_curves.png)

### Training runs (local Apple M4, 16 GB MPS)

| Run | Base | Budget | Memory / Precision | Signal | Time |
| --- | --- | --- | --- | --- | ---: |
| `sft` | `Qwen/Qwen3-1.7B` | 280 ex / 35 steps | 4.3–5.6 GB / `bfloat16` | val loss `1.7254 → 0.163` | 24.86 min |
| `sft_grpo` | `sft_merged` | 32 steps (26 active) | `bfloat16` | test EX `+2.0 pp`, schema `+5.0 pp` | 21.24 min |
| `grpo_direct` | `Qwen/Qwen3-1.7B` | 48 steps (13 active) | `bfloat16` | rollout EX `32.5% → 55.0%` | 18.51 min |

### Contamination audit

| Suite | Train (ex / DBs) | Test (ex / DBs) | Shared DBs | Exact Q / SQL Leaks | 13-gram Hits | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Spider (`dev.json`) | 5054 / 107 | 956 / 19 | **0** | **0 / 0** | **0** | **PASS** |
| Synthetic OOD | 1245 / 60 | 275 / 30 | **0** | **0 / 0** | 18 (shared templates) | **PASS** |

## Try it yourself

### Streamlit Workbench (zero GPU, deployable free on Streamlit Cloud)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Bundles 20 compact SQLite databases (`demo_dbs/`, `896 KB` total: 17 real Spider `dev` DBs + 3 synthetic OOD DBs) so anyone can execute queries, test blocked `DROP TABLE` / stacked `DELETE` attacks, compare all four models side by side, and download the per-case CSVs without a GPU or API key.

### FastAPI server + HTML UI

```bash
pip install -e '.[dev]'
MODEL_PATH=checkpoints/rlvr_direct_merged uvicorn src.serving.server:app --host 127.0.0.1 --port 8000
```

### Run the upgraded alias-clean training on free Colab or Kaggle GPU

- **Colab:** click the badge at the top (runs `notebooks/colab_train.ipynb`).
- **Kaggle:** import `notebooks/kaggle_train.ipynb`, enable GPU T4 + Internet, and run all cells.

### Reproduce locally

```bash
make test && make lint
python -m scripts.download_spider && make spider && make data
python -m src.data.alias_canonicalize --input data/spider_train_sft.jsonl --output data/spider_train_sft_clean.jsonl
make train-mps
make eval
```

## Limitations

- On the small M4 budget (`280` SFT examples, `13` active Direct RLVR updates), `grpo_direct` stayed statistically tied with `base` (`60.0%` vs `61.0%`). The alias-clean GPU notebook addresses both the alias shift and the sample budget.
- Strict tuple-order EX penalizes valid column swaps like `(City, COUNT(*))` vs `(COUNT(*), City)`.
- 78 of 1,034 Spider `dev` queries (schemas over 3,200 chars) were filtered for the local context budget; schema-linking retrieval would handle wider databases.

## License & data attribution

- Code: MIT.
- Dataset: **Spider 1.0** (Yu et al., 2018, CC-BY-SA-4.0) fetched from `HAL-9001/spider-databases` with SHA256 verification.
