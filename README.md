# sql-slm-posttrain

**Post-train a small open-weight LLM (Qwen/Qwen3-1.7B) for SQLite Text-to-SQL using verifiable rewards (SFT → GRPO), with a full data, eval, and serving pipeline.**

Built to demonstrate production-grade LLM post-training on a narrow, programmatically verifiable task: generate correct, read-only SQLite queries from natural-language questions.

## Highlights

- **Verifier-driven GRPO** with programmatic rewards (format, syntax/safety, schema faithfulness, execution accuracy).
- **Execution Accuracy (EX)** against SQLite result sets, not string matching.
- **Contamination-safe splits**: strict DB-level separation + exact question/SQL leak audit (report committed).
- **Full ablation harness**: Base vs SFT vs SFT+GRPO vs frontier API, with latency/cost metrics.
- **Serving + eval clients**: FastAPI OpenAI-compatible endpoint and unified async client.
- **Reproducible**: pinned deps, fixed seeds, Makefile one-command stages.

## Architecture

```
Synthetic DBs (5 train domains + 3 held-out test domains)
        │
        ▼
Execution-filtered (question, SQL) pairs  ──► MinHash dedup
        │
        ▼
Contamination audit (DB-level split + exact leak check)
        │
        ▼
SFT (4-bit QLoRA, assistant-only loss)
        │
        ▼
GRPO (verifier rewards: format / syntax / schema / EX)
        │
        ▼
Merge LoRA → safetensors / GGUF / MLX
        │
        ▼
FastAPI serving + eval/benchmark harness
```

## Repository Layout

```
sql-slm-posttrain/
├── configs/          # data, sft, grpo, eval YAML
├── src/
│   ├── prompts.py
│   ├── verifiers/    # sandbox, sql_checker, rewards
│   ├── data/         # generate, dedup, contamination
│   ├── training/     # train_sft, train_grpo, merge_export
│   ├── serving/      # server, client
│   └── evals/        # run_eval, benchmark, analyze, render_readme
├── tests/            # sandbox, rewards, contamination
├── scripts/          # run_gpu_train.sh, modal entrypoint
└── reports/          # contamination_audit.json (metrics after GPU run)
```

## Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Tests
make test
make lint

# 3. Data + contamination audit
make data

# 4. Dry-run training (no GPU needed)
make train-dryrun

# 5. Full training (CUDA GPU required)
make train

# 6. Eval + failure analysis + README metrics
export FRONTIER_API_KEY=...
make eval
```

## Status

- ✅ Data pipeline: 2,530 train / 444 val / 400 test examples
- ✅ Contamination audit: PASS (0 shared DB schemas, 0 exact leaks)
- ✅ Unit tests: 14 passed; ruff clean
- ⏳ GPU training + ablation metrics: pending CUDA run (see `scripts/run_gpu_train.sh`, `notebooks/colab_train.ipynb`)

## Key Engineering Decisions

See [DECISIONS.md](DECISIONS.md) for tradeoffs: SQLite EX vs string match, SFT before GRPO, reward weighting, contamination methodology, latency vs accuracy.

## Tech Stack

Python, PyTorch, Transformers, TRL, PEFT, Unsloth (optional), sqlglot, FastAPI, httpx, datasketch, pytest, ruff.

## License

MIT (add your preferred license).