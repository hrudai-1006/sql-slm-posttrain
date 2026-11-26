# sql-slm-posttrain

Post-train a small LLM for SQLite Text-to-SQL with verifiable rewards.

## Ablation Results

Metrics pending GPU training/eval run.

## Reproduction

```
make test
make data
make train-dryrun
# on GPU:
make train
make eval
```

## Architecture

Synthetic Data -> Contamination Check -> SFT -> GRPO Verifier Loop -> Serving
