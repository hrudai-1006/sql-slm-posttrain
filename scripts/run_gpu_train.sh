#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.training.train_sft --config configs/sft.yaml
python -m src.training.train_grpo --config configs/grpo.yaml
python -m src.training.merge_export --adapter checkpoints/grpo_adapter --out checkpoints/grpo_merged
echo "Training complete"