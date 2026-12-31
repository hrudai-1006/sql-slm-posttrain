#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.training.train_sft --config configs/sft.yaml --use-trl
python -m src.training.merge_export --base Qwen/Qwen3-1.7B --adapter checkpoints/sft_adapter --out checkpoints/sft_merged
python -m src.training.train_grpo --config configs/grpo.yaml
python -m src.training.merge_export --base checkpoints/sft_merged --adapter checkpoints/grpo_adapter --out checkpoints/grpo_merged
echo "Training complete"
