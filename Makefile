.PHONY: test lint data spider train train-mps train-dryrun eval charts analyze readme contamination serve

test:
	PYTHONPATH=. pytest -q

lint:
	ruff check .

data:
	python -m src.data.generate --config configs/data.yaml --out data
	python -m src.data.contamination --train data/train_sft.jsonl data/train_grpo.jsonl --test data/test.jsonl --out reports/contamination_audit_synth.json

spider:
	python -m src.data.prepare_spider --spider-dir data/raw/spider_data --out data
	python -m src.data.contamination --train data/spider_train_sft.jsonl data/spider_train_grpo.jsonl --test data/spider_test.jsonl --out reports/contamination_audit.json

contamination:
	python -m src.data.contamination --train data/spider_train_sft.jsonl data/spider_train_grpo.jsonl --test data/spider_test.jsonl --out reports/contamination_audit.json

train-dryrun:
	python -m src.training.train_sft --config configs/sft_mps.yaml --dry-run
	python -m src.training.train_grpo --config configs/grpo_mps.yaml --dry-run
	python -m src.training.merge_export --base Qwen/Qwen3-1.7B --adapter checkpoints/sft_adapter --out checkpoints/sft_merged --dry-run

train-mps:
	python -m src.training.train_sft --config configs/sft_mps.yaml
	python -m src.training.merge_export --base Qwen/Qwen3-1.7B --adapter checkpoints/sft_adapter --out checkpoints/sft_merged
	python -m src.training.train_grpo --config configs/grpo_mps.yaml
	python -m src.training.merge_export --base checkpoints/sft_merged --adapter checkpoints/grpo_adapter --out checkpoints/grpo_merged

train:
	bash scripts/run_gpu_train.sh

eval:
	python -m src.evals.run_eval --config configs/eval.yaml
	python -m src.evals.analyze_failures
	python -m src.evals.make_charts
	python -c "from src.evals.report_utils import write_testing_report; write_testing_report()"
	python -m src.evals.render_readme

charts:
	python -m src.evals.make_charts

analyze:
	python -m src.evals.analyze_failures

readme:
	python -m src.evals.render_readme

serve:
	MODEL_PATH=checkpoints/grpo_merged uvicorn src.serving.server:app --host 127.0.0.1 --port 8000
