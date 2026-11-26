.PHONY: test lint data train train-dryrun eval analyze readme contamination

test:
	PYTHONPATH=. pytest -q

lint:
	ruff check .

data:
	python -m src.data.generate --config configs/data.yaml --out data
	python -m src.data.contamination --train data/train_sft.jsonl data/train_grpo.jsonl --test data/test.jsonl --out reports/contamination_audit.json

contamination:
	python -m src.data.contamination --train data/train_sft.jsonl data/train_grpo.jsonl --test data/test.jsonl --out reports/contamination_audit.json

train-dryrun:
	python -m src.training.train_sft --config configs/sft.yaml --dry-run
	python -m src.training.train_grpo --config configs/grpo.yaml --dry-run
	python -m src.training.merge_export --dry-run

train:
	bash scripts/run_gpu_train.sh

eval:
	python -m src.evals.run_eval --config configs/eval.yaml
	python -m src.evals.analyze_failures
	python -m src.evals.render_readme

analyze:
	python -m src.evals.analyze_failures

readme:
	python -m src.evals.render_readme