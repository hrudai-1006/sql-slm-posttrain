# Decisions

- SQLite Execution Accuracy over exact string match: result-set comparison is invariant to formatting/aliasing.
- SFT before GRPO: establish format/schema competence before verifier-driven RL.
- Reward weights: format 0.2, syntax/safety 0.3/-0.5, schema 0.2, EX 1.5/+0.1 to prioritize correctness and penalize unsafe SQL.
- Contamination: strict DB-level split plus exact question/SQL leak checks; held-out domains disjoint.
- Latency vs accuracy: 4-bit QLoRA and optional GGUF/MLX for local inference.