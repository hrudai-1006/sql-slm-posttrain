"""Render README from verified metrics."""

from __future__ import annotations

import json
import os


def main():
    ab = "reports/ablation_results.json"
    data = None
    if os.path.exists(ab):
        data = json.load(open(ab))
    lines = []
    lines.append("# sql-slm-posttrain")
    lines.append("")
    lines.append("Post-train a small LLM for SQLite Text-to-SQL with verifiable rewards.")
    lines.append("")
    lines.append("## Ablation Results")
    lines.append("")
    if data and data.get("results"):
        lines.append("| Model | EX (%) | Syntax (%) | Schema (%) | p95 Latency (ms) |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in data["results"]:
            lines.append(
                f"| {r['variant']} | {r['ex_pct']} | {r['syntax_pct']} | {r['schema_pct']} | {r['p95_latency_ms']} |"
            )
    else:
        lines.append("Metrics pending GPU training/eval run.")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```")
    lines.append("make test")
    lines.append("make data")
    lines.append("make train-dryrun")
    lines.append("# on GPU:")
    lines.append("make train")
    lines.append("make eval")
    lines.append("```")
    lines.append("")
    lines.append("## Architecture")
    lines.append("")
    lines.append("Synthetic Data -> Contamination Check -> SFT -> GRPO Verifier Loop -> Serving")
    lines.append("")
    with open("README.md", "w") as f:
        f.write("\n".join(lines))
    print("README written")


if __name__ == "__main__":
    main()
