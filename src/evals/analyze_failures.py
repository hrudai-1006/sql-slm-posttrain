"""Failure mode analysis comparing Base vs SFT vs SFT+GRPO (and optional Frontier)."""

from __future__ import annotations

import json
import os
from collections import Counter


def main() -> None:
    path = "reports/eval_preds.json"
    if not os.path.exists(path):
        print("No eval_preds.json found.")
        return
    data = json.load(open(path))
    suites = data.get("suites", {})
    if not suites:
        print("No suites in eval_preds.json.")
        return

    lines: list[str] = ["# Failure Mode Analysis", ""]
    for suite_name, payload in suites.items():
        cases = payload.get("cases", [])
        variants = list(payload.get("preds", {}).keys())
        if not cases or not variants:
            continue
        lines.append(f"## Suite: `{suite_name}` (n={len(cases)})")
        lines.append("")

        final_v = variants[-1]
        base_v = variants[0]

        # Compare failure buckets across every variant.
        all_buckets = sorted(
            {
                c.get(f"{v}_bucket", "")
                for c in cases
                for v in variants
                if c.get(f"{v}_ex") == 0 and c.get(f"{v}_bucket")
            }
        )
        lines.append("### Error Buckets Across Variants")
        lines.append("")
        lines.append("| Failure Category | " + " | ".join(f"`{v}`" for v in variants) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in variants) + " |")
        counts_by_v = {
            v: Counter(c.get(f"{v}_bucket", "") for c in cases if c.get(f"{v}_ex") == 0)
            for v in variants
        }
        for b in all_buckets:
            row = [str(counts_by_v[v].get(b, 0)) for v in variants]
            lines.append(f"| {b} | " + " | ".join(row) + " |")
        lines.append("")

        if base_v != final_v:
            gained = [c for c in cases if c.get(f"{base_v}_ex") == 0 and c.get(f"{final_v}_ex") == 1]
            regressed = [c for c in cases if c.get(f"{base_v}_ex") == 1 and c.get(f"{final_v}_ex") == 0]
            lines.append(
                f"**Delta (`{base_v}` → `{final_v}`):** +{len(gained)} fixed, -{len(regressed)} regressed "
                f"(net {len(gained) - len(regressed):+d} queries)."
            )
            lines.append("")
            if "sft" in variants and "sft_grpo" in variants:
                grpo_gained = [c for c in cases if c.get("sft_ex") == 0 and c.get("sft_grpo_ex") == 1]
                grpo_regressed = [c for c in cases if c.get("sft_ex") == 1 and c.get("sft_grpo_ex") == 0]
                lines.append(
                    f"**Delta (`sft` → `sft_grpo`):** +{len(grpo_gained)} fixed, -{len(grpo_regressed)} regressed "
                    f"(net {len(grpo_gained) - len(grpo_regressed):+d} queries)."
                )
                lines.append("")
                if grpo_gained:
                    lines.append("### GRPO Wins (`sft` fails → `sft_grpo` succeeds)")
                    lines.append("")
                    for i, c in enumerate(grpo_gained[:6], 1):
                        lines.append(f"{i}. **`{c['db_id']}` ({c['difficulty']})** — {c['question']}")
                        lines.append(f"   - `sft`: `{c.get('sft_sql') or 'INVALID'}`")
                        lines.append(f"   - `sft_grpo`: `{c.get('sft_grpo_sql') or 'INVALID'}`")
                        lines.append(f"   - Gold: `{c['gold_sql']}`")
                    lines.append("")

        # Remaining failures for final variant
        rem = [c for c in cases if c.get(f"{final_v}_ex") == 0]
        lines.append(f"### Sample Remaining Failures (`{final_v}`, showing up to 8 of {len(rem)})")
        lines.append("")
        for i, c in enumerate(rem[:8], 1):
            lines.append(
                f"{i}. **`{c['db_id']}` ({c['difficulty']}, {c.get(f'{final_v}_bucket')})** — {c['question']}"
            )
            lines.append(f"   - Predicted: `{c.get(f'{final_v}_sql') or 'INVALID'}`")
            lines.append(f"   - Gold: `{c['gold_sql']}`")
            if c.get(f"{final_v}_error"):
                lines.append(f"   - Error: `{c[f'{final_v}_error']}`")
        lines.append("")

    os.makedirs("reports", exist_ok=True)
    with open("reports/failure_analysis.md", "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print("Wrote reports/failure_analysis.md")


if __name__ == "__main__":
    main()
