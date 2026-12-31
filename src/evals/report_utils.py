"""Shared benchmark reporting helpers: per-case CSV + Markdown report."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter


def write_testing_report(
    ablation_path: str = "reports/ablation_results.json",
    eval_preds_path: str = "reports/eval_preds.json",
    out_dir: str = "testing",
) -> None:
    if not os.path.exists(ablation_path):
        print(f"Missing {ablation_path}; skipping testing report.")
        return
    ab = json.load(open(ablation_path))
    os.makedirs(out_dir, exist_ok=True)

    # Export per-case CSV for every evaluated suite.
    if os.path.exists(eval_preds_path):
        ev = json.load(open(eval_preds_path))
        suites = ev.get("suites")
        if suites:
            for suite_name, payload in suites.items():
                _write_suite_csv(
                    os.path.join(out_dir, f"results_{suite_name}.csv"),
                    payload.get("cases", []),
                )
        elif ev.get("cases"):
            _write_suite_csv(os.path.join(out_dir, "results_cases.csv"), ev["cases"])

    lines: list[str] = [
        "# SQL SLM Post-Training — Per-Case Evaluation Report",
        "",
        "All metrics below are generated reproducibly with zero external API keys against real read-only SQLite databases.",
        "",
    ]

    for suite_name, suite_data in ab.get("suites", {}).items():
        lines.append(f"## Suite: `{suite_name}` (n={suite_data['n']})")
        lines.append("")
        lines.append(
            "| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in suite_data["results"]:
            ci = f"[{r['ex_ci95'][0]:.1f}, {r['ex_ci95'][1]:.1f}]"
            lines.append(
                f"| `{r['variant']}` | **{r['ex_pct']:.2f}** | {ci} | {r['format_pct']:.2f} | "
                f"{r['syntax_pct']:.2f} | {r.get('read_only_pct', 0.0):.2f} | {r['schema_pct']:.2f} | "
                f"{r['p50_latency_ms']:.0f} | {r['p95_latency_ms']:.0f} |"
            )
        lines.append("")
        # Difficulty breakdown table
        if any(r.get("by_difficulty") for r in suite_data["results"]):
            diffs = sorted(
                {d for r in suite_data["results"] for d in r.get("by_difficulty", {})}
            )
            lines.append("### Execution Accuracy by Difficulty")
            lines.append("")
            lines.append("| Variant | " + " | ".join(f"{d} EX (%)" for d in diffs) + " |")
            lines.append("| --- | " + " | ".join("---:" for _ in diffs) + " |")
            for r in suite_data["results"]:
                bd = r.get("by_difficulty", {})
                vals = [
                    f"{bd[d]['ex_pct']:.1f} (n={bd[d]['n']})" if d in bd else "—"
                    for d in diffs
                ]
                lines.append(f"| `{r['variant']}` | " + " | ".join(vals) + " |")
            lines.append("")

        # Error breakdown if cases exist
        if os.path.exists(eval_preds_path):
            ev = json.load(open(eval_preds_path))
            cases = ev.get("suites", {}).get(suite_name, {}).get("cases", [])
            if cases:
                lines.append("### Failure Category Counts (Last Variant)")
                lines.append("")
                variants = [r["variant"] for r in suite_data["results"]]
                if variants:
                    target = variants[-1]
                    err_counts = Counter(
                        c.get(f"{target}_bucket", "unknown")
                        for c in cases
                        if c.get(f"{target}_ex") == 0
                    )
                    lines.append("| Failure Category | Count |")
                    lines.append("| --- | ---: |")
                    for k, v in err_counts.most_common():
                        lines.append(f"| {k} | {v} |")
                    lines.append("")
                    # Sample wins (base fails, final succeeds)
                    base_v = variants[0]
                    if base_v != target:
                        wins = [
                            c
                            for c in cases
                            if c.get(f"{base_v}_ex") == 0 and c.get(f"{target}_ex") == 1
                        ]
                        lines.append(
                            f"### Spot-Check Wins: `{base_v}` fails → `{target}` succeeds ({len(wins)} cases)"
                        )
                        lines.append("")
                        for c in wins[:8]:
                            lines.append(f"- **`{c['db_id']}` ({c['difficulty']})** — {c['question']}")
                            lines.append(f"  - `{base_v}`: `{c.get(f'{base_v}_sql') or 'INVALID'}`")
                            lines.append(f"  - `{target}`: `{c.get(f'{target}_sql') or 'INVALID'}`")
                            lines.append(f"  - Gold: `{c['gold_sql']}`")
                        lines.append("")
        lines.append(f"Full per-case CSV: [`results_{suite_name}.csv`](results_{suite_name}.csv)")
        lines.append("")

    out_md = os.path.join(out_dir, "README.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"Wrote {out_md}")


def _write_suite_csv(path: str, cases: list[dict]) -> None:
    if not cases:
        return
    keys = list(cases[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for c in cases:
            w.writerow(c)
    print(f"Wrote {path} ({len(cases)} rows)")
