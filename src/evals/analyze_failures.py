"""Failure mode analysis."""

from __future__ import annotations

import json
import os
import re


def bucket(question, pred_sql, gold_sql, error):
    s = (pred_sql or "").lower() + " " + (gold_sql or "").lower()
    if "join" in s and s.count("join") >= 2:
        return "Multi-table join path error (3+ tables)"
    if "group by" in s or "having" in s:
        return "Aggregation / GROUP BY / HAVING logic error"
    if "with " in s or "over (" in s or "rank()" in s:
        return "Subquery / CTE / Window function error"
    # dirty value / case / date
    if re.search(r"'[^']*'", pred_sql or "") and (pred_sql or "") != (gold_sql or ""):
        if (
            "lower(" in (pred_sql or "").lower()
            or "upper(" in (pred_sql or "").lower()
            or "date" in s
        ):
            return "Dirty value / case / date formatting mismatch"
    if "no such column" in (error or "").lower() or "no such table" in (error or "").lower():
        return "Hallucinated column/table or syntax error"
    if not pred_sql or "syntax" in (error or "").lower():
        return "Hallucinated column/table or syntax error"
    return "Aggregation / GROUP BY / HAVING logic error"


def main():
    path = "reports/eval_preds.json"
    if not os.path.exists(path):
        print("No eval preds")
        return
    data = json.load(open(path))
    rows = data["rows"]
    preds = data["preds"]
    sft_preds = preds.get("sft_grpo") or preds.get("sft") or []
    front_preds = preds.get("frontier", [])
    if not sft_preds or not front_preds:
        print("Missing preds")
        return
    lines = ["# Failure Analysis", ""]
    # cases where sft_grpo fails and frontier succeeds
    examples = []
    for i, r in enumerate(rows):
        from src.prompts import parse_sql
        from src.verifiers.sandbox import execution_accuracy

        p_sql = parse_sql(sft_preds[i]) if i < len(sft_preds) else None
        f_sql = parse_sql(front_preds[i]) if i < len(front_preds) else None
        g_sql = r["sql"]
        p_ex = execution_accuracy(p_sql, g_sql, r["db_path"])["ex"] if p_sql else 0
        f_ex = execution_accuracy(f_sql, g_sql, r["db_path"])["ex"] if f_sql else 0
        if p_ex == 0 and f_ex == 1:
            examples.append((r, p_sql, f_sql, g_sql))
    lines.append(f"## SFT+GRPO fails, Frontier succeeds: {len(examples)} cases")
    lines.append("")
    # bucket counts
    buckets = {}
    for r, p_sql, _f_sql, g_sql in examples:
        b = bucket(r["question"], p_sql, g_sql, "")
        buckets[b] = buckets.get(b, 0) + 1
    for b, c in sorted(buckets.items(), key=lambda x: -x[1]):
        lines.append(f"- {b}: {c}")
    lines.append("")
    # annotated examples
    lines.append("## Annotated Examples")
    lines.append("")
    for idx, (r, p_sql, f_sql, g_sql) in enumerate(examples[:8]):
        lines.append(f"### Example {idx + 1}")
        lines.append(f"**Question:** {r['question']}")
        lines.append(f"**Predicted SQL (SFT+GRPO):** `{p_sql}`")
        lines.append(f"**Gold SQL:** `{g_sql}`")
        lines.append(f"**Frontier SQL:** `{f_sql}`")
        lines.append(f"**Root cause:** {bucket(r['question'], p_sql, g_sql, '')}")
        lines.append("")
    # reverse
    rev = []
    for i, r in enumerate(rows):
        p_sql = parse_sql(sft_preds[i]) if i < len(sft_preds) else None
        f_sql = parse_sql(front_preds[i]) if i < len(front_preds) else None
        g_sql = r["sql"]
        p_ex = execution_accuracy(p_sql, g_sql, r["db_path"])["ex"] if p_sql else 0
        f_ex = execution_accuracy(f_sql, g_sql, r["db_path"])["ex"] if f_sql else 0
        if p_ex == 1 and f_ex == 0:
            rev.append((r, p_sql, f_sql, g_sql))
    lines.append(f"## SFT+GRPO succeeds, Frontier fails: {len(rev)} cases")
    lines.append("")
    os.makedirs("reports", exist_ok=True)
    with open("reports/failure_analysis.md", "w") as f:
        f.write("\n".join(lines))
    print("wrote failure_analysis.md")


if __name__ == "__main__":
    main()
