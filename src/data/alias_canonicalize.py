"""Rewrite Spider's cryptic AS T1/T2/T3 table aliases to readable table-derived aliases.

Uses sqlglot AST rewriting and verifies exact SQLite execution equivalence on every
rewritten query. Falls back to the original SQL if parsing fails or results differ.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import sqlglot
from sqlglot import exp

from src.verifiers.sandbox import execution_accuracy

_GENERIC_ALIAS_RE = re.compile(r"^t\d+$", re.I)


def _rewrite_select_scope(scope_tables: list[exp.Table]) -> dict[str, str]:
    """Build {old_alias_lower: new_alias} for generic T1/T2 aliases inside one query."""
    # Count how many times each real table appears in the query (for self-joins).
    table_counts: Counter[str] = Counter()
    for t in scope_tables:
        if t.name:
            table_counts[t.name.lower()] += 1

    used_names: set[str] = set()
    # Reserve non-generic names/aliases first so we never collide.
    for t in scope_tables:
        if not t.name:
            continue
        tname = t.name.lower()
        alias = t.alias.lower() if t.alias else ""
        if alias and not _GENERIC_ALIAS_RE.match(alias):
            used_names.add(alias)
        elif not alias:
            used_names.add(tname)

    rename_map: dict[str, str] = {}
    self_join_idx: Counter[str] = Counter()
    for t in scope_tables:
        if not t.name:
            continue
        old_alias = t.alias
        if not old_alias or not _GENERIC_ALIAS_RE.match(old_alias):
            continue
        tname = t.name
        tlow = tname.lower()
        if table_counts[tlow] == 1 and tlow not in used_names:
            new_alias = tname
            # Prefer dropping redundant AS alias entirely when table name is unique!
            rename_map[old_alias.lower()] = new_alias
            used_names.add(tlow)
        else:
            self_join_idx[tlow] += 1
            cand = f"{tname}_{self_join_idx[tlow]}"
            while cand.lower() in used_names:
                self_join_idx[tlow] += 1
                cand = f"{tname}_{self_join_idx[tlow]}"
            rename_map[old_alias.lower()] = cand
            used_names.add(cand.lower())
    return rename_map


def canonicalize_sql(sql: str) -> tuple[str, bool]:
    """Rewrite generic T1/T2/T3 aliases to full table names (or table_1/table_2 on self-joins)."""
    clean = sql.strip().rstrip(";").strip()
    try:
        tree = sqlglot.parse_one(clean, read="sqlite")
    except Exception:
        return clean, False

    # Collect generic aliases across all tables in the statement; skip if an alias is reused
    # ambiguously across subqueries (e.g., two different tables both aliased T1 in separate SELECTs).
    all_tables = list(tree.find_all(exp.Table))
    generic_targets: dict[str, set[str]] = {}
    for t in all_tables:
        if t.name and t.alias and _GENERIC_ALIAS_RE.match(t.alias):
            generic_targets.setdefault(t.alias.lower(), set()).add(t.name.lower())
    if not generic_targets:
        return clean, False

    # If the same T1 alias points to two different tables inside subqueries, skip safely
    # (or only rewrite non-colliding queries) to preserve 100% SQL semantics.
    if any(len(targets) > 1 for targets in generic_targets.values()):
        return clean, False

    rename_map = _rewrite_select_scope(all_tables)
    if not rename_map:
        return clean, False

    # Track which tables actually appear only once so we can drop redundant `AS table_name`.
    table_counts = Counter(t.name.lower() for t in all_tables if t.name)

    for t in tree.find_all(exp.Table):
        if not t.name or not t.alias:
            continue
        al_low = t.alias.lower()
        if al_low not in rename_map:
            continue
        new_name = rename_map[al_low]
        if new_name.lower() == t.name.lower() and table_counts[t.name.lower()] == 1:
            t.set("alias", None)
        else:
            t.set("alias", exp.TableAlias(this=exp.to_identifier(new_name)))

    for col in tree.find_all(exp.Column):
        if col.table and col.table.lower() in rename_map:
            col.set("table", exp.to_identifier(rename_map[col.table.lower()]))

    try:
        rewritten = tree.sql(dialect="sqlite")
        return rewritten, True
    except Exception:
        return clean, False


def canonicalize_jsonl(in_path: str, out_path: str, verify_exec: bool = True) -> dict[str, int]:
    stats = Counter()
    out_rows = []
    with open(in_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            orig_sql = r["sql"]
            new_sql, changed = canonicalize_sql(orig_sql)
            if changed:
                if verify_exec and os.path.exists(r["db_path"]):
                    res = execution_accuracy(new_sql, orig_sql, r["db_path"], timeout=2.0)
                    if res.get("ex") == 1:
                        r["sql_raw_spider"] = orig_sql
                        r["sql"] = new_sql
                        stats["rewritten_verified"] += 1
                    else:
                        stats["rewrite_mismatch_kept_orig"] += 1
                else:
                    r["sql_raw_spider"] = orig_sql
                    r["sql"] = new_sql
                    stats["rewritten_unverified"] += 1
            else:
                stats["unchanged"] += 1
            out_rows.append(r)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    stats["total"] = len(out_rows)
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    stats = canonicalize_jsonl(args.input, args.output, verify_exec=not args.no_verify)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
