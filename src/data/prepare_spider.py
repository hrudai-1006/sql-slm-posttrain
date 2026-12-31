"""Prepare official Spider SQLite dataset into contamination-safe JSONL splits.

Splits train_spider.json (140 DBs) at the DB level into:
  - spider_train_sft.jsonl (125 train DBs, balanced easy + hard)
  - spider_train_grpo.jsonl (hard/multi-clause queries from train DBs)
  - spider_val.jsonl (15 held-out train DBs)
Uses official Spider dev.json (20 completely unseen DBs) as:
  - spider_test.jsonl (frozen benchmark)
  - spider_test_subset.jsonl (stratified 200-example fast eval slice)

Every query is verified read-only and executable against its actual .sqlite database.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import uuid
from collections import Counter

from src.verifiers.sandbox import execute_sql
from src.verifiers.sql_checker import is_read_only, syntax_valid


def classify_difficulty(sql: str) -> str:
    """Heuristic Spider-style SQL hardness bucket."""
    s = " ".join(sql.lower().split())
    score = 0
    if " join " in s:
        score += 1
    if " group by " in s:
        score += 1
    if " having " in s:
        score += 1
    if any(kw in s for kw in (" intersect ", " union ", " except ")):
        score += 2
    if s.count("select ") >= 2:
        score += 2
    if " order by " in s:
        score += 1
    if " limit " in s:
        score += 1
    if score == 0:
        return "easy"
    if score <= 2:
        return "medium"
    return "hard"


def _compact_ddl_and_fks(db_path: str, table_meta: dict | None = None, max_tables: int = 20) -> str:
    """Extract clean CREATE TABLE statements (plus FK summary) directly from SQLite."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        rows = cur.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        ddls = []
        fks = []
        for tname, sql in rows[:max_tables]:
            if sql:
                clean = " ".join(line.strip() for line in sql.splitlines() if line.strip())
                clean = " ".join(clean.split())
                if not clean.endswith(";"):
                    clean += ";"
                ddls.append(clean)
            try:
                for fk in cur.execute(f'PRAGMA foreign_key_list("{tname}")').fetchall():
                    # (id, seq, table, from, to, ...)
                    if fk[2] and fk[3] and fk[4]:
                        fks.append(f"{tname}.{fk[3]} = {fk[2]}.{fk[4]}")
            except Exception:
                pass
    finally:
        conn.close()

    # Fall back to tables.json FK metadata if SQLite file lacks explicit FK constraints.
    if not fks and table_meta:
        cols = table_meta.get("column_names_original", [])
        tabs = table_meta.get("table_names_original", [])
        for src_idx, dst_idx in table_meta.get("foreign_keys", []):
            if src_idx < len(cols) and dst_idx < len(cols):
                st, sc = cols[src_idx]
                dt, dc = cols[dst_idx]
                if st >= 0 and dt >= 0 and st < len(tabs) and dt < len(tabs):
                    fks.append(f"{tabs[st]}.{sc} = {tabs[dt]}.{dc}")

    text = "\n".join(ddls)
    if fks:
        unique_fks = list(dict.fromkeys(fks))[:16]
        text += "\n-- Foreign keys: " + "; ".join(unique_fks)
    return text


def _compact_sample_rows(db_path: str, max_tables: int = 12, max_rows: int = 2, max_val_len: int = 40) -> str:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    parts: list[str] = []
    try:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        for t in tables[:max_tables]:
            try:
                cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")').fetchall()]
                rows = cur.execute(f'SELECT * FROM "{t}" LIMIT {max_rows}').fetchall()
            except Exception:
                continue
            if not rows:
                continue
            parts.append(f"-- {t}({', '.join(cols)})")
            for row in rows:
                clipped = []
                for v in row:
                    if isinstance(v, str) and len(v) > max_val_len:
                        clipped.append(repr(v[:max_val_len] + "..."))
                    elif isinstance(v, bytes | bytearray):
                        clipped.append("<blob>")
                    else:
                        clipped.append(repr(v))
                parts.append("(" + ", ".join(clipped) + ")")
    finally:
        conn.close()
    return "\n".join(parts)


def build_records(
    items: list[dict],
    db_root: str,
    table_map: dict[str, dict],
    max_schema_chars: int = 3200,
    verify_exec: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    ddl_cache: dict[str, str] = {}
    sr_cache: dict[str, str] = {}
    records: list[dict] = []
    stats = Counter()

    for ex in items:
        db_id = ex["db_id"]
        question = ex["question"].strip()
        sql = " ".join(ex["query"].strip().rstrip(";").split())
        db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")
        if not os.path.exists(db_path):
            stats["missing_db"] += 1
            continue
        if not is_read_only(sql) or not syntax_valid(sql):
            stats["invalid_or_non_readonly"] += 1
            continue

        if db_id not in ddl_cache:
            ddl_cache[db_id] = _compact_ddl_and_fks(db_path, table_map.get(db_id))
            sr_cache[db_id] = _compact_sample_rows(db_path)

        ddl = ddl_cache[db_id]
        sr = sr_cache[db_id]
        if len(ddl) > max_schema_chars:
            stats["schema_too_long"] += 1
            continue
        # Trim sample rows if combined prompt is still large so it fits cleanly inside max_seq_length.
        if len(ddl) + len(sr) > max_schema_chars + 1200:
            sr = sr[:1000]

        if verify_exec:
            res = execute_sql(db_path, sql, timeout=2.0, row_cap=1000)
            if not res.get("ok"):
                stats["exec_failed"] += 1
                continue

        records.append(
            {
                "id": str(uuid.uuid4()),
                "db_id": db_id,
                "domain": f"spider:{db_id}",
                "difficulty": classify_difficulty(sql),
                "db_path": os.path.relpath(db_path, start="."),
                "schema_ddl": ddl,
                "sample_rows": sr,
                "question": question,
                "sql": sql,
            }
        )
        stats["kept"] += 1
    return records, dict(stats)


def stratified_sample(records: list[dict], k: int, rng: random.Random) -> list[dict]:
    if len(records) <= k:
        return list(records)
    by_diff: dict[str, list[dict]] = {}
    for r in records:
        by_diff.setdefault(r["difficulty"], []).append(r)
    for bucket in by_diff.values():
        rng.shuffle(bucket)
    out: list[dict] = []
    total = len(records)
    remainders = []
    for diff, bucket in sorted(by_diff.items()):
        exact = k * len(bucket) / total
        take = int(exact)
        out.extend(bucket[:take])
        remainders.append((exact - take, diff, bucket[take:]))
    remainders.sort(reverse=True)
    idx = 0
    while len(out) < k and remainders:
        frac, diff, rest = remainders[idx % len(remainders)]
        if rest:
            out.append(rest.pop(0))
        else:
            remainders.pop(idx % len(remainders))
            continue
        idx += 1
    rng.shuffle(out)
    return out


def dump_jsonl(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spider-dir", default="data/raw/spider_data")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-dbs", type=int, default=15)
    parser.add_argument("--test-subset", type=int, default=200)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tables = json.load(open(os.path.join(args.spider_dir, "tables.json")))
    table_map = {t["db_id"]: t for t in tables}
    train_raw = json.load(open(os.path.join(args.spider_dir, "train_spider.json")))
    dev_raw = json.load(open(os.path.join(args.spider_dir, "dev.json")))
    db_root = os.path.join(args.spider_dir, "database")

    train_recs, train_stats = build_records(train_raw, db_root, table_map)
    dev_recs, dev_stats = build_records(dev_raw, db_root, table_map)

    # DB-level split of train_spider into train DBs vs val DBs.
    train_db_ids = sorted({r["db_id"] for r in train_recs})
    rng.shuffle(train_db_ids)
    val_db_set = set(train_db_ids[: args.val_dbs])

    val_recs = [r for r in train_recs if r["db_id"] in val_db_set]
    fit_recs = [r for r in train_recs if r["db_id"] not in val_db_set]

    # Remove any accidental exact question/SQL match between fit and dev test.
    dev_qs = {" ".join(r["question"].lower().split()) for r in dev_recs}
    dev_sqls = {" ".join(r["sql"].lower().split()) for r in dev_recs}
    fit_recs = [
        r
        for r in fit_recs
        if " ".join(r["question"].lower().split()) not in dev_qs
        and " ".join(r["sql"].lower().split()) not in dev_sqls
    ]

    rng.shuffle(fit_recs)
    # Give GRPO a diverse pool of medium/hard executable queries from fit DBs (disjoint from SFT?
    # Yes — keeping GRPO prompts disjoint from SFT examples prevents overfitting to memorized answers!).
    medium_hard = [r for r in fit_recs if r["difficulty"] in ("medium", "hard")]
    easy = [r for r in fit_recs if r["difficulty"] == "easy"]
    rng.shuffle(medium_hard)

    # Hold out 600 medium/hard examples strictly for GRPO RLVR stage; rest go to SFT!
    grpo_recs = medium_hard[:600]
    sft_recs = easy + medium_hard[600:]
    rng.shuffle(sft_recs)

    test_subset = stratified_sample(dev_recs, args.test_subset, rng)

    dump_jsonl(os.path.join(args.out, "spider_train_sft.jsonl"), sft_recs)
    dump_jsonl(os.path.join(args.out, "spider_train_grpo.jsonl"), grpo_recs)
    dump_jsonl(os.path.join(args.out, "spider_val.jsonl"), val_recs)
    dump_jsonl(os.path.join(args.out, "spider_test.jsonl"), dev_recs)
    dump_jsonl(os.path.join(args.out, "spider_test_subset.jsonl"), test_subset)

    manifest = {
        "source": "Spider (Yu et al., 2018, CC-BY-SA-4.0) via HAL-9001/spider-databases",
        "seed": args.seed,
        "train_filter_stats": train_stats,
        "dev_filter_stats": dev_stats,
        "counts": {
            "sft": len(sft_recs),
            "sft_difficulty": dict(Counter(r["difficulty"] for r in sft_recs)),
            "grpo": len(grpo_recs),
            "grpo_difficulty": dict(Counter(r["difficulty"] for r in grpo_recs)),
            "val": len(val_recs),
            "val_dbs": len({r["db_id"] for r in val_recs}),
            "test_full": len(dev_recs),
            "test_dbs": len({r["db_id"] for r in dev_recs}),
            "test_subset": len(test_subset),
            "test_subset_difficulty": dict(Counter(r["difficulty"] for r in test_subset)),
        },
    }
    with open(os.path.join(args.out, "spider_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
