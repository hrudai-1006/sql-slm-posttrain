"""DB-level split enforcement and leakage audit across train, val, and test splits."""

from __future__ import annotations

import json
import os
from typing import Any


def load_jsonl(path: str) -> list[dict]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def normalize_text(s: str) -> str:
    return " ".join(s.lower().split())


def ngrams(text: str, n: int = 13) -> set[str]:
    toks = normalize_text(text).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def audit(train_paths: list[str], test_path: str, out_path: str) -> dict[str, Any]:
    train_recs = []
    for p in train_paths:
        train_recs.extend(load_jsonl(p))
    test_recs = load_jsonl(test_path)

    train_dbs = {r.get("db_id") for r in train_recs}
    test_dbs = {r.get("db_id") for r in test_recs}
    shared_dbs = train_dbs & test_dbs

    train_qs = {normalize_text(r["question"]) for r in train_recs}
    test_qs = {normalize_text(r["question"]) for r in test_recs}
    exact_q_leaks = train_qs & test_qs

    train_ngrams: set[str] = set()
    for r in train_recs:
        train_ngrams |= ngrams(r["question"] + " " + r["sql"], 13)
    test_ngram_hits = 0
    for r in test_recs:
        if ngrams(r["question"] + " " + r["sql"], 13) & train_ngrams:
            test_ngram_hits += 1

    train_sqls = {normalize_text(r["sql"]) for r in train_recs}
    test_sqls = {normalize_text(r["sql"]) for r in test_recs}
    sql_leaks = train_sqls & test_sqls

    report = {
        "train_files": train_paths,
        "test_file": test_path,
        "train_examples": len(train_recs),
        "test_examples": len(test_recs),
        "train_dbs": len(train_dbs),
        "test_dbs": len(test_dbs),
        "shared_db_schemas": len(shared_dbs),
        "shared_db_list": sorted(d for d in shared_dbs if d is not None),
        "exact_question_leaks": len(exact_q_leaks),
        "exact_sql_leaks": len(sql_leaks),
        "test_examples_with_13gram_overlap": test_ngram_hits,
        "pass": len(shared_dbs) == 0 and len(exact_q_leaks) == 0 and len(sql_leaks) == 0,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rep = audit(args.train, args.test, args.out)
    print(json.dumps(rep, indent=2))
