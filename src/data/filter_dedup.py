"""Deduplication and filtering helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

from datasketch import MinHash, MinHashLSH


def normalize_pair(question: str, sql: str) -> str:
    return " ".join((question + " || " + sql).lower().split())


def exact_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def dedup_exact(records: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for r in records:
        key = exact_hash(normalize_pair(r["question"], r["sql"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def dedup_minhash(records: list[dict], threshold: float = 0.85, num_perm: int = 128) -> list[dict]:
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    out = []
    for idx, r in enumerate(records):
        m = MinHash(num_perm=num_perm)
        for token in normalize_pair(r["question"], r["sql"]).split():
            m.update(token.encode())
        key = f"r{idx}"
        try:
            res = lsh.query(m)
        except Exception:
            res = []
        if res:
            continue
        lsh.insert(key, m)
        out.append(r)
    return out


def filter_valid(records: Iterable[dict], checker) -> list[dict]:
    out = []
    for r in records:
        if checker(r):
            out.append(r)
    return list(out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()
    with open(args.input) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs = dedup_exact(recs)
    recs = dedup_minhash(recs, threshold=args.threshold)
    with open(args.output, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(len(recs))
