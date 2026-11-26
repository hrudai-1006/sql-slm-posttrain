"""Safe read-only SQLite execution with timeout and row cap."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

ROW_CAP_DEFAULT = 1000
TIMEOUT_DEFAULT = 2.0

_WORKER = r"""
import json, sqlite3, sys
db_path = sys.argv[1]
sql = sys.argv[2]
row_cap = int(sys.argv[3])
try:
    conn = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchmany(row_cap + 1)
    truncated = len(rows) > row_cap
    rows = rows[:row_cap]
    out = {"ok": True, "columns": cols, "rows": [list(r) for r in rows], "truncated": truncated}
    conn.close()
except Exception as e:
    out = {"ok": False, "error": str(e), "columns": [], "rows": [], "truncated": False}
print(json.dumps(out, default=str))
"""


def execute_sql(
    db_path: str, sql: str, timeout: float = TIMEOUT_DEFAULT, row_cap: int = ROW_CAP_DEFAULT
) -> dict[str, Any]:
    from .sql_checker import is_read_only, syntax_valid

    if not is_read_only(sql) or not syntax_valid(sql):
        return {
            "ok": False,
            "error": "rejected non-read-only or invalid sql",
            "columns": [],
            "rows": [],
            "truncated": False,
        }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER, db_path, sql, str(row_cap)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "columns": [], "rows": [], "truncated": False}
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": proc.stderr.strip() or "subprocess error",
            "columns": [],
            "rows": [],
            "truncated": False,
        }
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {
            "ok": False,
            "error": "bad worker output",
            "columns": [],
            "rows": [],
            "truncated": False,
        }


def _normalize_value(v: Any) -> tuple:
    if v is None:
        return ("null",)
    if isinstance(v, bool):
        return ("bool", int(v))
    if isinstance(v, int | float):
        return ("num", float(v))
    if isinstance(v, bytes | bytearray):
        return ("bytes", bytes(v).hex())
    return ("str", str(v))


def _normalize_row(row: list[Any]) -> tuple:
    return tuple(_normalize_value(v) for v in row)


def execution_accuracy(
    pred_sql: str, gold_sql: str, db_path: str, timeout: float = TIMEOUT_DEFAULT
) -> dict[str, Any]:
    gold_res = execute_sql(db_path, gold_sql, timeout=timeout)
    pred_res = execute_sql(db_path, pred_sql, timeout=timeout)
    if not gold_res.get("ok"):
        return {
            "ex": 0,
            "pred_ok": pred_res.get("ok", False),
            "gold_ok": False,
            "error": "gold failed",
        }
    if not pred_res.get("ok"):
        return {"ex": 0, "pred_ok": False, "gold_ok": True, "error": pred_res.get("error")}
    import re

    order_sensitive = bool(re.search(r"\bORDER\s+BY\b", gold_sql, re.I)) or bool(
        re.search(r"\bLIMIT\b", gold_sql, re.I)
    )
    pred_rows = [_normalize_row(r) for r in pred_res["rows"]]
    gold_rows = [_normalize_row(r) for r in gold_res["rows"]]
    if order_sensitive:
        match = pred_rows == gold_rows
    else:
        from collections import Counter

        match = Counter(pred_rows) == Counter(gold_rows)
    return {
        "ex": 1 if match else 0,
        "pred_ok": True,
        "gold_ok": True,
        "order_sensitive": order_sensitive,
    }
