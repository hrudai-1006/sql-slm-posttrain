"""Safe read-only SQLite execution with C-level authorizer, timeout, row cap, and gold cache."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from functools import lru_cache
from typing import Any

ROW_CAP_DEFAULT = 1000
TIMEOUT_DEFAULT = 2.0

_ALLOWED_SQLITE_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
# SQLITE_RECURSIVE may not exist on older Python builds.
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_SQLITE_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)

_WORKER = r"""
import json, sqlite3, sys, time
db_path = sys.argv[1]
sql = sys.argv[2]
row_cap = int(sys.argv[3])
timeout = float(sys.argv[4])
deadline = time.monotonic() + timeout
conn = None
try:
    conn = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    def auth(action, arg1, arg2, db, trigger):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    conn.set_authorizer(auth)
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchmany(row_cap + 1)
    truncated = len(rows) > row_cap
    rows = rows[:row_cap]
    out = {"ok": True, "columns": cols, "rows": [list(r) for r in rows], "truncated": truncated}
except Exception as e:
    out = {"ok": False, "error": str(e), "columns": [], "rows": [], "truncated": False}
finally:
    if conn is not None:
        conn.close()
print(json.dumps(out, default=str))
"""


def _execute_in_process(
    db_path: str, sql: str, timeout: float, row_cap: int
) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {
            "ok": False,
            "error": f"database not found: {db_path}",
            "columns": [],
            "rows": [],
            "truncated": False,
        }
    deadline = time.monotonic() + timeout
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout)
        conn.execute("PRAGMA query_only=ON")

        def _authorizer(action, arg1, arg2, db_name, trigger_name):
            if action in _ALLOWED_SQLITE_ACTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(row_cap + 1)
        truncated = len(rows) > row_cap
        rows = rows[:row_cap]
        return {
            "ok": True,
            "columns": cols,
            "rows": [list(r) for r in rows],
            "truncated": truncated,
        }
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            msg = "timeout"
        return {"ok": False, "error": msg, "columns": [], "rows": [], "truncated": False}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "columns": [], "rows": [], "truncated": False}
    finally:
        if conn is not None:
            conn.close()


def execute_sql(
    db_path: str,
    sql: str,
    timeout: float = TIMEOUT_DEFAULT,
    row_cap: int = ROW_CAP_DEFAULT,
    use_subprocess: bool = False,
) -> dict[str, Any]:
    """Execute read-only SQLite query safely with timeout and row cap.

    Defaults to SQLite's native C-level authorizer + progress handler + read-only URI
    for ~200x lower latency during GRPO and batch evaluation. Pass use_subprocess=True
    for full OS-process isolation (e.g. untrusted interactive execution).
    """
    from .sql_checker import is_read_only, syntax_valid

    if not is_read_only(sql) or not syntax_valid(sql):
        return {
            "ok": False,
            "error": "rejected non-read-only or invalid sql",
            "columns": [],
            "rows": [],
            "truncated": False,
        }
    clean_sql = sql.strip().rstrip(";").strip()
    if not use_subprocess:
        return _execute_in_process(db_path, clean_sql, timeout=timeout, row_cap=row_cap)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER, db_path, clean_sql, str(row_cap), str(timeout)],
            capture_output=True,
            text=True,
            timeout=timeout + 1.0,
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
        fv = round(float(v), 6)
        if fv == 0.0:
            fv = 0.0
        return ("num", fv)
    if isinstance(v, bytes | bytearray):
        return ("bytes", bytes(v).hex())
    return ("str", str(v))


def _normalize_row(row: list[Any]) -> tuple:
    return tuple(_normalize_value(v) for v in row)


@lru_cache(maxsize=8192)
def _cached_gold_result(db_path: str, gold_sql: str, timeout: float, row_cap: int):
    res = execute_sql(db_path, gold_sql, timeout=timeout, row_cap=row_cap)
    if not res.get("ok"):
        return False, ()
    return True, tuple(_normalize_row(r) for r in res["rows"])


def clear_gold_cache() -> None:
    _cached_gold_result.cache_clear()


def execution_accuracy(
    pred_sql: str,
    gold_sql: str,
    db_path: str,
    timeout: float = TIMEOUT_DEFAULT,
    row_cap: int = ROW_CAP_DEFAULT,
) -> dict[str, Any]:
    gold_ok, gold_rows = _cached_gold_result(db_path, gold_sql, timeout, row_cap)
    pred_res = execute_sql(db_path, pred_sql, timeout=timeout, row_cap=row_cap)
    if not gold_ok:
        return {
            "ex": 0,
            "pred_ok": pred_res.get("ok", False),
            "gold_ok": False,
            "error": "gold failed",
        }
    if not pred_res.get("ok"):
        return {
            "ex": 0,
            "pred_ok": False,
            "gold_ok": True,
            "error": pred_res.get("error"),
        }
    order_sensitive = bool(re.search(r"\bORDER\s+BY\b", gold_sql, re.I)) or bool(
        re.search(r"\bLIMIT\b", gold_sql, re.I)
    )
    pred_rows = tuple(_normalize_row(r) for r in pred_res["rows"])
    if order_sensitive:
        match = pred_rows == gold_rows
    else:
        match = Counter(pred_rows) == Counter(gold_rows)
    return {
        "ex": 1 if match else 0,
        "pred_ok": True,
        "gold_ok": True,
        "order_sensitive": order_sensitive,
        "pred_row_count": len(pred_rows),
        "gold_row_count": len(gold_rows),
    }
