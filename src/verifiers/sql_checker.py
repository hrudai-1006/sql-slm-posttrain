"""SQL syntax, schema, and read-only checks via sqlglot."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

MUTATING_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "REPLACE",
}


def _parse_schema(ddl: str) -> dict[str, set[str]]:
    schema: dict[str, set[str]] = {}
    for stmt in sqlglot.parse(ddl, read="sqlite"):
        if isinstance(stmt, exp.Create):
            table = stmt.find(exp.Table)
            if table is None:
                continue
            tname = table.name.lower()
            cols: set[str] = set()
            for col in stmt.find_all(exp.ColumnDef):
                cols.add(col.name.lower())
            schema[tname] = cols
    # fallback: regex for CREATE TABLE
    if not schema:
        for m in re.finditer(r"CREATE\s+TABLE\s+(\w+)\s*\((.*?)\)", ddl, re.I | re.S):
            tname = m.group(1).lower()
            body = m.group(2)
            cols = set()
            for part in body.split(","):
                part = part.strip()
                if not part:
                    continue
                name = part.split()[0].strip('"`[]')
                if name and not name.upper().startswith(
                    ("PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT")
                ):
                    cols.add(name.lower())
            schema[tname] = cols
    return schema


def is_read_only(sql: str) -> bool:
    upper = sql.upper()
    for kw in MUTATING_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper):
            return False
    try:
        stmts = sqlglot.parse(sql, read="sqlite")
    except Exception:
        return False
    if len(stmts) != 1 or stmts[0] is None:
        return False
    root = stmts[0]
    mutating_types = [exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Alter, exp.Create, exp.Pragma]
    for name in ("Attach", "Detach"):
        t = getattr(exp, name, None)
        if t is not None:
            mutating_types.append(t)
    for node in root.walk():
        if isinstance(node, tuple(mutating_types)):
            return False
    return True


def syntax_valid(sql: str) -> bool:
    try:
        stmts = sqlglot.parse(sql, read="sqlite")
    except Exception:
        return False
    return len(stmts) == 1 and stmts[0] is not None


def schema_valid(sql: str, ddl: str) -> bool:
    if not syntax_valid(sql):
        return False
    schema = _parse_schema(ddl)
    if not schema:
        return True
    try:
        stmt = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return False
    # validate tables
    for table in stmt.find_all(exp.Table):
        if table.name.lower() not in schema:
            # could be alias/cte; skip if defined as CTE
            continue
    # collect cte names
    cte_names = {c.alias_or_name.lower() for c in stmt.find_all(exp.CTE)}
    for table in stmt.find_all(exp.Table):
        tname = table.name.lower()
        if tname in cte_names:
            continue
        if tname in schema:
            continue
        # unknown table
        return False
    # validate qualified columns
    for col in stmt.find_all(exp.Column):
        tname = col.table.lower() if col.table else None
        cname = col.name.lower()
        if cname == "*":
            continue
        if tname:
            if tname in cte_names:
                continue
            if tname in schema and cname not in schema[tname]:
                return False
            if tname not in schema and tname not in cte_names:
                # unknown qualifier
                return False
        else:
            # unqualified: ensure column exists in at least one schema table
            if not any(cname in cols for cols in schema.values()):
                return False
    return True


def extract_tables(sql: str) -> set[str]:
    try:
        stmt = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return set()
    return {t.name.lower() for t in stmt.find_all(exp.Table)}


def explain_ok(sql: str, db_path: str) -> bool:
    import sqlite3

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        conn.close()
        return True
    except Exception:
        return False
