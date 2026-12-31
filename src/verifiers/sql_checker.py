"""SQL syntax, alias-aware schema, and read-only safety checks via sqlglot."""

from __future__ import annotations

import re
import sqlite3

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
    "TRUNCATE",
    "SAVEPOINT",
    "RELEASE",
    "ROLLBACK",
    "COMMIT",
    "BEGIN",
}

_STRIP_STRINGS_AND_COMMENTS_RE = re.compile(
    r"--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"",
    re.DOTALL,
)

_ALLOWED_ROOT_TYPES = tuple(
    t
    for name in ("Select", "Union", "Intersect", "Except", "Subquery")
    if (t := getattr(exp, name, None)) is not None
)

_MUTATING_AST_TYPES = tuple(
    t
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "Pragma",
        "Attach",
        "Detach",
        "Command",
        "Transaction",
        "Commit",
        "Rollback",
        "Merge",
        "Into",
        "TruncateTable",
        "LoadData",
    )
    if (t := getattr(exp, name, None)) is not None
)


def _strip_literals_and_comments(sql: str) -> str:
    return _STRIP_STRINGS_AND_COMMENTS_RE.sub(" ", sql)


def _parse_schema(ddl: str) -> dict[str, set[str]]:
    """Parse CREATE TABLE DDL into {table_lower: {col_lower, ...}}."""
    schema: dict[str, set[str]] = {}
    try:
        for stmt in sqlglot.parse(ddl, read="sqlite"):
            if isinstance(stmt, exp.Create):
                target = stmt.this
                table = (
                    target.this
                    if isinstance(target, exp.Schema) and isinstance(target.this, exp.Table)
                    else stmt.find(exp.Table)
                )
                if table is None or not table.name:
                    continue
                tname = table.name.lower()
                cols: set[str] = set()
                for col in stmt.find_all(exp.ColumnDef):
                    if col.name:
                        cols.add(col.name.lower())
                if cols:
                    schema[tname] = cols
    except Exception:
        schema = {}

    # Fallback regex for any tables sqlglot missed (e.g., unusual SQLite DDL syntax).
    if not schema:
        for m in re.finditer(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[\]]?(\w+)[`\"\[\]]?\s*\((.*?)\)\s*(?:;|$)",
            ddl,
            re.I | re.S,
        ):
            tname = m.group(1).lower()
            body = m.group(2)
            cols = set()
            depth = 0
            buf: list[str] = []
            parts: list[str] = []
            for ch in body:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth = max(0, depth - 1)
                if ch == "," and depth == 0:
                    parts.append("".join(buf))
                    buf = []
                else:
                    buf.append(ch)
            if buf:
                parts.append("".join(buf))
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                first = part.split()[0].strip('"`[]')
                if first and not first.upper().startswith(
                    ("PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT")
                ):
                    cols.add(first.lower())
            if cols:
                schema[tname] = cols
    return schema


def schema_tables_columns(ddl: str) -> dict[str, list[str]]:
    parsed = _parse_schema(ddl)
    return {k: sorted(v) for k, v in sorted(parsed.items())}


def is_read_only(sql: str) -> bool:
    """Verify SQL is a single read-only SELECT/set-operation statement."""
    if not sql or not sql.strip():
        return False
    # Allow an optional single trailing semicolon, reject multi-statement payloads.
    stripped_semi = sql.strip().rstrip(";").strip()
    if not stripped_semi:
        return False
    uncommented = _strip_literals_and_comments(stripped_semi)
    if ";" in uncommented:
        return False
    upper = uncommented.upper()
    for kw in MUTATING_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper):
            # Allow SQLite REPLACE(str, a, b) string function inside SELECT.
            if kw == "REPLACE" and re.search(r"\bREPLACE\s*\(", upper):
                continue
            return False
    try:
        stmts = sqlglot.parse(stripped_semi, read="sqlite")
    except Exception:
        return False
    if len(stmts) != 1 or stmts[0] is None:
        return False
    root = stmts[0]
    if not isinstance(root, _ALLOWED_ROOT_TYPES):
        return False
    for node in root.walk():
        if isinstance(node, _MUTATING_AST_TYPES):
            return False
    return True


def syntax_valid(sql: str) -> bool:
    if not sql or not sql.strip():
        return False
    stripped_semi = sql.strip().rstrip(";").strip()
    if not stripped_semi:
        return False
    try:
        stmts = sqlglot.parse(stripped_semi, read="sqlite")
    except Exception:
        return False
    return len(stmts) == 1 and stmts[0] is not None


def _collect_aliases_and_sources(stmt: exp.Expression, schema: dict[str, set[str]]):
    """Collect CTE names, subquery aliases, and alias -> real table mappings."""
    cte_names: set[str] = {
        c.alias_or_name.lower() for c in stmt.find_all(exp.CTE) if c.alias_or_name
    }
    derived_aliases: set[str] = set()
    for sq in stmt.find_all(exp.Subquery):
        alias = sq.alias
        if alias:
            derived_aliases.add(alias.lower())

    alias_to_table: dict[str, str] = {}
    for table in stmt.find_all(exp.Table):
        tname = table.name.lower()
        if not tname:
            continue
        if tname in schema:
            alias_to_table[tname] = tname
        alias = table.alias.lower() if table.alias else ""
        if alias and tname in schema:
            alias_to_table[alias] = tname
        elif alias and tname in cte_names:
            derived_aliases.add(alias)

    output_aliases: set[str] = set()
    for al in stmt.find_all(exp.Alias):
        if al.alias:
            output_aliases.add(al.alias.lower())

    return cte_names, derived_aliases, alias_to_table, output_aliases


def schema_valid(sql: str, ddl: str) -> bool:
    """Validate referenced tables and columns against schema DDL (alias/CTE/subquery-aware)."""
    if not syntax_valid(sql):
        return False
    schema = _parse_schema(ddl)
    if not schema:
        return True
    try:
        stmt = sqlglot.parse_one(sql.strip().rstrip(";"), read="sqlite")
    except Exception:
        return False

    cte_names, derived_aliases, alias_to_table, output_aliases = _collect_aliases_and_sources(
        stmt, schema
    )

    # Validate every table reference is in the schema or is a CTE.
    for table in stmt.find_all(exp.Table):
        tname = table.name.lower()
        if not tname:
            continue
        if tname in cte_names or tname in schema:
            continue
        return False

    all_cols: set[str] = set()
    for cols in schema.values():
        all_cols |= cols

    # Validate every column reference.
    for col in stmt.find_all(exp.Column):
        cname = col.name.lower()
        if not cname or cname == "*":
            continue
        qualifier = col.table.lower() if col.table else None
        if qualifier:
            if qualifier in cte_names or qualifier in derived_aliases:
                continue
            resolved = alias_to_table.get(qualifier)
            if resolved is None:
                return False
            if cname not in schema[resolved]:
                return False
        else:
            # Unqualified column may be a real column, SELECT alias, or CTE/subquery output.
            if cname in all_cols or cname in output_aliases:
                continue
            # SQLite accepts double-quoted string literals (e.g., WHERE country = "France"),
            # which sqlglot parses as quoted unqualified Column nodes on comparison RHS.
            if isinstance(col.this, exp.Identifier) and col.this.quoted:
                parent = col.parent
                if (
                    isinstance(
                        parent,
                        exp.EQ | exp.NEQ | exp.GT | exp.GTE | exp.LT | exp.LTE | exp.Like | exp.ILike,
                    )
                    and col.arg_key == "expression"
                ):
                    continue
                if isinstance(parent, exp.In) and col.arg_key == "expressions":
                    continue
                if isinstance(parent, exp.Between) and col.arg_key in ("low", "high"):
                    continue
            if cte_names or derived_aliases:
                # Could reference a computed column from a CTE/derived table.
                continue
            return False
    return True


def extract_tables(sql: str) -> set[str]:
    try:
        stmt = sqlglot.parse_one(sql.strip().rstrip(";"), read="sqlite")
    except Exception:
        return set()
    return {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}


def explain_ok(sql: str, db_path: str) -> bool:
    if not is_read_only(sql):
        return False
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only=ON")
        conn.execute(f"EXPLAIN QUERY PLAN {sql.strip().rstrip(';')}")
        return True
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()
