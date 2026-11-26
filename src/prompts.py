"""Shared prompt templates and XML SQL parser."""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given a database schema and a question, "
    "write a single read-only SQLite SELECT query that answers the question. "
    "Output brief reasoning if needed, then the final SQL inside <sql>...</sql>."
)

SQL_BLOCK_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)


def build_user_prompt(schema_ddl: str, sample_rows: str, question: str) -> str:
    return (
        "### Schema\n"
        f"{schema_ddl}\n\n"
        "### Sample rows\n"
        f"{sample_rows}\n\n"
        "### Question\n"
        f"{question}\n\n"
        "### Answer\n"
    )


def build_chat_messages(schema_ddl: str, sample_rows: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(schema_ddl, sample_rows, question)},
    ]


def parse_sql(text: str) -> str | None:
    matches = SQL_BLOCK_RE.findall(text)
    if len(matches) != 1:
        return None
    sql = matches[0].strip()
    if not sql:
        return None
    return sql


def is_concise(text: str, max_chars: int = 1200) -> bool:
    return len(text.strip()) <= max_chars
