"""Shared prompt templates and XML SQL parser."""

from __future__ import annotations

import re
from typing import Any

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given a database schema and a question, "
    "write a single read-only SQLite SELECT query that answers the question. "
    "Return only the SQL query inside <sql>...</sql>."
)

SQL_BLOCK_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def build_user_prompt(schema_ddl: str, sample_rows: str, question: str) -> str:
    parts = [
        "### Schema",
        schema_ddl.strip(),
    ]
    if sample_rows and sample_rows.strip():
        parts.extend(["", "### Sample rows", sample_rows.strip()])
    parts.extend(["", "### Question", question.strip(), "", "### Answer", ""])
    return "\n".join(parts)


def build_chat_messages(schema_ddl: str, sample_rows: str, question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(schema_ddl, sample_rows, question)},
    ]


def render_chat_prompt(
    tokenizer: Any,
    schema_ddl: str,
    sample_rows: str,
    question: str,
    enable_thinking: bool = False,
) -> str:
    """Render chat prompt with Qwen3 thinking disabled by default for fast, concise SQL output."""
    msgs = build_chat_messages(schema_ddl, sample_rows, question)
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def strip_think_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def parse_sql(text: str) -> str | None:
    """Extract exactly one SQL statement inside <sql>...</sql> (ignoring optional <think> blocks)."""
    cleaned = strip_think_blocks(text)
    matches = SQL_BLOCK_RE.findall(cleaned)
    if len(matches) != 1:
        return None
    sql = matches[0].strip()
    if sql.startswith("```"):
        lines = [ln for ln in sql.splitlines() if not ln.strip().startswith("```")]
        sql = "\n".join(lines).strip()
    if not sql:
        return None
    return sql


def is_concise(text: str, max_chars: int = 1200) -> bool:
    return len(text.strip()) <= max_chars
