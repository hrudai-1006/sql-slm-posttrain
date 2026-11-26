"""TRL-compatible GRPO reward functions."""

from __future__ import annotations

from typing import Any

from ..prompts import parse_sql
from .sandbox import execution_accuracy
from .sql_checker import is_read_only, schema_valid, syntax_valid


def _to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for m in completion:
            if isinstance(m, dict):
                parts.append(str(m.get("content", "")))
            else:
                parts.append(str(m))
        return "\n".join(parts)
    if isinstance(completion, dict):
        return str(completion.get("content", completion))
    return str(completion)


def _get(kwargs: dict[str, Any], key: str, idx: int, default=None):
    v = kwargs.get(key, default)
    if isinstance(v, list | tuple):
        if idx < len(v):
            return v[idx]
        return default
    return v


def format_reward(completions, **kwargs) -> list[float]:
    scores = []
    for _i, c in enumerate(completions):
        text = _to_text(c)
        sql = parse_sql(text)
        if sql is not None and len(text.strip()) <= 1500:
            scores.append(0.2)
        else:
            scores.append(0.0)
    return scores


def syntax_and_safety_reward(completions, **kwargs) -> list[float]:
    scores = []
    for i, c in enumerate(completions):
        text = _to_text(c)
        sql = parse_sql(text)
        if sql is None:
            scores.append(-0.5)
            continue
        db_path = _get(kwargs, "db_path", i)
        if not is_read_only(sql) or not syntax_valid(sql):
            scores.append(-0.5)
            continue
        ok = True
        if db_path:
            from .sql_checker import explain_ok

            ok = explain_ok(sql, db_path)
        scores.append(0.3 if ok else -0.5)
    return scores


def schema_reward(completions, **kwargs) -> list[float]:
    scores = []
    for i, c in enumerate(completions):
        text = _to_text(c)
        sql = parse_sql(text)
        ddl = _get(kwargs, "schema_ddl", i) or _get(kwargs, "schema", i)
        if sql is None or not ddl:
            scores.append(0.0)
            continue
        scores.append(0.2 if schema_valid(sql, ddl) else 0.0)
    return scores


def execution_accuracy_reward(completions, **kwargs) -> list[float]:
    scores = []
    for i, c in enumerate(completions):
        text = _to_text(c)
        sql = parse_sql(text)
        gold = _get(kwargs, "gold_sql", i) or _get(kwargs, "sql", i)
        db_path = _get(kwargs, "db_path", i)
        if sql is None or not gold or not db_path:
            scores.append(0.0)
            continue
        res = execution_accuracy(sql, gold, db_path)
        if res.get("ex") == 1:
            scores.append(1.5)
        elif res.get("pred_ok"):
            scores.append(0.1)
        else:
            scores.append(0.0)
    return scores
