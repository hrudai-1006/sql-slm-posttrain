"""Unified async client for local + frontier API."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx


class UnifiedClient:
    def __init__(
        self,
        local_base: str | None = None,
        frontier_base: str | None = None,
        api_key: str | None = None,
    ):
        self.local_base = local_base or os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:8000")
        self.frontier_base = (frontier_base or os.getenv("FRONTIER_API_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("FRONTIER_API_KEY", "")

    async def generate_local(
        self, schema_ddl: str, sample_rows: str, question: str
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=60.0)) as c:
            r = await c.post(
                f"{self.local_base}/v1/sql/generate",
                json={"schema_ddl": schema_ddl, "sample_rows": sample_rows, "question": question},
            )
            r.raise_for_status()
            return r.json()

    async def generate_frontier(
        self, schema_ddl: str, sample_rows: str, question: str, model: str
    ) -> dict[str, Any]:
        from src.prompts import SYSTEM_PROMPT, build_user_prompt

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(schema_ddl, sample_rows, question)},
            ],
            "temperature": 0.0,
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=120.0)) as c:
            for attempt in range(3):
                try:
                    r = await c.post(
                        f"{self.frontier_base}/chat/completions", json=payload, headers=headers
                    )
                    r.raise_for_status()
                    data = r.json()
                    content = data["choices"][0]["message"]["content"]
                    return {"content": content, "raw": data}
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2**attempt)
        return {}
