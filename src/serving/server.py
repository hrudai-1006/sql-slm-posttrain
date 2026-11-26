"""FastAPI inference wrapper."""

from __future__ import annotations

import os
import time

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="sql-slm")

MODEL_PATH = os.getenv("MODEL_PATH", "")
BACKEND = os.getenv("BACKEND", "transformers")
_model = None
_tokenizer = None


class GenRequest(BaseModel):
    schema_ddl: str
    sample_rows: str = ""
    question: str
    production_guard: bool = False


class ChatRequest(BaseModel):
    messages: list[dict[str, str]]
    model: str | None = None


def _load():
    global _model, _tokenizer
    if _model is not None:
        return
    if not MODEL_PATH:
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map="auto")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/v1/sql/generate")
def generate(req: GenRequest):
    from src.prompts import build_chat_messages, parse_sql
    from src.verifiers.sql_checker import is_read_only, schema_valid, syntax_valid

    _load()
    t0 = time.time()
    if _model is None:
        return {"error": "model not loaded"}
    msgs = build_chat_messages(req.schema_ddl, req.sample_rows, req.question)
    text = _tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    prompt_tokens = inputs["input_ids"].shape[1]
    out = _model.generate(**inputs, max_new_tokens=256, do_sample=False)
    comp = _tokenizer.decode(out[0][prompt_tokens:], skip_special_tokens=True)
    ttft = (time.time() - t0) * 1000
    sql = parse_sql(comp)
    # retry-once guard
    if req.production_guard and (sql is None or not syntax_valid(sql)):
        # re-prompt not implemented; return as is
        pass
    total = (time.time() - t0) * 1000
    return {
        "sql": sql,
        "raw": comp,
        "syntax_valid": bool(sql and syntax_valid(sql)),
        "schema_valid": bool(sql and schema_valid(sql, req.schema_ddl)),
        "read_only": bool(sql and is_read_only(sql)),
        "ttft_ms": round(ttft, 2),
        "total_ms": round(total, 2),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(out[0].shape[0] - prompt_tokens),
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    _load()
    if _model is None:
        return {"error": "model not loaded"}
    text = _tokenizer.apply_chat_template(req.messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    pt = inputs["input_ids"].shape[1]
    out = _model.generate(**inputs, max_new_tokens=256, do_sample=False)
    comp = _tokenizer.decode(out[0][pt:], skip_special_tokens=True)
    return {"choices": [{"message": {"role": "assistant", "content": comp}}]}
