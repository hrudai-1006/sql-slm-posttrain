"""FastAPI inference & SQL SLM Workbench server."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.prompts import parse_sql, render_chat_prompt
from src.verifiers.sandbox import execute_sql
from src.verifiers.sql_checker import (
    is_read_only,
    schema_tables_columns,
    schema_valid,
    syntax_valid,
)

app = FastAPI(title="SQL SLM Workbench", version="0.2.0")

MODEL_PATH = os.getenv("MODEL_PATH", "")
BACKEND = os.getenv("BACKEND", "transformers")
FRONTEND_DIR = os.path.join(os.getcwd(), "frontend")
ASSETS_DIR = os.path.join(os.getcwd(), "assets")
REPORTS_DIR = os.path.join(os.getcwd(), "reports")

if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
if os.path.isdir(ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

_model = None
_tokenizer = None
_db_registry: dict[str, dict[str, Any]] | None = None


class GenRequest(BaseModel):
    schema_ddl: str = ""
    sample_rows: str = ""
    question: str
    db_id: str | None = None
    execute: bool = False
    production_guard: bool = True
    max_new_tokens: int = 160


class ExecRequest(BaseModel):
    db_id: str
    sql: str


class ChatRequest(BaseModel):
    messages: list[dict[str, str]]
    model: str | None = None


def _get_registry() -> dict[str, dict[str, Any]]:
    """Build strict allowlist of demo SQLite databases from test splits."""
    global _db_registry
    if _db_registry is not None:
        return _db_registry
    reg: dict[str, dict[str, Any]] = {}
    for suite_name, path in [
        ("spider_test", "data/spider_test_subset.jsonl"),
        ("synthetic_ood", "data/test.jsonl"),
    ]:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                db_id = r["db_id"]
                if not os.path.exists(r["db_path"]):
                    continue
                key = f"{suite_name}:{db_id}"
                if key not in reg:
                    if len(reg) >= 32:
                        continue
                    reg[key] = {
                        "id": key,
                        "db_id": db_id,
                        "suite": suite_name,
                        "db_path": r["db_path"],
                        "schema_ddl": r["schema_ddl"],
                        "sample_rows": r.get("sample_rows", ""),
                        "tables": schema_tables_columns(r["schema_ddl"]),
                        "examples": [],
                    }
                if len(reg[key]["examples"]) < 4:
                    reg[key]["examples"].append(
                        {
                            "question": r["question"],
                            "gold_sql": r["sql"],
                            "difficulty": r.get("difficulty", ""),
                        }
                    )
    _db_registry = reg
    return reg


def _load_model() -> None:
    global _model, _tokenizer
    if _model is not None:
        return
    if not MODEL_PATH or not (os.path.exists(MODEL_PATH) or "/" in MODEL_PATH):
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    _model.eval()


def _run_generation(schema_ddl: str, sample_rows: str, question: str, max_new: int = 160) -> tuple[str, int, int, float]:
    import torch

    prompt = render_chat_prompt(_tokenizer, schema_ddl, sample_rows, question, enable_thinking=False)
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = _model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=_tokenizer.pad_token_id,
            eos_token_id=_tokenizer.eos_token_id,
            use_cache=True,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    comp_ids = out[0, prompt_tokens:]
    comp = _tokenizer.decode(comp_ids, skip_special_tokens=True)
    return comp, prompt_tokens, int(comp_ids.shape[0]), elapsed_ms


@app.get("/")
def index():
    idx = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(idx):
        return FileResponse(idx)
    return {"service": "sql-slm-workbench", "docs": "/docs"}


@app.get("/health")
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_path": MODEL_PATH or None,
        "databases": len(_get_registry()),
    }


@app.get("/api/databases")
def list_databases():
    reg = _get_registry()
    items = [
        {
            "id": v["id"],
            "db_id": v["db_id"],
            "suite": v["suite"],
            "schema_ddl": v["schema_ddl"],
            "sample_rows": v["sample_rows"],
            "tables": v["tables"],
            "examples": v["examples"],
        }
        for v in reg.values()
    ]
    return {"databases": items}


@app.post("/api/execute")
def execute_sandbox(req: ExecRequest):
    reg = _get_registry()
    db_info = reg.get(req.db_id)
    if db_info is None:
        raise HTTPException(status_code=404, detail=f"Unknown database id: {req.db_id}")
    ro = is_read_only(req.sql)
    syn = syntax_valid(req.sql)
    sch = schema_valid(req.sql, db_info["schema_ddl"]) if syn else False
    t0 = time.perf_counter()
    res = execute_sql(db_info["db_path"], req.sql, timeout=2.0, row_cap=100, use_subprocess=False)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "read_only": ro,
        "syntax_valid": syn,
        "schema_valid": sch,
        "latency_ms": ms,
        **res,
    }


@app.get("/api/benchmarks")
def get_benchmarks():
    def _load(name: str):
        p = os.path.join(REPORTS_DIR, name)
        return json.load(open(p)) if os.path.exists(p) else None

    return {
        "ablation": _load("ablation_results.json"),
        "contamination_spider": _load("contamination_audit.json"),
        "contamination_synth": _load("contamination_audit_synth.json"),
        "sft": _load("sft_train_metrics.json"),
        "grpo": _load("grpo_train_metrics.json"),
        "charts": {
            "ablation": os.path.exists(os.path.join(ASSETS_DIR, "ablation_spider.png")),
            "difficulty": os.path.exists(os.path.join(ASSETS_DIR, "difficulty_breakdown.png")),
            "curves": os.path.exists(os.path.join(ASSETS_DIR, "training_curves.png")),
        },
    }


@app.get("/api/compare")
def get_compare(
    suite: str = Query("spider_test"),
    difficulty: str = Query("all"),
    outcome: str = Query("all"),
    limit: int = Query(50, ge=1, le=200),
):
    p = os.path.join(REPORTS_DIR, "eval_preds.json")
    if not os.path.exists(p):
        return {"suites": [], "variants": [], "cases": [], "total": 0}
    data = json.load(open(p))
    suites = data.get("suites", {})
    if suite not in suites:
        suite = next(iter(suites), "")
    payload = suites.get(suite, {})
    cases = payload.get("cases", [])
    variants = list(payload.get("preds", {}).keys())

    filtered = []
    for c in cases:
        if difficulty != "all" and c.get("difficulty") != difficulty:
            continue
        if outcome == "grpo_wins" and not (c.get("sft_ex") == 0 and c.get("sft_grpo_ex") == 1):
            continue
        if outcome == "sft_beats_base" and not (c.get("base_ex") == 0 and c.get("sft_ex") == 1):
            continue
        if outcome == "final_wins" and variants and c.get(f"{variants[-1]}_ex") != 1:
            continue
        if outcome == "failures" and variants and c.get(f"{variants[-1]}_ex") != 0:
            continue
        filtered.append(c)

    return {
        "suites": list(suites.keys()),
        "active_suite": suite,
        "variants": variants,
        "total": len(filtered),
        "cases": filtered[:limit],
    }


@app.post("/v1/sql/generate")
def generate(req: GenRequest):
    schema_ddl = req.schema_ddl
    sample_rows = req.sample_rows
    db_path = None
    if req.db_id:
        db_info = _get_registry().get(req.db_id)
        if db_info is None:
            raise HTTPException(status_code=404, detail=f"Unknown database id: {req.db_id}")
        schema_ddl = schema_ddl or db_info["schema_ddl"]
        sample_rows = sample_rows or db_info["sample_rows"]
        db_path = db_info["db_path"]

    if not schema_ddl.strip():
        raise HTTPException(status_code=400, detail="Provide schema_ddl or a valid db_id.")

    _load_model()
    if _model is None:
        return {
            "error": "No model loaded. Start server with MODEL_PATH=checkpoints/grpo_merged.",
            "sql": None,
        }

    comp, prompt_tokens, comp_tokens, total_ms = _run_generation(
        schema_ddl, sample_rows, req.question, max_new=req.max_new_tokens
    )
    sql = parse_sql(comp)
    retried = False

    # Production guard: retry once with explicit verifier feedback if invalid/unsafe/bad schema.
    if req.production_guard:
        reason = None
        if sql is None:
            reason = "Your previous output did not contain exactly one <sql>...</sql> block."
        elif not is_read_only(sql):
            reason = f"Your previous query was rejected as non-read-only: {sql}"
        elif not syntax_valid(sql):
            reason = f"Your previous query had a SQLite syntax error: {sql}"
        elif not schema_valid(sql, schema_ddl):
            reason = f"Your previous query referenced an invalid table or column not in the schema: {sql}"
        if reason is not None:
            retried = True
            guided_q = f"{req.question.strip()}\n\nNote: {reason} Fix it and return only valid read-only SQL inside <sql>...</sql>."
            comp2, pt2, ct2, ms2 = _run_generation(
                schema_ddl, sample_rows, guided_q, max_new=req.max_new_tokens
            )
            sql2 = parse_sql(comp2)
            prompt_tokens += pt2
            comp_tokens += ct2
            total_ms += ms2
            if sql2 is not None and is_read_only(sql2) and syntax_valid(sql2):
                comp, sql = comp2, sql2

    exec_result = None
    if req.execute and db_path and sql and is_read_only(sql):
        exec_result = execute_sql(db_path, sql, timeout=2.0, row_cap=50)

    return {
        "sql": sql,
        "raw": comp,
        "retried": retried,
        "format_valid": sql is not None,
        "syntax_valid": bool(sql and syntax_valid(sql)),
        "schema_valid": bool(sql and schema_valid(sql, schema_ddl)),
        "read_only": bool(sql and is_read_only(sql)),
        "total_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "execution": exec_result,
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    _load_model()
    if _model is None:
        return {"error": "model not loaded"}
    import torch

    text = _tokenizer.apply_chat_template(req.messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    pt = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        out = _model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=_tokenizer.pad_token_id,
            eos_token_id=_tokenizer.eos_token_id,
        )
    comp = _tokenizer.decode(out[0, pt:], skip_special_tokens=True)
    return {"choices": [{"message": {"role": "assistant", "content": comp}}]}
