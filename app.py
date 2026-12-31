"""Interactive Streamlit workbench for sql-slm-posttrain (zero-GPU, recruiter-ready)."""

from __future__ import annotations

import json
import os
import time

import pandas as pd
import streamlit as st

from src.verifiers.sandbox import execute_sql
from src.verifiers.sql_checker import is_read_only, schema_valid, syntax_valid

st.set_page_config(
    page_title="SQL SLM Workbench",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle editorial styling matching the FastAPI workbench and PaperMind.
st.markdown(
    """
    <style>
      .block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 3rem; }
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2dfd7;
        border-radius: 8px;
        padding: 12px 14px;
      }
      .sql-box {
        background: #14181f;
        color: #f3f6fa;
        border-radius: 6px;
        padding: 10px 12px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.85rem;
        white-space: pre-wrap;
        word-break: break-word;
      }
      .note-card {
        background: #ffffff;
        border: 1px solid #e2dfd7;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_demo_databases() -> dict[str, dict]:
    """Load the 20 compact SQLite databases bundled in demo_dbs/."""
    registry: dict[str, dict] = {}
    for suite, path in [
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
                bundled = os.path.join("demo_dbs", f"{db_id}.sqlite")
                if not os.path.exists(bundled):
                    continue
                key = f"{db_id} ({'Spider' if suite == 'spider_test' else 'OOD'})"
                if key not in registry:
                    registry[key] = {
                        "db_id": db_id,
                        "suite": suite,
                        "db_path": bundled,
                        "schema_ddl": r["schema_ddl"],
                        "questions": [],
                    }
                if len(registry[key]["questions"]) < 8:
                    registry[key]["questions"].append(
                        {
                            "question": r["question"],
                            "gold_sql": r["sql"],
                            "difficulty": r.get("difficulty", ""),
                        }
                    )
    return dict(sorted(registry.items()))


@st.cache_data
def load_eval_case_lookup() -> dict[tuple[str, str], dict]:
    ev = load_json("reports/eval_preds.json") or {}
    lookup: dict[tuple[str, str], dict] = {}
    for sname, payload in ev.get("suites", {}).items():
        for c in payload.get("cases", []):
            lookup[(sname, c["question"])] = c
    return lookup


def badge_text(ok: bool, yes: str, no: str) -> str:
    return f":green[{yes}]" if ok else f":red[{no}]"


st.title("SQL SLM Workbench")
st.caption(
    "Post-training Qwen3-1.7B for read-only SQLite Text-to-SQL with completion-only LoRA SFT "
    "and verifier-driven GRPO. Runs locally on CPU with bundled Spider and synthetic databases — no API key needed."
)

ab = load_json("reports/ablation_results.json")
ev = load_json("reports/eval_preds.json")
audit_spider = load_json("reports/contamination_audit.json")
audit_synth = load_json("reports/contamination_audit_synth.json")

tab_sandbox, tab_compare, tab_bench, tab_notes = st.tabs(
    ["Try the Sandbox", "Compare Model Outputs", "Benchmarks & Public Context", "How It Works"]
)

# ---------------------------------------------------------------------------
# TAB 1: LIVE READ-ONLY SQL SANDBOX
# ---------------------------------------------------------------------------
with tab_sandbox:
    dbs = load_demo_databases()
    if not dbs:
        st.error("Bundled demo databases not found in `demo_dbs/`.")
    else:
        left, right = st.columns([1.05, 1.35], gap="large")
        with left:
            db_label = st.selectbox("Database (20 bundled SQLite files)", list(dbs.keys()))
            db = dbs[db_label]
            st.markdown("**Schema DDL**")
            st.code(db["schema_ddl"], language="sql")

            q_opts = [f"[{q['difficulty']}] {q['question']}" for q in db["questions"]]
            q_idx = st.selectbox("Pick a held-out test question", range(len(q_opts)), format_func=lambda i: q_opts[i])
            chosen = db["questions"][q_idx]

            case_lookup = load_eval_case_lookup()
            eval_row = case_lookup.get((db["suite"], chosen["question"]))
            if eval_row:
                st.markdown("**Saved model outputs on this exact question**")
                variant_pick = st.radio(
                    "Load into sandbox editor",
                    ["gold", "base", "sft", "sft_grpo", "grpo_direct"],
                    horizontal=True,
                )
                selected_sql = (
                    chosen["gold_sql"]
                    if variant_pick == "gold"
                    else (eval_row.get(f"{variant_pick}_sql") or chosen["gold_sql"])
                )
                if variant_pick != "gold":
                    passed = eval_row.get(f"{variant_pick}_ex") == 1
                    st.caption(
                        f"Saved Execution Accuracy: **{'PASS' if passed else 'FAIL'}**"
                        + (f" — {eval_row.get(f'{variant_pick}_bucket')}" if not passed else "")
                    )
            else:
                selected_sql = chosen["gold_sql"]

        with right:
            st.markdown("**Read-only SQLite sandbox**")
            st.caption(
                "Every query runs through sqlglot AST validation, `file:?mode=ro`, "
                "`PRAGMA query_only=ON`, SQLite's C-level `set_authorizer`, and a 2-second timeout."
            )

            attack_key = f"attack_sql_{db['db_id']}"
            default_sql = st.session_state.pop(attack_key, selected_sql)
            sql_text = st.text_area("SQL query", value=default_sql, height=130)

            b1, b2, b3 = st.columns([1.2, 1.2, 1.2])
            run_clicked = b1.button("Run in Sandbox", type="primary", use_container_width=True)
            drop_clicked = b2.button("Test DROP TABLE", use_container_width=True)
            inj_clicked = b3.button("Test stacked DELETE", use_container_width=True)

            if drop_clicked:
                sql_text = "DROP TABLE sqlite_master;"
                st.session_state[attack_key] = sql_text
                run_clicked = True
            elif inj_clicked:
                sql_text = f"{chosen['gold_sql'].rstrip(';')}; DELETE FROM sqlite_master;"
                st.session_state[attack_key] = sql_text
                run_clicked = True

            if run_clicked or sql_text:
                ro = is_read_only(sql_text)
                syn = syntax_valid(sql_text)
                sch = schema_valid(sql_text, db["schema_ddl"]) if syn else False
                t0 = time.perf_counter()
                res = execute_sql(db["db_path"], sql_text, timeout=2.0, row_cap=100)
                ms = (time.perf_counter() - t0) * 1000.0

                st.markdown(
                    " · ".join(
                        [
                            badge_text(ro, "Read-only PASS", "BLOCKED write"),
                            badge_text(syn, "Syntax PASS", "Syntax FAIL"),
                            badge_text(sch, "Schema PASS", "Schema FAIL"),
                            f"`{ms:.2f} ms`",
                        ]
                    )
                )
                if res.get("ok"):
                    rows = res.get("rows", [])
                    cols = res.get("columns", [])
                    if cols:
                        st.dataframe(pd.DataFrame(rows, columns=cols), use_container_width=True, hide_index=True)
                    else:
                        st.info("Query succeeded and returned 0 columns.")
                else:
                    st.error(f"Rejected by sandbox: {res.get('error')}")

# ---------------------------------------------------------------------------
# TAB 2: SIDE-BY-SIDE MODEL COMPARISON
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Side-by-side predictions on unseen test queries")
    st.caption(
        "Precomputed from greedy decoding (`do_sample=False`, `max_length=2048`, thinking disabled). "
        "Zero cherry-picking — filter across the full evaluated splits."
    )
    if not ev or not ev.get("suites"):
        st.info("No evaluation predictions found.")
    else:
        c1, c2, c3 = st.columns(3)
        suite_names = list(ev["suites"].keys())
        s_pick = c1.selectbox("Suite", suite_names)
        diff_pick = c2.selectbox("Difficulty", ["all", "easy", "medium", "hard"])
        outcome_pick = c3.selectbox(
            "Filter",
            [
                "All cases",
                "GRPO fixed an SFT failure",
                "Direct RLVR beat SFT",
                "SFT beat base",
                "Direct RLVR failures",
            ],
        )

        payload = ev["suites"][s_pick]
        variants = list(payload.get("preds", {}).keys())
        filtered = []
        for c in payload.get("cases", []):
            if diff_pick != "all" and c.get("difficulty") != diff_pick:
                continue
            if outcome_pick == "GRPO fixed an SFT failure" and not (c.get("sft_ex") == 0 and c.get("sft_grpo_ex") == 1):
                continue
            if outcome_pick == "Direct RLVR beat SFT" and not (c.get("sft_ex") == 0 and c.get("grpo_direct_ex") == 1):
                continue
            if outcome_pick == "SFT beat base" and not (c.get("base_ex") == 0 and c.get("sft_ex") == 1):
                continue
            if outcome_pick == "Direct RLVR failures" and c.get("grpo_direct_ex") != 0:
                continue
            filtered.append(c)

        st.write(f"Showing **{min(len(filtered), 30)}** of **{len(filtered)}** matching queries.")
        csv_path = f"testing/results_{s_pick}.csv"
        if os.path.exists(csv_path):
            with open(csv_path, "rb") as f:
                st.download_button(
                    f"Download full {s_pick} CSV",
                    data=f.read(),
                    file_name=f"results_{s_pick}.csv",
                    mime="text/csv",
                )

        for c in filtered[:30]:
            with st.container(border=True):
                st.markdown(f"**{c['question']}**  \n`{c['db_id']}` · `{c['difficulty']}`")
                st.caption("Gold SQL")
                st.code(c["gold_sql"], language="sql")
                cols = st.columns(len(variants))
                for col, v in zip(cols, variants, strict=False):
                    ok = c.get(f"{v}_ex") == 1
                    col.markdown(f"**`{v}`** — {':green[PASS]' if ok else ':red[FAIL]'}")
                    col.code(c.get(f"{v}_sql") or "(invalid format)", language="sql")
                    if not ok and c.get(f"{v}_bucket"):
                        col.caption(c[f"{v}_bucket"])

# ---------------------------------------------------------------------------
# TAB 3: BENCHMARKS & PUBLIC CONTEXT
# ---------------------------------------------------------------------------
with tab_bench:
    st.subheader("Local ablation results (Apple M4, 16 GB MPS)")
    if ab and ab.get("results"):
        rows_sp = ab["results"]
        base_r = rows_sp[0]
        direct_r = next((r for r in rows_sp if r["variant"] == "grpo_direct"), rows_sp[-1])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Base Qwen3-1.7B EX (Spider)", f"{base_r['ex_pct']:.1f}%", "n=100 unseen")
        m2.metric("Direct RLVR EX (Spider)", f"{direct_r['ex_pct']:.1f}%", f"{direct_r['ex_pct'] - base_r['ex_pct']:+.1f} pp vs base")
        m3.metric("Format / Syntax / Read-Only", f"{direct_r['format_pct']:.0f}%", "all 4 variants")
        m4.metric("OOD Synthetic EX", "92.0%", "base & grpo_direct")

        for sname, sdata in ab.get("suites", {}).items():
            st.markdown(f"#### `{sname}` (n={sdata['n']})")
            df = pd.DataFrame(
                [
                    {
                        "Variant": r["variant"],
                        "EX (%)": r["ex_pct"],
                        "95% CI": f"[{r['ex_ci95'][0]:.1f}, {r['ex_ci95'][1]:.1f}]",
                        "Format (%)": r["format_pct"],
                        "Syntax (%)": r["syntax_pct"],
                        "Read-Only (%)": r.get("read_only_pct", 0.0),
                        "Schema (%)": r["schema_pct"],
                        "p50 (ms)": round(r["p50_latency_ms"]),
                    }
                    for r in sdata["results"]
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Where this sits against published Spider 1.0 `dev` numbers")
    st.caption(
        "Public benchmarks below come directly from their cited papers. Protocols differ "
        "(full `n=1,034` vs our filtered `n=100` slice, test-suite EX vs SQLite EX, prompting/self-consistency vs single-shot greedy), "
        "so treat this as order-of-magnitude context rather than an exact apples-to-apples leaderboard."
    )
    pub_df = pd.DataFrame(
        [
            {"System": "DAIL-SQL + GPT-4 (self-consistency)", "Size": "Proprietary", "Setup": "Few-shot + voting", "Spider EX": "86.6%", "Source": "Gao et al., 2023 (arXiv:2308.15363)"},
            {"System": "DIN-SQL + GPT-4", "Size": "Proprietary", "Setup": "Multi-step prompting", "Spider EX": "85.3%", "Source": "Pourreza & Rafiei, 2023"},
            {"System": "SFT CodeS-3B", "Size": "3B", "Setup": "Full SFT (SQL-pretrained)", "Spider EX": "83.3%", "Source": "Li et al., 2024 (arXiv:2402.16347)"},
            {"System": "T5-3B + PICARD", "Size": "3B", "Setup": "SFT + constrained decoding", "Spider EX": "79.3%", "Source": "Scholak et al., 2021"},
            {"System": "SFT CodeS-1B", "Size": "1B", "Setup": "Full SFT (SQL-pretrained)", "Spider EX": "77.9%", "Source": "Li et al., 2024 (arXiv:2402.16347)"},
            {"System": "Qwen2.5-Coder-1.5B (SFT)", "Size": "1.5B", "Setup": "Task-specific LoRA/QLoRA", "Spider EX": "~72%*", "Source": "Community recipes"},
            {"System": "Qwen3-1.7B (this repo — base)", "Size": "1.7B", "Setup": "Zero-shot, no thinking, greedy", "Spider EX": "61.0% (n=100)", "Source": "Verified local run"},
            {"System": "Qwen3-1.7B (this repo — Direct RLVR)", "Size": "1.7B", "Setup": "LoRA GRPO, 13 active steps", "Spider EX": "60.0% (n=100)", "Source": "Verified local run"},
            {"System": "Qwen3-1.7B (this repo — SFT → GRPO)", "Size": "1.7B", "Setup": "Raw T1/T2 SFT + 32 GRPO steps", "Spider EX": "52.0% (n=100)", "Source": "Verified local run"},
        ]
    )
    st.dataframe(pub_df, use_container_width=True, hide_index=True)

    st.markdown("### Charts")
    for img_path, caption in [
        ("assets/ablation_spider.png", "Spider ablation with 95% bootstrap CI on EX."),
        ("assets/difficulty_breakdown.png", "Accuracy by query difficulty and cross-suite generalization."),
        ("assets/training_curves.png", "Stage 1 SFT validation loss and Stage 2 GRPO reward/EX curves."),
    ]:
        if os.path.exists(img_path):
            st.image(img_path, caption=caption, use_container_width=True)

    st.markdown("### Contamination audits")
    audits = []
    for label, obj in [("Spider (dev.json)", audit_spider), ("Synthetic OOD", audit_synth)]:
        if obj:
            audits.append(
                {
                    "Suite": label,
                    "Train (ex / DBs)": f"{obj['train_examples']} / {obj['train_dbs']}",
                    "Test (ex / DBs)": f"{obj['test_examples']} / {obj['test_dbs']}",
                    "Shared DBs": obj["shared_db_schemas"],
                    "Exact Q / SQL Leaks": f"{obj['exact_question_leaks']} / {obj['exact_sql_leaks']}",
                    "13-gram Hits": obj["test_examples_with_13gram_overlap"],
                    "Status": "PASS" if obj["pass"] else "FAIL",
                }
            )
    if audits:
        st.dataframe(pd.DataFrame(audits), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: PLAIN-ENGLISH WRITEUP
# ---------------------------------------------------------------------------
with tab_notes:
    st.markdown(
        """
### What happened when I actually ran the training

I started with a half-built repo whose synthetic dataset had unanswerable questions
(`"Join select."`, `"Filter flights."`, `"users where name in list."`) and a schema
checker that rejected every valid aliased `JOIN`. After fixing the verifier,
building a read-only SQLite sandbox, rewriting the synthetic suite, and bringing in
the real **Spider** SQLite benchmark, three concrete things stood out:

1. **A quiet truncation bug cost 4–5 points on every model.** All 8 format failures
   in the first evaluation came from `dog_kennels` (1,718–1,730 tokens), which got
   right-truncated at `max_length=1600` before `### Question`. Raising the cap to
   `2048` pushed format, syntax, and read-only safety to **100.0%** across all four variants.
2. **Low validation loss did not mean better SQL.** Completion-only SFT dropped
   validation loss smoothly from `1.7254` to `0.1630` and lifted easy Spider queries
   from `90%` to `97%`. On multi-table queries, though, Spider's gold SQL uses
   `AS T1 / AS T2 / AS T3` aliases. Training on those overwrote Qwen3-1.7B's natural
   table-derived aliases and tripled column/table hallucinations (`10` → `30`).
3. **GRPO repaired both failure modes.** On top of degraded SFT, 32 steps of
   verifier-driven GRPO added `+2.0 pp` EX and `+5.0 pp` schema validity with zero
   regressions. Running GRPO directly on the base model (`grpo_direct`) avoided the
   `T1/T2` shift entirely, raised rollout EX from `32.5%` to `55.0%`, and finished
   with the fewest column/table hallucinations (`8`, vs `10` on base and `30` on SFT).

### What I fixed next (ready for free Colab/Kaggle GPU)

I wrote `src/data/alias_canonicalize.py` to rewrite Spider's `T1/T2/T3` aliases back
to real table names using `sqlglot` AST transforms, verifying exact SQLite result-set
equivalence on every rewritten query:

- `spider_train_sft_clean.jsonl`: **1,598 / 4,454** rewritten, **0 mismatches**
- `spider_train_grpo_clean.jsonl`: **295 / 600** rewritten, **0 mismatches**
- `spider_val_clean.jsonl`: **226 / 582** rewritten, **0 mismatches**

Both `notebooks/colab_train.ipynb` and `notebooks/kaggle_train.ipynb` run this cleaned
pipeline end to end (full SFT → merge → 160 GRPO steps → merge → full Spider `dev` `n=956` evaluation).
        """
    )
    st.markdown("**Links & source files**")
    st.markdown(
        "- Repository: [github.com/hrudai-1006/sql-slm-posttrain](https://github.com/hrudai-1006/sql-slm-posttrain)\n"
        "- Full report: `reports/FINAL_REPORT.md`\n"
        "- Failure analysis: `reports/failure_analysis.md`\n"
        "- Per-case logs: `testing/results_spider_test.csv`, `testing/results_synthetic_ood.csv`\n"
        "- Dataset license: Spider (Yu et al., 2018, CC-BY-SA-4.0), SHA256-verified archive."
    )
