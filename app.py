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
        ("spider_test", "data/spider_test.jsonl"),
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
                if len(registry[key]["questions"]) < 10:
                    registry[key]["questions"].append(
                        {
                            "question": r["question"],
                            "gold_sql": r["sql"],
                            "difficulty": r.get("difficulty", ""),
                        }
                    )
    return dict(sorted(registry.items()))


@st.cache_data
def load_eval_case_lookup() -> tuple[list[str], dict[tuple[str, str], dict]]:
    ev = load_json("reports/eval_preds.json") or {}
    variants: list[str] = []
    lookup: dict[tuple[str, str], dict] = {}
    for sname, payload in ev.get("suites", {}).items():
        if not variants:
            variants = list(payload.get("preds", {}).keys())
        for c in payload.get("cases", []):
            lookup[(sname, c["question"])] = c
    return variants, lookup


def badge_text(ok: bool, yes: str, no: str) -> str:
    return f":green[{yes}]" if ok else f":red[{no}]"


st.title("SQL SLM Workbench")
st.caption(
    "Post-training Qwen3-1.7B for read-only SQLite Text-to-SQL with alias-clean LoRA SFT "
    "and verifier-driven GRPO. Runs on CPU with 20 bundled Spider and OOD SQLite databases — no API key needed."
)

ab = load_json("reports/ablation_results.json")
ev = load_json("reports/eval_preds.json")
audit_spider = load_json("reports/contamination_audit.json")
audit_synth = load_json("reports/contamination_audit_synth.json")
available_variants, case_lookup = load_eval_case_lookup()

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

            eval_row = case_lookup.get((db["suite"], chosen["question"]))
            if eval_row and available_variants:
                st.markdown("**Saved model outputs on this exact question**")
                radio_opts = ["gold"] + available_variants
                variant_pick = st.radio("Load into sandbox editor", radio_opts, horizontal=True)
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
        "Precomputed from greedy decoding (`do_sample=False`, `max_length=2048`, thinking disabled) "
        "on all 956 Spider dev queries and 275 OOD synthetic queries."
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
                "SFT + GRPO beat base",
                "GRPO fixed an SFT failure",
                "SFT + GRPO failures",
            ],
        )

        payload = ev["suites"][s_pick]
        variants = list(payload.get("preds", {}).keys())
        base_v = variants[0] if variants else "base"
        final_v = variants[-1] if variants else "sft_clean_grpo"
        mid_v = variants[1] if len(variants) >= 3 else base_v

        filtered = []
        for c in payload.get("cases", []):
            if diff_pick != "all" and c.get("difficulty") != diff_pick:
                continue
            if outcome_pick == "SFT + GRPO beat base" and not (c.get(f"{base_v}_ex") == 0 and c.get(f"{final_v}_ex") == 1):
                continue
            if outcome_pick == "GRPO fixed an SFT failure" and not (c.get(f"{mid_v}_ex") == 0 and c.get(f"{final_v}_ex") == 1):
                continue
            if outcome_pick == "SFT + GRPO failures" and c.get(f"{final_v}_ex") != 0:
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
    st.subheader("Full benchmark results (Colab Tesla T4, native fp16)")
    if ab and ab.get("results"):
        rows_sp = ab["results"]
        base_r = rows_sp[0]
        final_r = rows_sp[-1]
        hard_b = base_r.get("by_difficulty", {}).get("hard", {}).get("ex_pct", 0.0)
        hard_f = final_r.get("by_difficulty", {}).get("hard", {}).get("ex_pct", 0.0)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Spider dev EX (n=956)", f"{final_r['ex_pct']:.2f}%", f"{final_r['ex_pct'] - base_r['ex_pct']:+.2f} pp vs base")
        m2.metric("Hard Spider EX (n=258)", f"{hard_f:.2f}%", f"{hard_f - hard_b:+.2f} pp vs base")
        m3.metric("Format / Syntax / Read-Only", f"{final_r['format_pct']:.1f}%", f"base: {base_r['format_pct']:.1f}%")
        ood_final = ab.get("suites", {}).get("synthetic_ood", {}).get("results", [{}])[-1]
        m4.metric("OOD Synthetic EX (n=275)", f"{ood_final.get('ex_pct', 0):.2f}%", f"p50: {final_r['p50_latency_ms']:.0f} ms Spider")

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
                        "p95 (ms)": round(r["p95_latency_ms"]),
                    }
                    for r in sdata["results"]
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Where this sits against published Spider 1.0 `dev` numbers")
    st.caption(
        "Published benchmarks below come from their cited papers. Protocols differ "
        "(full n=1,034 vs our n=956 filtered slice, self-consistency / constrained decoding vs single-shot greedy with thinking off), "
        "so treat this as order-of-magnitude context rather than an exact leaderboard tie."
    )
    pub_df = pd.DataFrame(
        [
            {"System": "DAIL-SQL + GPT-4 (self-consistency)", "Size": "Proprietary", "Setup": "Few-shot + voting", "Spider EX": "86.6%", "Source": "Gao et al., 2023 (arXiv:2308.15363)"},
            {"System": "DIN-SQL + GPT-4", "Size": "Proprietary", "Setup": "Multi-step prompting", "Spider EX": "85.3%", "Source": "Pourreza & Rafiei, 2023"},
            {"System": "SFT CodeS-3B", "Size": "3B", "Setup": "Full SFT (SQL-pretrained)", "Spider EX": "83.3%", "Source": "Li et al., 2024 (arXiv:2402.16347)"},
            {"System": "T5-3B + PICARD", "Size": "3B", "Setup": "SFT + constrained decoding", "Spider EX": "79.3%", "Source": "Scholak et al., 2021"},
            {"System": "SFT CodeS-1B", "Size": "1B", "Setup": "Full SFT (SQL-pretrained)", "Spider EX": "77.9%", "Source": "Li et al., 2024 (arXiv:2402.16347)"},
            {"System": "Qwen2.5-Coder-1.5B (SFT)", "Size": "1.5B", "Setup": "LoRA / QLoRA recipes", "Spider EX": "~72%", "Source": "Community HF recipes"},
            {"System": "Qwen3-1.7B (this repo — SFT + GRPO)", "Size": "1.7B", "Setup": "Alias-clean LoRA + GRPO, greedy", "Spider EX": "62.13% (n=956)", "Source": "Verified Colab T4 run"},
            {"System": "Qwen3-1.7B (this repo — SFT clean)", "Size": "1.7B", "Setup": "Alias-clean LoRA SFT, greedy", "Spider EX": "61.61% (n=956)", "Source": "Verified Colab T4 run"},
            {"System": "Qwen3-1.7B (this repo — base)", "Size": "1.7B", "Setup": "Zero-shot, no thinking, greedy", "Spider EX": "56.49% (n=956)", "Source": "Verified Colab T4 run"},
        ]
    )
    st.dataframe(pub_df, use_container_width=True, hide_index=True)

    st.markdown("### Charts")
    for img_path, caption in [
        ("assets/ablation_spider.png", "Full Spider dev ablation (n=956) with 95% bootstrap CI on EX."),
        ("assets/difficulty_breakdown.png", "Accuracy by query difficulty and cross-suite generalization (Spider n=956 vs OOD n=275)."),
        ("assets/training_curves.png", "Stage 1 alias-clean SFT loss curve and Stage 2 GRPO reward/EX curves."),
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
### From a broken starter run to a real +5.64 pp win

1. **The first local SFT run regressed (61.0% → 50.0% on n=100).** Even though
   validation loss dropped smoothly, Spider's gold queries use `AS T1 / AS T2 / AS T3`
   aliases. Training on those overwrote Qwen3-1.7B's natural table-derived aliases
   and tripled column/table hallucinations (`10` → `30`).
2. **Rewriting aliases fixed the root cause.** `src/data/alias_canonicalize.py` uses
   `sqlglot` AST transforms to map `T1/T2/T3` back to real table names and checks
   exact SQLite result equivalence on every row — **2,119 rewritten, 0 mismatches**.
3. **Caught a 5.2× T4 slowdown before finishing.** PyTorch reported `bf16: True` on
   Tesla T4 via software emulation (`462 min` ETA). Switching to native `float16`
   Tensor Cores (`sm_80+` check) cut training to `23 min` for 2,000 examples.
4. **Final full Spider dev result (`n=956`, 19 unseen real DBs, McNemar `p = 0.000311`):**
   - `base`: **56.49%** EX (`32.56%` hard, `98.2%` format/syntax/read-only, `353 ms` p50)
   - `sft_clean`: **61.61%** EX (`43.02%` hard, `99.9%` format/syntax/read-only, `305 ms` p50)
   - `sft_clean_grpo`: **62.13%** EX (`43.80%` hard, **100.0%** format/syntax/read-only, `297 ms` p50)
   - Synthetic OOD (`n=275`): **93.09% → 93.45% → 93.82%** (hard `85.48% → 87.90%`).
5. **Fixed a SQLite quoting quirk in the schema checker.** After scoring, 155 of the
   `schema=0` flags on `sft_clean_grpo` were actually passing queries using SQLite
   double-quoted string literals (e.g., `WHERE country = "France"`), which `sqlglot`
   parses as quoted identifiers. Updating `sql_checker.schema_valid()` and re-scoring
   all three variants identically brought true schema validity to **94.25% / 94.56% / 94.46%**.
        """
    )
    st.markdown("**Links & source files**")
    st.markdown(
        "- Repository: [github.com/hrudai-1006/sql-slm-posttrain](https://github.com/hrudai-1006/sql-slm-posttrain)\n"
        "- Colab GPU notebook: [Open in Colab](https://colab.research.google.com/github/hrudai-1006/sql-slm-posttrain/blob/main/notebooks/colab_train.ipynb)\n"
        "- Full report: `reports/FINAL_REPORT.md`\n"
        "- Failure analysis: `reports/failure_analysis.md`\n"
        "- Per-case CSV logs: `testing/results_spider_test.csv`, `testing/results_synthetic_ood.csv`\n"
        "- Dataset license: Spider 1.0 (Yu et al., 2018, CC-BY-SA-4.0), SHA256-verified archive."
    )
