const state = {
  databases: [],
  activeDb: null,
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function badge(label, cls = "") {
  return `<span class="badge ${cls}">${esc(label)}</span>`;
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === name);
  });
  document.querySelectorAll(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${name}`);
  });
  if (name === "compare") loadCompare();
  if (name === "benchmarks") loadBenchmarks();
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const d = await res.json();
    const pill = $("health-pill");
    if (d.model_loaded) {
      pill.textContent = `model ready (${d.databases} DBs)`;
      pill.classList.add("ready");
    } else if (d.model_path) {
      pill.textContent = `lazy-load: ${d.model_path.split("/").pop()}`;
    } else {
      pill.textContent = `sandbox mode (${d.databases} DBs)`;
    }
  } catch {
    $("health-pill").textContent = "offline";
  }
}

async function loadDatabases() {
  const res = await fetch("/api/databases");
  const data = await res.json();
  state.databases = data.databases || [];
  const sel = $("db-select");
  sel.innerHTML = "";
  state.databases.forEach((db) => {
    const opt = document.createElement("option");
    opt.value = db.id;
    const tag = db.suite === "spider_test" ? "Spider" : "OOD";
    opt.textContent = `[${tag}] ${db.db_id}`;
    sel.appendChild(opt);
  });
  if (state.databases.length) {
    selectDb(state.databases[0].id);
  }
}

function selectDb(id) {
  const db = state.databases.find((x) => x.id === id);
  if (!db) return;
  state.activeDb = db;
  $("schema-preview").textContent = db.schema_ddl;
  const exWrap = $("example-list");
  exWrap.innerHTML = "";
  (db.examples || []).forEach((ex) => {
    const btn = document.createElement("button");
    btn.className = "chip";
    btn.textContent = `[${ex.difficulty || "sql"}] ${ex.question}`;
    btn.onclick = () => {
      $("question-input").value = ex.question;
      $("sandbox-sql").value = ex.gold_sql;
    };
    exWrap.appendChild(btn);
  });
  if (db.examples && db.examples.length) {
    $("question-input").value = db.examples[0].question;
    $("sandbox-sql").value = db.examples[0].gold_sql;
  }
}

function renderTable(wrapId, columns, rows, truncated) {
  const wrap = $(wrapId);
  if (!columns || !columns.length) {
    wrap.style.display = "none";
    return;
  }
  const head = `<tr>${columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>`;
  const body = (rows || [])
    .slice(0, 50)
    .map((r) => `<tr>${r.map((v) => `<td>${esc(v === null ? "NULL" : v)}</td>`).join("")}</tr>`)
    .join("");
  const note = truncated ? `<div class="muted" style="padding:6px 10px;">Showing first 50 rows (truncated).</div>` : "";
  wrap.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>${note}`;
  wrap.style.display = "block";
}

async function runSandbox(sqlOverride = null) {
  if (!state.activeDb) return;
  const sql = sqlOverride !== null ? sqlOverride : $("sandbox-sql").value;
  if (sqlOverride !== null) $("sandbox-sql").value = sql;
  const res = await fetch("/api/execute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ db_id: state.activeDb.id, sql }),
  });
  const d = await res.json();
  $("exec-meta").textContent = `${d.latency_ms} ms · ${d.rows ? d.rows.length : 0} row(s)`;
  $("exec-badges").innerHTML = [
    badge(d.read_only ? "read-only ✓" : "BLOCKED write ✗", d.read_only ? "good" : "bad"),
    badge(d.syntax_valid ? "syntax ✓" : "syntax ✗", d.syntax_valid ? "good" : "bad"),
    badge(d.schema_valid ? "schema ✓" : "schema ✗", d.schema_valid ? "good" : "warn"),
  ].join("");
  if (d.ok) {
    $("exec-error").style.display = "none";
    renderTable("exec-table-wrap", d.columns, d.rows, d.truncated);
  } else {
    $("exec-table-wrap").style.display = "none";
    $("exec-error").textContent = `Sandbox error: ${d.error}`;
    $("exec-error").style.display = "block";
  }
}

async function generateSql() {
  if (!state.activeDb) return;
  const q = $("question-input").value.trim();
  if (!q) return;
  const btn = $("btn-generate");
  btn.disabled = true;
  btn.textContent = "Generating...";
  $("gen-output").style.display = "block";
  $("gen-error").style.display = "none";
  try {
    const res = await fetch("/v1/sql/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        db_id: state.activeDb.id,
        question: q,
        execute: true,
        production_guard: $("chk-guard").checked,
      }),
    });
    const d = await res.json();
    if (d.error) {
      $("gen-sql").textContent = "(no model loaded)";
      $("gen-meta").textContent = "";
      $("gen-badges").innerHTML = badge("sandbox-only mode", "warn");
      $("gen-error").textContent = d.error;
      $("gen-error").style.display = "block";
      return;
    }
    $("gen-sql").textContent = d.sql || d.raw || "(empty)";
    $("gen-meta").textContent = `${d.total_ms} ms · ${d.prompt_tokens} in / ${d.completion_tokens} out tok`;
    $("gen-badges").innerHTML = [
      badge(d.format_valid ? "<sql> ✓" : "<sql> ✗", d.format_valid ? "good" : "bad"),
      badge(d.read_only ? "read-only ✓" : "unsafe ✗", d.read_only ? "good" : "bad"),
      badge(d.syntax_valid ? "syntax ✓" : "syntax ✗", d.syntax_valid ? "good" : "bad"),
      badge(d.schema_valid ? "schema ✓" : "schema ✗", d.schema_valid ? "good" : "warn"),
      d.retried ? badge("guard retried", "info") : "",
    ].join("");
    if (d.sql) {
      $("sandbox-sql").value = d.sql;
    }
    if (d.execution) {
      if (d.execution.ok) {
        $("exec-error").style.display = "none";
        renderTable("exec-table-wrap", d.execution.columns, d.execution.rows, d.execution.truncated);
      } else {
        $("exec-table-wrap").style.display = "none";
        $("exec-error").textContent = `Execution error: ${d.execution.error}`;
        $("exec-error").style.display = "block";
      }
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate & Execute SQL";
  }
}

async function loadCompare() {
  const suite = $("cmp-suite").value || "spider_test";
  const diff = $("cmp-diff").value;
  const outcome = $("cmp-outcome").value;
  const res = await fetch(`/api/compare?suite=${encodeURIComponent(suite)}&difficulty=${diff}&outcome=${outcome}&limit=40`);
  const d = await res.json();
  const sel = $("cmp-suite");
  if (sel.options.length === 0 && d.suites.length) {
    d.suites.forEach((s) => {
      const o = document.createElement("option");
      o.value = s;
      o.textContent = s;
      sel.appendChild(o);
    });
    sel.value = d.active_suite;
  }
  $("cmp-count").textContent = d.total ? `Showing ${d.cases.length} of ${d.total} matching cases (${d.active_suite}).` : "No evaluation predictions found yet. Run make eval first.";
  const list = $("cmp-list");
  list.innerHTML = (d.cases || [])
    .map((c) => {
      const cols = [`<div class="case-col"><div class="row-between"><strong>Gold</strong>${badge(c.difficulty || "sql", "info")}</div><code>${esc(c.gold_sql)}</code></div>`];
      (d.variants || []).forEach((v) => {
        const ok = c[`${v}_ex`] === 1;
        const sql = c[`${v}_sql`] || "(invalid format)";
        const bucket = !ok && c[`${v}_bucket`] ? `<div class="muted" style="font-size:11px;margin-top:4px;">${esc(c[`${v}_bucket`])}</div>` : "";
        cols.push(`<div class="case-col"><div class="row-between"><strong>${esc(v)}</strong>${badge(ok ? "EX PASS" : "EX FAIL", ok ? "good" : "bad")}</div><code>${esc(sql)}</code>${bucket}</div>`);
      });
      return `<div class="case-card"><div class="row-between"><strong>${esc(c.question)}</strong><span class="muted" style="font-family:var(--mono);font-size:11.5px;">${esc(c.db_id)}</span></div><div class="case-cols">${cols.join("")}</div></div>`;
    })
    .join("");
}

async function loadBenchmarks() {
  const res = await fetch("/api/benchmarks");
  const d = await res.json();
  const ab = d.ablation;
  const kpi = $("kpi-row");
  if (ab && ab.results && ab.results.length) {
    const baseR = ab.results[0];
    const finalR = ab.results[ab.results.length - 1];
    const delta = (finalR.ex_pct - baseR.ex_pct).toFixed(2);
    kpi.innerHTML = `
      <div class="kpi"><div class="kpi-label">Final EX (${esc(ab.primary_suite)})</div><div class="kpi-value">${finalR.ex_pct.toFixed(1)}%</div><div class="kpi-sub">${delta >= 0 ? "+" : ""}${delta} pp vs base</div></div>
      <div class="kpi"><div class="kpi-label">Format Compliance</div><div class="kpi-value">${finalR.format_pct.toFixed(1)}%</div><div class="kpi-sub">Base: ${baseR.format_pct.toFixed(1)}%</div></div>
      <div class="kpi"><div class="kpi-label">Read-Only Safe</div><div class="kpi-value">${(finalR.read_only_pct ?? 0).toFixed(1)}%</div><div class="kpi-sub">AST + SQLite authorizer</div></div>
      <div class="kpi"><div class="kpi-label">Schema Valid</div><div class="kpi-value">${finalR.schema_pct.toFixed(1)}%</div><div class="kpi-sub">Base: ${baseR.schema_pct.toFixed(1)}%</div></div>
    `;
  } else {
    kpi.innerHTML = `<div class="kpi"><div class="kpi-label">Status</div><div class="kpi-value">Pending</div><div class="kpi-sub">Run make eval to populate</div></div>`;
  }

  const abWrap = $("ablation-tables");
  if (ab && ab.suites) {
    abWrap.innerHTML = Object.entries(ab.suites)
      .map(([sn, sd]) => {
        const rows = (sd.results || [])
          .map(
            (r) => `<tr>
              <td><code>${esc(r.variant)}</code></td>
              <td class="num"><strong>${r.ex_pct.toFixed(2)}%</strong></td>
              <td class="num">[${r.ex_ci95[0].toFixed(1)}, ${r.ex_ci95[1].toFixed(1)}]</td>
              <td class="num">${r.format_pct.toFixed(1)}%</td>
              <td class="num">${r.syntax_pct.toFixed(1)}%</td>
              <td class="num">${(r.read_only_pct ?? 0).toFixed(1)}%</td>
              <td class="num">${r.schema_pct.toFixed(1)}%</td>
              <td class="num">${r.p50_latency_ms.toFixed(0)}</td>
              <td class="num">${r.p95_latency_ms.toFixed(0)}</td>
            </tr>`
          )
          .join("");
        return `<h3>${esc(sn)} (n=${sd.n})</h3><div class="table-wrap"><table><thead><tr><th>Variant</th><th class="num">EX</th><th class="num">95% CI</th><th class="num">Format</th><th class="num">Syntax</th><th class="num">Read-Only</th><th class="num">Schema</th><th class="num">p50 ms</th><th class="num">p95 ms</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      })
      .join("");
  } else {
    abWrap.innerHTML = `<p class="muted">No ablation results yet.</p>`;
  }

  const gallery = $("chart-gallery");
  const imgs = [];
  if (d.charts?.ablation) imgs.push(`<img class="chart-img" src="/assets/ablation_spider.png" alt="Ablation chart" />`);
  if (d.charts?.difficulty) imgs.push(`<img class="chart-img" src="/assets/difficulty_breakdown.png" alt="Difficulty breakdown chart" />`);
  if (d.charts?.curves) imgs.push(`<img class="chart-img" src="/assets/training_curves.png" alt="Training curves" />`);
  gallery.innerHTML = imgs.length ? imgs.join("") : `<p class="muted">Charts will appear after make charts.</p>`;

  const auditRows = [];
  if (d.contamination_spider) {
    const a = d.contamination_spider;
    auditRows.push(`<tr><td>Spider (<code>dev.json</code>)</td><td class="num">${a.train_examples} / ${a.train_dbs}</td><td class="num">${a.test_examples} / ${a.test_dbs}</td><td class="num">${a.shared_db_schemas}</td><td class="num">${a.exact_question_leaks} / ${a.exact_sql_leaks}</td><td class="num">${a.test_examples_with_13gram_overlap}</td><td>${badge(a.pass ? "PASS" : "FAIL", a.pass ? "good" : "bad")}</td></tr>`);
  }
  if (d.contamination_synth) {
    const a = d.contamination_synth;
    auditRows.push(`<tr><td>Synthetic (OOD)</td><td class="num">${a.train_examples} / ${a.train_dbs}</td><td class="num">${a.test_examples} / ${a.test_dbs}</td><td class="num">${a.shared_db_schemas}</td><td class="num">${a.exact_question_leaks} / ${a.exact_sql_leaks}</td><td class="num">${a.test_examples_with_13gram_overlap}</td><td>${badge(a.pass ? "PASS" : "FAIL", a.pass ? "good" : "bad")}</td></tr>`);
  }
  $("audit-table").innerHTML = auditRows.length
    ? `<div class="table-wrap"><table><thead><tr><th>Suite</th><th class="num">Train (ex/DB)</th><th class="num">Test (ex/DB)</th><th class="num">Shared DBs</th><th class="num">Exact Q/SQL</th><th class="num">13-gram</th><th>Status</th></tr></thead><tbody>${auditRows.join("")}</tbody></table></div>`
    : `<p class="muted">No contamination audits found.</p>`;
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab").forEach((b) => {
    b.addEventListener("click", () => switchTab(b.dataset.tab));
  });
  $("db-select").addEventListener("change", (e) => selectDb(e.target.value));
  $("btn-generate").addEventListener("click", generateSql);
  $("btn-run-sql").addEventListener("click", () => runSandbox());
  $("btn-probe-attack").addEventListener("click", () => runSandbox("DROP TABLE sqlite_master;"));
  $("cmp-suite").addEventListener("change", loadCompare);
  $("cmp-diff").addEventListener("change", loadCompare);
  $("cmp-outcome").addEventListener("change", loadCompare);
  checkHealth();
  loadDatabases();
});
