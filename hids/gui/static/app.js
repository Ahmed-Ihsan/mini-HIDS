"use strict";
// miniHids results dashboard. Read-only: every number comes from /api/state.

// theme first, before the page paints (CSP forbids an inline script)
(function () {
  try {
    const t = localStorage.getItem("hids-theme");
    if (t) document.documentElement.dataset.theme = t;
  } catch (e) { /* storage blocked: follow the system theme */ }
})();

const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* ignore */ } },
};

let S = null;               // the /api/state snapshot
const ui = {
  tab: "leaderboard",
  selected: null,           // run_id shown in the detail panel
  threshold: store.get("hids-threshold", "fpr"),
  filters: store.get("hids-filters", {}),
};

// ---------- helpers ----------
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.style.cssText = v;  // CSSOM: allowed under the CSP
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const $ = (id) => document.getElementById(id);
// replaceChildren with the same nesting and null-skipping rules as h()
const fill = (el, ...kids) => el.replaceChildren(...kids.flat(2).filter((k) => k !== null && k !== undefined && k !== false && k !== ""));
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 3) => (isNum(v) ? v.toFixed(d) : "–");
const pct = (v, d = 1) => (isNum(v) ? `${(v * 100).toFixed(d)}%` : "–");
const int = (v) => (isNum(v) ? Math.round(v).toLocaleString("en") : "–");
const num = (text, cls = "") => h("span", { class: `num ${cls}`.trim(), text });

const DATASET_NAMES = { adfa: "ADFA-LD", lidds: "LID-DS 2021", local: "local sessions" };
function dsName(d) {
  const [base, ...rest] = String(d).split("/");
  const name = DATASET_NAMES[base];
  if (!name) return String(d);
  return rest.length ? `${name} ${rest.join("/")}` : name;
}

function when(iso) {
  if (!iso) return "unknown time";
  const d = new Date(iso);
  return d.toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

// best run: higher PR-AUC, then smaller window, then feature-set name (ranks.best_run)
function better(a, b) {
  if (a.pr_auc !== b.pr_auc) return b.pr_auc - a.pr_auc;
  if (a.window_size !== b.window_size) return a.window_size - b.window_size;
  return a.feature_set < b.feature_set ? -1 : a.feature_set > b.feature_set ? 1 : 0;
}

// ---------- tabs ----------
const TABS = ["leaderboard", "health", "leakage", "data"];
function showTab(tab, focus = false) {
  if (!TABS.includes(tab)) tab = "leaderboard";
  ui.tab = tab;
  for (const t of TABS) {
    const btn = $(`tab-${t}`), panel = $(`panel-${t}`);
    const on = t === tab;
    btn.setAttribute("aria-selected", on ? "true" : "false");
    btn.tabIndex = on ? 0 : -1;
    panel.hidden = !on;
    if (on && focus) btn.focus();
  }
  if (location.hash !== `#${tab}`) history.replaceState(null, "", `#${tab}`);
}
function wireTabs() {
  document.querySelectorAll('[role="tab"]').forEach((btn) => {
    btn.addEventListener("click", () => showTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      const i = TABS.indexOf(btn.dataset.tab);
      if (e.key === "ArrowRight") showTab(TABS[(i + 1) % TABS.length], true);
      else if (e.key === "ArrowLeft") showTab(TABS[(i + TABS.length - 1) % TABS.length], true);
      else if (e.key === "Home") showTab(TABS[0], true);
      else if (e.key === "End") showTab(TABS[TABS.length - 1], true);
      else return;
      e.preventDefault();
    });
  });
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
}

// ---------- loading ----------
async function load() {
  $("freshness").textContent = "Loading results…";
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    const body = await r.json();
    if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
    S = body;
  } catch (e) {
    $("freshness").textContent = "Results could not be loaded.";
    banner(`The dashboard could not read the results: ${e.message}. Check that \`hids gui\` is still running, then reload.`, true);
    return;
  }
  renderAll();
}

function banner(text, isError = false) {
  const b = $("banner");
  if (!text) { b.hidden = true; return; }
  b.hidden = false;
  b.className = isError ? "banner is-error" : "banner";
  b.textContent = text;
}

function renderAll() {
  const n = S.runs.length;
  $("freshness").textContent = n
    ? `${int(n)} runs, results table updated ${when(S.runs_meta.updated_at)}`
    : "No benchmark results yet";
  banner(S.runs_meta.stale
    ? "Some runs finished after the results table was last compacted, so they are not shown yet. Run `hids report` (or `hids bench status`) to include them, then reload."
    : "");
  renderControls();
  renderBoard();
  renderHealth();
  renderLeakage();
  renderData();
}

// ---------- leaderboard ----------
function detectionRuns() {
  return S.runs.filter((r) => !S.control_experiments.includes(r.experiment));
}

function setOptions(select, options, value) {
  select.replaceChildren(...options.map(([v, label]) => h("option", { value: v, text: label })));
  const vals = options.map(([v]) => v);
  select.value = vals.includes(value) ? value : vals[0] ?? "";
  return select.value;
}

function renderControls() {
  const f = ui.filters;
  const runs = detectionRuns();
  const exps = [...new Set(runs.map((r) => r.experiment))].sort();
  f.experiment = setOptions($("f-experiment"), exps.map((e) => [e, e]), f.experiment);
  const inExp = runs.filter((r) => r.experiment === f.experiment);
  const dss = [...new Set(inExp.map((r) => r.dataset))].sort();
  f.dataset = setOptions($("f-dataset"), dss.map((d) => [d, dsName(d)]), f.dataset);
  const inDs = inExp.filter((r) => r.dataset === f.dataset);
  const mods = new Set(inDs.map((r) => r.modality));
  document.querySelectorAll('#f-modality input').forEach((inp) => {
    inp.disabled = mods.size > 0 && !mods.has(inp.value);
  });
  if (!mods.has(f.modality)) f.modality = mods.has("tabular") ? "tabular" : [...mods][0] || "tabular";
  document.querySelectorAll('#f-modality input').forEach((inp) => { inp.checked = inp.value === f.modality; });
  const inMod = inDs.filter((r) => r.modality === f.modality);
  const ws = [...new Set(inMod.map((r) => r.window_size))].sort((a, b) => a - b);
  f.window = setOptions($("f-window"), [["", "Best per model"], ...ws.map((w) => [String(w), `${w} calls`])], f.window ?? "");
  const fss = [...new Set(inMod.map((r) => r.feature_set))].sort();
  f.feature = setOptions($("f-feature"), [["", "Best per model"], ...fss.map((x) => [x, x])], f.feature ?? "");
  $("f-paradigm").value = f.paradigm || "";
  $("f-search").value = f.search || "";
  $("f-hide-leaks").checked = !!f.hideLeaks;
  store.set("hids-filters", f);
}

function wireControls() {
  const f = ui.filters;
  const on = (id, ev, fn) => $(id).addEventListener(ev, () => { fn(); ui.selected = null; renderControls(); renderBoard(); });
  on("f-experiment", "change", () => { f.experiment = $("f-experiment").value; });
  on("f-dataset", "change", () => { f.dataset = $("f-dataset").value; });
  on("f-paradigm", "change", () => { f.paradigm = $("f-paradigm").value; });
  on("f-window", "change", () => { f.window = $("f-window").value; });
  on("f-feature", "change", () => { f.feature = $("f-feature").value; });
  on("f-hide-leaks", "change", () => { f.hideLeaks = $("f-hide-leaks").checked; });
  $("f-search").addEventListener("input", () => { f.search = $("f-search").value; store.set("hids-filters", f); renderBoard(); });
  document.querySelectorAll('#f-modality input').forEach((inp) =>
    inp.addEventListener("change", () => { f.modality = inp.value; ui.selected = null; renderControls(); renderBoard(); }));
  $("controls").addEventListener("submit", (e) => e.preventDefault());
}

// rows for the ladder: one exact leaderboard group, or the best config per model
function boardRows() {
  const f = ui.filters;
  let rows = detectionRuns().filter((r) =>
    r.experiment === f.experiment && r.dataset === f.dataset && r.modality === f.modality
    && r.status === "ok" && isNum(r.pr_auc)
    && (!f.paradigm || r.paradigm === f.paradigm)
    && (!f.window || String(r.window_size) === f.window)
    && (!f.feature || r.feature_set === f.feature)
    && (!f.hideLeaks || !r.leak_flag));
  const exactGroup = !!(f.window && f.feature);
  if (!exactGroup) {
    const best = new Map();
    for (const r of rows) {
      const cur = best.get(r.model);
      if (!cur || better(r, cur) < 0) best.set(r.model, r);
    }
    rows = [...best.values()];
  }
  rows.sort(better);
  return { rows, exactGroup };
}

function niceTicks(lo, hi) {
  const span = hi - lo;
  const step = span > 0.6 ? 0.2 : span > 0.3 ? 0.1 : 0.05;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(2));
  return out;
}

function renderBoard() {
  const ladder = $("ladder");
  const detail = $("detail");
  if (!S.runs.length) {
    $("verdict").textContent = "No benchmark results yet.";
    ladder.replaceChildren(emptyState(
      "Results appear here after a benchmark run. Plan and run an experiment, then reload this page:",
      "hids bench plan --experiment E2\nhids bench run --experiment E2\nhids report"));
    detail.replaceChildren(h("p", { class: "hint", text: "Pick a model in the leaderboard to see its metrics." }));
    return;
  }
  const { rows, exactGroup } = boardRows();
  const f = ui.filters;
  const q = (f.search || "").trim().toLowerCase();
  if (!rows.length) {
    $("verdict").textContent = "No finished runs match these filters.";
    ladder.replaceChildren(emptyState("Widen the filters: choose “Best per model” for window and features, or any training type."));
    detail.replaceChildren();
    return;
  }
  const lead = rows[0];
  const leadLow = isNum(lead.pr_auc_ci_low) ? lead.pr_auc_ci_low : lead.pr_auc;
  const tied = (r) => r === lead || (isNum(r.pr_auc_ci_high) && r.pr_auc_ci_high >= leadLow);
  const nTied = rows.filter(tied).length - 1;

  // verdict sentence
  const modWord = f.modality === "sequence" ? "sequence" : "tabular";
  const v = $("verdict");
  v.replaceChildren(
    h("strong", { class: "code", text: lead.model }), ` leads ${dsName(f.dataset)} ${modWord} models at PR-AUC `,
    num(fmt(lead.pr_auc)),
    isNum(lead.pr_auc_ci_low) ? h("span", {}, " (95% CI ", num(`${fmt(lead.pr_auc_ci_low, 2)}–${fmt(lead.pr_auc_ci_high, 2)}`), ")") : "",
    ". ",
    nTied === 0 ? "No other model overlaps its interval."
      : nTied === 1 ? "One other model overlaps its interval, so the two are statistically tied."
      : `${nTied} others overlap its interval, so they are statistically tied with it.`,
    lead.leak_flag ? " Its score is flagged for host leakage." : "");

  // axis
  const lows = rows.map((r) => (isNum(r.pr_auc_ci_low) ? r.pr_auc_ci_low : r.pr_auc));
  const lo = Math.max(0, Math.floor((Math.min(...lows) - 0.02) * 10) / 10);
  const hi = Math.min(1, Math.ceil((Math.max(...rows.map((r) => (isNum(r.pr_auc_ci_high) ? r.pr_auc_ci_high : r.pr_auc))) + 0.02) * 10) / 10);
  const x = (val) => `${((Math.min(Math.max(val, lo), hi) - lo) / (hi - lo)) * 100}%`;
  const ticks = niceTicks(lo, hi);

  const head = h("div", { class: "ladder-head", "aria-hidden": "true" },
    h("span", { text: "#" }), h("span", { text: "Model" }),
    h("span", { text: exactGroup ? "" : "Config" }),
    h("span", { class: "axis" }, ticks.map((t) => h("span", { class: "tick", style: `left:${x(t)}`, text: t.toFixed(t * 100 % 10 ? 2 : 1) }))),
    h("span", { class: "r", text: "PR-AUC" }));

  const list = h("ol", { class: "rungs", "aria-label": `Models ranked by PR-AUC, ${dsName(f.dataset)}, ${modWord}` });
  if (!rows.some((r) => r.run_id === ui.selected)) ui.selected = null;
  if (!ui.selected) ui.selected = lead.run_id;

  rows.forEach((r, i) => {
    if (q && !r.model.toLowerCase().includes(q) && !(r.family || "").toLowerCase().includes(q)) return;
    const isTie = tied(r);
    const ciLo = isNum(r.pr_auc_ci_low) ? r.pr_auc_ci_low : r.pr_auc;
    const ciHi = isNum(r.pr_auc_ci_high) ? r.pr_auc_ci_high : r.pr_auc;
    const label = `${i + 1}. ${r.model}, PR-AUC ${fmt(r.pr_auc)}, interval ${fmt(ciLo, 2)} to ${fmt(ciHi, 2)}`
      + (isTie && r !== lead ? ", tied with the leader" : "") + (r.leak_flag ? ", leak flagged" : "");
    const btn = h("button", {
      type: "button", class: "rung", "aria-pressed": r.run_id === ui.selected ? "true" : "false",
      "aria-label": label, onclick: () => { ui.selected = r.run_id; renderBoard(); },
    },
      h("span", { class: "rank num", text: String(i + 1) }),
      h("span", { class: "who" },
        h("span", { class: "model" }, r.model, r.leak_flag ? h("span", { class: "flag", title: "Host-leak flag from the L2 control check", text: "leak" }) : null),
        h("span", { class: "family", text: [r.family, r.paradigm === "unsupervised" ? "normal-only" : "supervised"].filter(Boolean).join(", ") })),
      h("span", { class: "cfg num", text: exactGroup ? "" : `${r.feature_set}, ${r.window_size}` }),
      h("span", { class: "plot", "aria-hidden": "true" },
        ticks.map((t) => h("span", { class: "gridline", style: `left:${x(t)}` })),
        h("span", { class: "leadline", style: `left:${x(leadLow)}` }),
        h("span", { class: `ci${r === lead ? " is-lead" : isTie ? " is-tie" : ""}`, style: `left:${x(ciLo)};width:calc(${x(ciHi)} - ${x(ciLo)})` }),
        h("span", { class: "pt", style: `left:${x(r.pr_auc)}` })),
      h("span", { class: "val num", text: fmt(r.pr_auc) }));
    list.append(h("li", {}, btn));
  });

  const legend = h("div", { class: "ladder-legend" },
    h("span", { class: "key" }, h("i", {}), "Leader"),
    h("span", { class: "key" }, h("i", { class: "tie" }), "Interval overlaps the leader's (tied)"),
    h("span", { class: "key" }, h("i", { class: "out" }), "Clearly behind"),
    h("span", { class: "key" }, h("i", { class: "line" }), "Leader's lower bound"),
    h("span", {}, exactGroup
      ? `One leaderboard: window ${f.window} calls, ${f.feature}. Bars are 95% grouped-bootstrap intervals.`
      : "Each model shown at its best window and feature set; bars are 95% grouped-bootstrap intervals."));

  ladder.replaceChildren(head, list, legend);
  renderDetail(S.runs.find((r) => r.run_id === ui.selected));
}

function metricRows(r, t) {
  const g = (k) => r[`${k}_at_${t}`];
  const rows = [
    ["Attacks caught (TPR)", pct(g("tpr"))],
    ["False alarms, test windows", pct(g("fpr_test"), 2)],
    ["False alarms, validation", pct(g("fpr_val"), 2)],
    ["Precision", fmt(g("precision"))],
    ["F1", fmt(g("f1"))],
    ["MCC", fmt(g("mcc"))],
    ["Balanced accuracy", fmt(g("balanced_accuracy"))],
    ["Attack recordings detected", pct(g("detection_rate"))],
    ["Normal recordings with an alarm", pct(g("false_alarm_rec_rate"))],
  ];
  if (isNum(g("fa_per_hour"))) rows.push(["False alarms per hour (local)", fmt(g("fa_per_hour"), 2)]);
  if (isNum(g("ttd_s_median"))) rows.push(["Median time to detect", `${fmt(g("ttd_s_median"), 1)} s`]);
  if (isNum(g("ttd_calls_median"))) rows.push(["Median syscalls to detect", int(g("ttd_calls_median"))]);
  return rows;
}

function dl(rows) {
  return h("dl", { class: "metrics" }, rows.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { class: "num", text: v })]));
}

function renderDetail(r) {
  const d = $("detail");
  if (!r) { d.replaceChildren(h("p", { class: "hint", text: "Pick a model in the leaderboard to see its metrics." })); return; }
  const t = ui.threshold;

  const thr = h("fieldset", { class: "segmented thr" },
    h("legend", { text: "Alarm threshold, set on validation data" }),
    [["fpr", "1% false-alarm budget"], ["f1", "Best F1"]].map(([val, label]) =>
      h("label", {},
        h("input", { type: "radio", name: "thr", value: val, checked: t === val,
          onchange: () => { ui.threshold = val; store.set("hids-threshold", val); renderDetail(r); } }),
        h("span", { text: label }))));

  // all configs of this model in this experiment and dataset
  const mine = S.runs.filter((x) => x.experiment === r.experiment && x.dataset === r.dataset && x.model === r.model);
  const ws = [...new Set(mine.map((x) => x.window_size))].sort((a, b) => a - b);
  const fss = [...new Set(mine.map((x) => x.feature_set))].sort();
  const cell = (w, fs) => mine.find((x) => x.window_size === w && x.feature_set === fs);
  const grid = h("table", { class: "cfg-grid" },
    h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "" }), fss.map((fs) => h("th", { scope: "col", text: fs })))),
    h("tbody", {}, ws.map((w) => h("tr", {},
      h("th", { scope: "row", class: "num", text: String(w) }),
      fss.map((fs) => {
        const c = cell(w, fs);
        if (!c) return h("td", {}, h("span", { class: "none", text: "–" }));
        if (c.status !== "ok" || !isNum(c.pr_auc)) {
          return h("td", {}, h("button", { type: "button", title: `${c.status}`, "aria-pressed": c.run_id === r.run_id ? "true" : "false",
            style: "background:var(--fail-bg);color:var(--fail)", onclick: () => { ui.selected = c.run_id; renderDetail(c); }, text: c.status }));
        }
        const a = Math.max(0.08, Math.min(1, c.pr_auc));
        return h("td", {}, h("button", {
          type: "button", "aria-pressed": c.run_id === r.run_id ? "true" : "false",
          "aria-label": `window ${w}, ${fs}: PR-AUC ${fmt(c.pr_auc)}`,
          style: `background:color-mix(in srgb, var(--data) ${Math.round(a * 70)}%, var(--surface));color:${a > 0.55 ? "var(--surface)" : "var(--ink)"}`,
          onclick: () => { ui.selected = c.run_id; renderDetail(c); }, text: fmt(c.pr_auc, 2) }));
      })))));

  const logBox = h("div", {});
  const logBtn = r.has_log ? h("button", { type: "button", class: "btn", text: "Show run log",
    onclick: async () => {
      logBtn.disabled = true;
      try {
        const res = await fetch(`/api/log/${encodeURIComponent(r.run_id)}`, { cache: "no-store" });
        const body = await res.json();
        logBox.replaceChildren(h("pre", { class: "log", tabindex: "0", text: res.ok ? body.log : body.error }));
      } catch (e) {
        logBox.replaceChildren(h("p", { class: "hint", text: `The log could not be loaded: ${e.message}` }));
      }
      logBtn.remove();
    } }) : h("p", { class: "hint", text: "No log file for this run." });

  fill(d,
    h("h2", { text: r.model }),
    h("p", { class: "sub" }, [r.family, r.paradigm === "unsupervised" ? "trained on normal data only" : "trained on normal and attack data",
      `window ${r.window_size} calls`, `features ${r.feature_set}`].filter(Boolean).join(", ")),
    r.status !== "ok"
      ? h("p", {}, h("span", { class: `pill ${r.status}`, text: r.status }), " ", r.error || "")
      : h("div", { class: "headline-metric" },
        num(fmt(r.pr_auc), "big"),
        h("span", { class: "ci-text" }, "PR-AUC, 95% CI ", num(`${fmt(r.pr_auc_ci_low, 2)}–${fmt(r.pr_auc_ci_high, 2)}`),
          h("br"), "ROC-AUC ", num(fmt(r.roc_auc))),
      ),
    r.leak_flag ? h("p", { class: "hint" }, h("span", { class: "flag", text: "leak" }),
      ` The L2 control check scored ${fmt(r.host_leak_score, 2)}: this model may be telling machines apart, not attacks from normal activity.`) : null,
    r.status === "ok" ? [h("h3", { text: "At the alarm threshold" }), thr, dl(metricRows(r, t)),
      h("p", { class: "hint", text: t === "fpr"
        ? "Threshold where 1% of normal validation windows raise an alarm."
        : "Threshold that maximises F1 on validation windows." })] : null,
    ws.length ? [h("h3", { text: "PR-AUC across windows and feature sets" }), grid] : null,
    h("h3", { text: "Cost" }),
    dl([
      ["Training time", isNum(r.train_time_s) ? `${fmt(r.train_time_s, 1)} s` : "–"],
      ["Inference per window", isNum(r.infer_time_per_window_ms) ? `${fmt(r.infer_time_per_window_ms, 3)} ms` : "–"],
      ["Peak RAM", isNum(r.peak_ram_mb) ? `${int(r.peak_ram_mb)} MB` : "–"],
      ["Peak GPU memory", isNum(r.peak_gpu_ram_mb) && r.peak_gpu_ram_mb > 0 ? `${int(r.peak_gpu_ram_mb)} MB` : "–"],
      ["Training windows", int(r.n_train_samples) + (r.train_cap_applied ? " (capped)" : "")],
      ["Features", int(r.n_features)],
    ]),
    h("p", { class: "hint" }, "Run ", h("code", { text: r.run_id }), r.code_version ? ` on code ${String(r.code_version).slice(0, 7)}${r.is_dirty ? " (uncommitted changes)" : ""}` : "",
      r.preprocessing ? `, preprocessing ${r.preprocessing}` : ""),
    h("h3", { text: "Log" }), logBtn, logBox);
}

// ---------- run health ----------
const BAD = new Set(["failed", "timeout", "oom"]);
const STATUS_TEXT = {
  timeout: "Stopped at the time limit for its speed class",
  oom: "Ran out of memory, also at the reduced retry batch size",
  skipped_memory: "Skipped: the dense feature matrix would not fit in memory",
};
function renderHealth() {
  const p = $("panel-health");
  if (!S.runs.length) {
    p.replaceChildren(emptyState("No runs yet. Run counts and failures appear here once a benchmark has run.",
      "hids bench run --experiment E2"));
    return;
  }
  const byExp = new Map();
  for (const r of S.runs) {
    const e = byExp.get(r.experiment) || {};
    e[r.status] = (e[r.status] || 0) + 1;
    byExp.set(r.experiment, e);
  }
  const statuses = [...new Set(S.runs.map((r) => r.status))].sort((a, b) => (a === "ok" ? -1 : b === "ok" ? 1 : a < b ? -1 : 1));
  const summary = h("table", { class: "data" },
    h("thead", {}, h("tr", {}, h("th", { text: "Experiment" }), h("th", { text: "Completion" }),
      statuses.map((s) => h("th", { class: "r", text: s })), h("th", { class: "r", text: "total" }))),
    h("tbody", {}, [...byExp.entries()].sort().map(([exp, c]) => {
      const total = Object.values(c).reduce((a, b) => a + b, 0);
      const okN = c.ok || 0, badN = statuses.filter((s) => BAD.has(s)).reduce((a, s) => a + (c[s] || 0), 0);
      return h("tr", {},
        h("td", { text: exp }),
        h("td", {}, h("div", { class: "status-bar", role: "img", "aria-label": `${okN} of ${total} ok` },
          h("span", { class: "ok", style: `width:${(okN / total) * 100}%` }),
          h("span", { class: "bad", style: `width:${(badN / total) * 100}%` }),
          h("span", { class: "other", style: `width:${((total - okN - badN) / total) * 100}%` }))),
        statuses.map((s) => h("td", { class: "r num", text: int(c[s] || 0) })),
        h("td", { class: "r num", text: int(total) }));
    })));

  const bad = S.runs.filter((r) => r.status !== "ok").sort((a, b) =>
    a.experiment.localeCompare(b.experiment) || a.model.localeCompare(b.model)
    || a.feature_set.localeCompare(b.feature_set) || a.window_size - b.window_size);
  const logBox = h("div", { class: "block", id: "health-log" });
  const failures = bad.length ? h("div", { class: "table-wrap" }, h("table", { class: "data" },
    h("thead", {}, h("tr", {}, ["Experiment", "Model", "Features", "Window", "Status", "What happened"].map((x) => h("th", { text: x })))),
    h("tbody", {}, bad.map((r) => h("tr", {
      class: r.has_log ? "clickable" : null, tabindex: r.has_log ? "0" : null,
      title: r.has_log ? "Show the run log" : null,
      onclick: r.has_log ? () => showLog(r, logBox) : null,
      onkeydown: r.has_log ? (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); showLog(r, logBox); } } : null,
    },
      h("td", { text: r.experiment }), h("td", { class: "code", text: r.model }),
      h("td", { text: r.feature_set }), h("td", { class: "num", text: String(r.window_size) }),
      h("td", {}, h("span", { class: `pill ${r.status}`, text: r.status })),
      h("td", { class: "err", text: (r.error || "").split("\n")[0] || STATUS_TEXT[r.status] || "–" }))))))
    : h("div", { class: "empty" }, h("p", { text: "Every planned run finished successfully." }));

  p.replaceChildren(
    h("p", { class: "panel-intro", text: "How many planned runs finished, and why the others did not. Select a failed run to read its log." }),
    h("div", { class: "block" }, h("h2", { text: "Runs per experiment" }), h("div", { class: "table-wrap" }, summary)),
    h("div", { class: "block" }, h("h2", { text: `Runs that did not finish (${bad.length})` }), failures),
    logBox);
}

async function showLog(r, box) {
  box.replaceChildren(h("h2", { text: `Log for ${r.model}, ${r.feature_set}, window ${r.window_size}` }), h("p", { class: "hint", text: "Loading…" }));
  try {
    const res = await fetch(`/api/log/${encodeURIComponent(r.run_id)}`, { cache: "no-store" });
    const body = await res.json();
    box.replaceChildren(box.firstChild, h("pre", { class: "log", tabindex: "0", text: res.ok ? body.log : body.error }));
  } catch (e) {
    box.replaceChildren(box.firstChild, h("p", { class: "hint", text: `The log could not be loaded: ${e.message}` }));
  }
  box.scrollIntoView({ block: "start" });
}

// ---------- leakage ----------
function dataTable(cols, rows) {
  return h("div", { class: "table-wrap" }, h("table", { class: "data" },
    h("thead", {}, h("tr", {}, cols.map(([label, , right]) => h("th", { class: right ? "r" : null, text: label })))),
    h("tbody", {}, rows.map((r) => h("tr", {}, cols.map(([, get, right, cls]) =>
      h("td", { class: [right ? "r num" : "", cls || ""].join(" ").trim() || null, text: get(r) })))))));
}

function renderLeakage() {
  const L = S.leakage;
  const needE3 = "Needs experiment E3, which mixes your local sessions with LID-DS 2021 data.";
  const block = (title, what, body) => h("div", { class: "block" }, h("h2", { text: title }), h("p", { text: what }), body);
  const notRun = (cmd) => emptyState(`Not run yet. ${needE3}`, cmd);

  $("panel-leakage").replaceChildren(
    h("p", { class: "panel-intro", text: "Mixing data from your own machine with public attack data lets a model score well by recognising which machine a window came from. These four checks look for that." }),
    block("L1: can a model tell the machines apart?",
      "A simple classifier tries to predict the source machine from normal windows alone. ROC-AUC near 0.5 is good; near 1.0 means the sources are easy to tell apart.",
      L.l1 ? dataTable([["Features", (r) => r.feature_set], ["Window", (r) => String(r.window_size), true],
        ["Balanced accuracy", (r) => fmt(r.balanced_accuracy), true], ["ROC-AUC", (r) => fmt(r.roc_auc), true]], L.l1)
        : notRun("hids leak l1")),
    block("L2: does it still “detect” fake attacks?",
      "E3 is rerun with every attack window replaced by normal LID-DS windows. A model that still scores high is detecting the machine, not the attack, and gets a leak flag.",
      L.l2 ? h("div", { class: "empty" },
        h("p", {}, num(`${L.l2.flagged} of ${L.l2.total}`), " runs flagged."),
        L.l2.models.length ? h("p", {}, "Flagged models: ", h("span", { class: "code", text: L.l2.models.join(", ") })) : h("p", { text: "No model is flagged." }))
        : notRun("hids leak l2")),
    block("L3: false alarms on a session the model never saw",
      "Each local session is held out in turn; the false-alarm rate on it shows how the model would behave on a new day of normal use.",
      L.l3 ? dataTable([["Model", (r) => r.model, false, "code"], ["Modality", (r) => r.modality],
        ["Worst session FPR", (r) => pct(r.fpr_max, 2), true], ["Median session FPR", (r) => pct(r.fpr_median, 2), true]], L.l3)
        : notRun("hids leak l3")),
    block("L4: does timing alone carry the score?",
      "Compares each model's best result with timing features (F5) against its best without them. A large gain from timing, together with high L1 separability, points to machine-specific timing rather than attack behaviour.",
      L.l4 ? dataTable([["Model", (r) => r.model, false, "code"], ["Best with timing", (r) => fmt(r.best_f5_pr_auc), true],
        ["Best without", (r) => fmt(r.best_other_pr_auc), true], ["Gain", (r) => fmt(r.delta), true],
        ["Timing L1 ROC-AUC", (r) => fmt(r.f5_l1_roc_auc), true]], L.l4)
        : notRun("hids leak l4")));
}

// ---------- data and sessions ----------
function emptyState(text, cmd) {
  return h("div", { class: "empty" }, h("p", { text }), cmd ? h("code", { class: "cmd", text: cmd }) : null);
}

function renderData() {
  const sessions = S.sessions;
  const sess = sessions.length
    ? dataTable([
      ["Session", (r) => r.session, false, "code"],
      ["Status", () => ""],
      ["Recorded", (r) => (r.start_time ? when(r.start_time) : "–")],
      ["Length", (r) => (isNum(r.duration_min) ? `${fmt(r.duration_min, 1)} min` : "–"), true],
      ["Capture files", (r) => String(r.files), true],
      ["Activities", (r) => (r.activities || []).join(", ") || "–"],
      ["Warnings", (r) => (r.warnings || []).map(warningText).join("; ") || "none"],
    ], sessions)
    : emptyState("No local sessions recorded yet. Record at least five (the split needs 3 for training, 1 for validation, 1 for testing), starting with a one-minute test:",
      "sudo collect/record.sh session_001 --activities browsing,coding --minutes 1");
  if (sessions.length) {
    // status pills: fill the empty Status column
    const rows = sess.querySelectorAll("tbody tr");
    sessions.forEach((s, i) => rows[i].children[1].replaceChildren(h("span", { class: `pill ${s.status}`, text: s.status.replace("_", " ") })));
  }
  const valid = sessions.filter((s) => s.status === "valid").length;

  const splits = S.splits.length ? S.splits.map((sp) => h("div", { class: "block" },
    h("h2", { text: `Experiment ${sp.experiment}` }),
    dataTable([
      ["Dataset", (r) => dsName(r.dataset)], ["Split", (r) => r.split], ["Role", (r) => r.role],
      ["Traces", (r) => int(r.traces), true],
      ...sp.window_sizes.map((w) => [`Windows of ${w}`, (r) => int(r[String(w)]), true]),
    ], sp.rows)))
    : [emptyState("No experiment splits yet.", "hids split --experiment E2")];

  const ingest = S.ingest.length ? dataTable([
    ["Source", (r) => dsName(r.source)], ["Traces", (r) => int(r.traces), true],
    ["Syscalls kept", (r) => int(r.final_events), true], ["Raw events", (r) => int(r.raw_events), true],
    ["Non-syscall dropped", (r) => int(r.non_syscall_dropped), true], ["Malformed lines", (r) => int(r.malformed_lines), true],
    ["Traces failed", (r) => int(r.traces_failed), true],
  ], S.ingest) : emptyState("Nothing ingested yet.", "hids ingest adfa");

  $("panel-data").replaceChildren(
    h("div", { class: "block" }, h("h2", { text: "Local sessions" }),
      h("p", { text: sessions.length ? `${valid} of ${sessions.length} sessions are valid and will be used. Local sessions are treated as normal activity only.` : "Sessions recorded on this machine. They are treated as normal activity only." }),
      sess),
    h("div", { class: "block" }, h("h2", { text: "Ingested data" }), ingest),
    ...splits);
}

function warningText(w) {
  return {
    drops_unknown: "sysdig did not report dropped events",
    high_drops: "many events dropped",
    no_captures: "no capture file",
  }[w] || w;
}

// ---------- boot ----------
document.addEventListener("DOMContentLoaded", () => {
  wireTabs();
  wireControls();
  showTab(location.hash.slice(1) || "leaderboard");
  $("reload").addEventListener("click", load);
  const themeBtn = $("theme");
  const effective = () => document.documentElement.dataset.theme
    || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const label = () => { themeBtn.textContent = effective() === "dark" ? "Light" : "Dark"; };
  themeBtn.addEventListener("click", () => {
    const next = effective() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("hids-theme", next); } catch (e) { /* ignore */ }
    label();
  });
  label();
  load();
});
