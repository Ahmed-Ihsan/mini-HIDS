"""The static HTML report and the wide rank-matrix CSV under reports/."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import polars as pl

from hids.bench.leakage import L1_FILE, L3_SUMMARY_FILE, L4_FILE
from hids.bench.runner import L2_FILE
from hids.paths import Paths
from hids.report.ranks import rank_matrix

_NOT_RUN = '<p class="empty">not run</p>'
# control and leakage reruns: their PR-AUCs are not detection results
_CONTROL_EXPERIMENTS = ("L3", "E3C")

_CSS = """
:root { color-scheme: light dark; }
body { font-family: system-ui, sans-serif; margin: 0 auto; padding: 0 1rem;
       max-width: 80rem; line-height: 1.4; }
table { border-collapse: collapse; margin: 0.5rem 0 1.25rem;
        font-variant-numeric: tabular-nums; }
th, td { border: 1px solid #ccc; padding: 0.15rem 0.5rem; text-align: right; }
th { background: #f4f4f4; }
th:first-child, td:first-child { text-align: left; }
h2 { border-bottom: 1px solid #ccc; padding-bottom: 0.2rem; margin-top: 2rem; }
.empty { font-style: italic; color: #777; }
@media (prefers-color-scheme: dark) {
  body { background: #141414; color: #e8e8e8; }
  th, td { border-color: #3a3a3a; }
  th { background: #1e1e1e; }
  h2 { border-color: #3a3a3a; }
  a { color: #8ab4f8; }
  .empty { color: #999; }
}
"""


def _num(v, nd: int = 3) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def _ci(pr, lo, hi) -> str:
    if pr is None:
        return "—"
    if lo is None or hi is None:
        return f"{pr:.3f}"
    return f"{pr:.3f} [{lo:.2f}, {hi:.2f}]"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _wide_rank_matrix(runs: pl.DataFrame) -> pl.DataFrame:
    rm = rank_matrix(runs).filter(~pl.col("experiment").is_in(_CONTROL_EXPERIMENTS))
    if rm.is_empty():
        return pl.DataFrame(schema={"model": pl.String, "modality": pl.String})
    wide = (rm.with_columns(column=pl.col("experiment") + "|" + pl.col("dataset"))
              .pivot(on="column", index=["model", "modality"], values="median_rank",
                     aggregate_function="first")
              .sort("model", "modality"))
    return wide.select("model", "modality", *sorted(wide.columns[2:]))


def write_rank_matrix(runs: pl.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _wide_rank_matrix(runs).write_csv(path)
    return path


def _protocol() -> str:
    return ("<p>This is a standardized out-of-the-box benchmark under a fixed "
            "protocol: an explicit model registry with library defaults and a fixed "
            "seed (ADR-0008), trace-level train/val/test assignment before windowing "
            "(ADR-0006), fitting on training data only and thresholds taken from "
            "validation only (ADR-0009), and separate leaderboards per dataset and "
            "modality with no single winner (ADR-0010). Window sizes are 100, 250, "
            "500 and 1000 at stride size/2. PR-AUC is the primary metric, reported "
            "with 95% grouped-bootstrap confidence intervals; models whose interval "
            "overlaps the leader are reported as tied. Host/recording leakage is "
            "checked with L1–L4 (ADR-0011).</p>")


def _datasets(paths: Paths) -> str:
    """Per experiment: traces per (dataset, split, role) and window counts per window size."""
    if not paths.splits.is_dir():
        return _NOT_RUN
    key = ["dataset", "split", "role"]
    parts = []
    for f in sorted(paths.splits.glob("*.parquet")):
        exp = escape(f.stem)
        counts = pl.read_parquet(f).group_by(key).agg(traces=pl.len())
        wdir = paths.windows / f.stem
        wfiles = sorted((p for p in wdir.glob("w=*.parquet")
                         if not p.name.endswith(".caps.parquet")),
                        key=lambda p: int(p.stem.split("=")[1])) if wdir.is_dir() else []
        size_cols = []
        for p in wfiles:
            col = p.stem  # "w=<size>"
            win = pl.scan_parquet(p).group_by(key).agg(pl.len().alias(col)).collect()
            counts = counts.join(win, on=key, how="left")
            size_cols.append(col)
        rows = [[exp, escape(str(r["dataset"])), escape(str(r["split"])),
                 escape(str(r["role"])), str(r["traces"])]
                + ["—" if r[c] is None else str(r[c]) for c in size_cols]
                for r in counts.sort(key).iter_rows(named=True)]
        parts.append(f"<h3>{exp}</h3>"
                     + _table(["experiment", "dataset", "split", "role", "traces"]
                              + [f"windows {escape(c)}" for c in size_cols], rows))
    return "".join(parts) or _NOT_RUN


def _ingest(paths: Paths) -> str:
    if not paths.ingest_stats_file.exists():
        return _NOT_RUN
    stats = pl.read_parquet(paths.ingest_stats_file)
    if stats.is_empty():
        return _NOT_RUN
    agg = (stats.group_by("source").agg(
        final_events=pl.col("final_events").sum(),
        raw_events=pl.col("raw_events").sum(),
        non_syscall_dropped=pl.col("non_syscall_dropped").sum(),
        merged_pairs=pl.col("merged_pairs").sum(),
        unmatched_entries=pl.col("unmatched_entries").sum(),
        unmatched_exits=pl.col("unmatched_exits").sum(),
        malformed_lines=pl.col("malformed_lines").sum(),
        unknown_syscalls=pl.col("unknown_syscalls").sum(),
        traces_failed=pl.col("error").is_not_null().sum()).sort("source"))
    rows = [[escape(r["source"])] + [str(r[c]) for c in agg.columns[1:]]
            for r in agg.iter_rows(named=True)]
    return _table(["source", "final events", "raw events", "non-syscall dropped",
                   "merged pairs", "unmatched entries", "unmatched exits",
                   "malformed lines", "unknown syscalls", "traces failed"], rows)


def _leaderboards(runs: pl.DataFrame) -> str:
    ok = runs.filter(pl.col("status") == "ok", pl.col("pr_auc").is_not_null())
    if ok.is_empty():
        return _NOT_RUN
    parts = []
    for (exp, ds, mod), g in ok.sort(["experiment", "dataset", "modality"]).group_by(
            ["experiment", "dataset", "modality"], maintain_order=True):
        g = g.sort(["pr_auc", "window_size", "feature_set"],
                   descending=[True, False, False])
        # best run per model across window sizes and feature sets
        best = (g.unique(subset=["model"], keep="first", maintain_order=True)
                 .sort("pr_auc", "model", descending=[True, False]).head(15))
        best_low = best["pr_auc_ci_low"][0]
        rows = []
        for i, r in enumerate(best.iter_rows(named=True)):
            tied = (i == 0 or (r["pr_auc_ci_high"] is not None and best_low is not None
                               and r["pr_auc_ci_high"] >= best_low))
            name = f"{exp}__{str(ds).replace('/', '_')}__{mod}__w{r['window_size']}__{r['feature_set']}.csv"
            rows.append([f'<a href="leaderboards/{escape(name)}">{escape(r["model"])}</a>',
                         f'w={r["window_size"]} {escape(r["feature_set"])}',
                         _ci(r["pr_auc"], r["pr_auc_ci_low"], r["pr_auc_ci_high"]),
                         "tied" if tied else "", "⚠" if r["leak_flag"] else ""])
        parts.append(f"<h3>{escape(exp)} · {escape(str(ds))} · {escape(mod)}</h3>"
                     + _table(["model", "best config", "PR-AUC [95% CI]", "tied with best", "leak"],
                              rows))
    return "".join(parts)


def _rank_matrix_section(runs: pl.DataFrame) -> str:
    wide = _wide_rank_matrix(runs)
    if wide.is_empty():
        return _NOT_RUN
    cols = wide.columns[2:]
    rows = [[escape(r["model"]), escape(r["modality"])]
            + ["" if r[c] is None else f"{r[c]:.2f}" for c in cols]
            for r in wide.iter_rows(named=True)]
    return ("<p>Median rank over window sizes and feature sets per experiment and "
            "dataset; lower is better. E3C and L3 are excluded.</p>"
            + _table(["model", "modality"] + [escape(c) for c in cols], rows))


def _leakage(paths: Paths) -> str:
    parts = []
    l1_file = paths.results / L1_FILE
    if l1_file.exists():
        means = pl.read_parquet(l1_file).filter(pl.col("fold").is_null())
        if means.is_empty():
            parts.append("<h3>L1 host separability</h3>" + _NOT_RUN)
        else:
            rows = [[escape(r["feature_set"]), str(r["window_size"]),
                     _num(r["balanced_accuracy"]), _num(r["roc_auc"])]
                    for r in means.sort("feature_set", "window_size")
                    .iter_rows(named=True)]
            parts.append("<h3>L1 host separability (mean over folds)</h3>"
                         + _table(["feature set", "window size", "balanced accuracy",
                                   "ROC-AUC"], rows))
    else:
        parts.append("<h3>L1 host separability</h3>" + _NOT_RUN)
    l2_file = paths.results / L2_FILE
    if l2_file.exists():
        l2 = pl.read_parquet(l2_file)
        models = sorted(set(l2.filter(pl.col("leak_flag"))["model"].to_list()))
        parts.append("<h3>L2 control rerun</h3><p>"
                     f"{int(l2['leak_flag'].sum())}/{l2.height} ok E3 runs flagged"
                     + (f"; models: {escape(', '.join(models))}" if models else "")
                     + "</p>")
    else:
        parts.append("<h3>L2 control rerun</h3>" + _NOT_RUN)
    l3_file = paths.results / L3_SUMMARY_FILE
    if l3_file.exists():
        summary = pl.read_parquet(l3_file).sort("model")
        rows = [[escape(r["model"]), escape(r["modality"]), _num(r["fpr_max"]),
                 _num(r["fpr_median"])] for r in summary.iter_rows(named=True)]
        parts.append("<h3>L3 leave-one-session-out FPR</h3>"
                     + _table(["model", "modality", "max FPR", "median FPR"], rows))
    else:
        parts.append("<h3>L3 leave-one-session-out FPR</h3>" + _NOT_RUN)
    l4_file = paths.results / L4_FILE
    if l4_file.exists():
        l4 = pl.read_parquet(l4_file).sort("model")
        rows = [[escape(r["model"]), escape(r["modality"]), _num(r["best_f5_pr_auc"]),
                 str(r["best_f5_window"]), _num(r["best_other_pr_auc"]),
                 escape(str(r["best_other_feature_set"])), _num(r["delta"]),
                 _num(r["f5_l1_roc_auc"])] for r in l4.iter_rows(named=True)]
        parts.append("<h3>L4 timing (F5) contribution</h3>" + _table(
            ["model", "modality", "best F5 PR-AUC", "F5 window",
             "best F1–F4 PR-AUC", "best other feature set", "delta",
             "F5 L1 ROC-AUC"], rows))
    else:
        parts.append("<h3>L4 timing (F5) contribution</h3>" + _NOT_RUN)
    return "".join(parts)


def _compute(runs: pl.DataFrame) -> str:
    ok = runs.filter(pl.col("status") == "ok")
    if ok.is_empty():
        return _NOT_RUN
    agg = (ok.group_by("modality", "model").agg(
        pr_auc=pl.col("pr_auc").median(),
        infer_ms=pl.col("infer_time_per_window_ms").median(),
        train_s=pl.col("train_time_s").median(),
        peak_ram_mb=pl.col("peak_ram_mb").max())
        .sort("modality", "pr_auc", "model", descending=[False, True, False]))
    rows = [[escape(r["modality"]), escape(r["model"]), _num(r["pr_auc"]),
             _num(r["infer_ms"]), _num(r["train_s"]), _num(r["peak_ram_mb"], 1)]
            for r in agg.iter_rows(named=True)]
    return _table(["modality", "model", "median PR-AUC", "median inference ms/window",
                   "median train s", "max peak RAM MB"], rows)


def _drops_unknown(paths: Paths) -> bool:
    for m in sorted(paths.raw.glob("local/*/manifest.json")):
        try:
            drops = json.loads(m.read_text()).get("drops") or {}
        except (OSError, ValueError):
            continue
        if drops.get("drop_pct") is None:
            return True
    return False


def _deviations(paths: Paths) -> str:
    items = [
        "Attack recordings are carved into train/val/test at the recording level "
        "(ADR-0006) instead of following the published LID-DS protocol, so results "
        "are not directly comparable to published LID-DS numbers.",
        "Local sessions are capped at a maximum number of windows per session; false "
        "alarms per hour is computed over the covered fraction of each session's hours.",
        "Local event_idx follows the merged stream order (per-thread order is exact); "
        "a long-blocking call's row appears where its exit was read (SPEC section 5.1).",
        "Cross-dataset experiment E4 applies the syscall alias map (i386/legacy names "
        "to x86_64 names); the other experiments keep raw names (ADR-0005).",
    ]
    if _drops_unknown(paths):
        items.append("Drops unknown: at least one local session manifest lacks sysdig "
                     "drop statistics.")
    return "<ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>"


def render_report(paths: Paths, runs: pl.DataFrame) -> str:
    bench = runs.filter(~pl.col("experiment").is_in(_CONTROL_EXPERIMENTS))
    sections = [
        ("protocol", "Protocol", _protocol()),
        ("datasets", "Datasets", _datasets(paths)),
        ("ingest", "Ingest", _ingest(paths)),
        ("leaderboards", "Leaderboards", _leaderboards(bench)),
        ("rank-matrix", "Rank matrix", _rank_matrix_section(runs)),
        ("leakage", "Leakage checks", _leakage(paths)),
        ("compute", "Compute cost", _compute(bench)),
        ("deviations", "Known deviations", _deviations(paths)),
    ]
    body = "".join(f'<section id="{sid}"><h2>{escape(title)}</h2>{content}</section>\n'
                   for sid, title, content in sections)
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>miniHids benchmark report</title>\n"
            f"<style>{_CSS}</style>\n</head>\n<body>\n"
            "<h1>miniHids benchmark report</h1>\n"
            f"{body}</body>\n</html>\n")


def write_report(paths: Paths, runs: pl.DataFrame) -> Path:
    paths.reports.mkdir(parents=True, exist_ok=True)
    out = paths.reports / "index.html"
    out.write_text(render_report(paths, runs))
    return out
