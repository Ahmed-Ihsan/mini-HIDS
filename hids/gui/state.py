"""Read-only snapshot of benchmark results, leakage checks, data and local sessions
for the dashboard (`hids gui`). Nothing here writes to disk."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from hids.bench.leakage import L1_FILE, L3_SUMMARY_FILE, L4_FILE
from hids.bench.runner import L2_FILE
from hids.paths import Paths

# control and leakage reruns: their PR-AUCs are not detection results (as in the report)
CONTROL_EXPERIMENTS = ("L3", "E3C")

RUN_COLUMNS = [
    "run_id", "experiment", "dataset", "scenario", "modality", "paradigm", "family",
    "model", "feature_set", "window_size", "status", "error", "degenerate_scores",
    "preprocessing", "train_cap_applied", "n_train_samples", "n_features",
    "train_time_s", "infer_time_per_window_ms", "peak_ram_mb", "peak_gpu_ram_mb",
    "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "roc_auc", "roc_auc_ci_low",
    "roc_auc_ci_high", "host_leak_score", "leak_flag", "code_version", "is_dirty",
    "finished_at",
]
# per-threshold metrics, sent as <name>_at_fpr and <name>_at_f1
THRESHOLD_METRICS = [
    "tpr", "fpr_val", "fpr_test", "precision", "f1", "specificity", "balanced_accuracy",
    "mcc", "detection_rate", "false_alarm_rec_rate", "ttd_s_median", "ttd_calls_median",
    "fa_per_hour",
]
_ERROR_CHARS = 400
_LOG_LINES = 200
RUN_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def _clean(v):
    """JSON-safe scalar: NaN/inf become null."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _records(df: pl.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.iter_rows(named=True)]


def _mtime(p: Path) -> str | None:
    try:
        return datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def _runs(paths: Paths) -> tuple[list[dict], dict]:
    runs_file = paths.results / "runs.parquet"
    meta = {"file": str(runs_file), "updated_at": _mtime(runs_file), "stale": False}
    if not runs_file.exists():
        return [], meta
    df = pl.read_parquet(runs_file)
    cols = RUN_COLUMNS + [f"{m}_at_{t}" for m in THRESHOLD_METRICS for t in ("fpr", "f1")]
    df = df.select([c for c in cols if c in df.columns])
    if "error" in df.columns:
        df = df.with_columns(pl.col("error").str.slice(0, _ERROR_CHARS))
    logs = paths.results / "logs"
    df = df.with_columns(has_log=pl.col("run_id").map_elements(
        lambda r: (logs / f"{r}.log").is_file(), return_dtype=pl.Boolean))
    # per-run files newer than the compacted table: `hids report` (or bench status) refreshes it
    newest = max((f.stat().st_mtime for f in (paths.results / "runs").glob("*.parquet")),
                 default=0.0)
    meta["stale"] = newest > runs_file.stat().st_mtime
    return _records(df), meta


def _read(path: Path) -> pl.DataFrame | None:
    return pl.read_parquet(path) if path.exists() else None


def _leakage(paths: Paths) -> dict:
    out: dict = {"l1": None, "l2": None, "l3": None, "l4": None}
    l1 = _read(paths.results / L1_FILE)
    if l1 is not None:
        out["l1"] = _records(l1.filter(pl.col("fold").is_null())
                             .select("feature_set", "window_size", "balanced_accuracy",
                                     "roc_auc").sort("feature_set", "window_size"))
    l2 = _read(paths.results / L2_FILE)
    if l2 is not None:
        flagged = l2.filter(pl.col("leak_flag"))
        out["l2"] = {"total": l2.height, "flagged": flagged.height,
                     "models": sorted(set(flagged["model"].to_list()))}
    l3 = _read(paths.results / L3_SUMMARY_FILE)
    if l3 is not None:
        out["l3"] = _records(l3.sort("model"))
    l4 = _read(paths.results / L4_FILE)
    if l4 is not None:
        out["l4"] = _records(l4.sort("model"))
    return out


def _splits(paths: Paths) -> list[dict]:
    if not paths.splits.is_dir():
        return []
    key = ["dataset", "split", "role"]
    out = []
    for f in sorted(paths.splits.glob("*.parquet")):
        counts = pl.read_parquet(f).group_by(key).agg(traces=pl.len())
        wdir = paths.windows / f.stem
        sizes = []
        if wdir.is_dir():
            # skip the w=<size>.caps.parquet sidecar (as the report does)
            for p in sorted((p for p in wdir.glob("w=*.parquet")
                             if not p.name.endswith(".caps.parquet")),
                            key=lambda p: int(p.stem.split("=")[1])):
                size = p.stem.split("=")[1]
                win = pl.scan_parquet(p).group_by(key).agg(pl.len().alias(size)).collect()
                counts = counts.join(win, on=key, how="left")
                sizes.append(size)
        out.append({"experiment": f.stem, "window_sizes": [int(s) for s in sizes],
                    "rows": _records(counts.sort(key))})
    return out


def _ingest(paths: Paths) -> list[dict]:
    if not paths.ingest_stats_file.exists():
        return []
    stats = pl.read_parquet(paths.ingest_stats_file)
    if stats.is_empty():
        return []
    sums = ["final_events", "raw_events", "non_syscall_dropped", "merged_pairs",
            "unmatched_entries", "unmatched_exits", "malformed_lines", "unknown_syscalls"]
    return _records(stats.group_by("source").agg(
        *[pl.col(c).sum() for c in sums if c in stats.columns],
        traces=pl.len(), traces_failed=pl.col("error").is_not_null().sum()).sort("source"))


def _sessions(paths: Paths) -> list[dict]:
    out = []
    for sdir in sorted(p for p in (paths.raw / "local").glob("session_*") if p.is_dir()):
        row: dict = {"session": sdir.name, "status": "no_manifest", "warnings": [],
                     "files": len(list(sdir.glob("capture-*.scap*")))}
        try:
            m = json.loads((sdir / "manifest.json").read_text())
        except (OSError, ValueError):
            out.append(row)
            continue
        v = m.get("validation") or {}
        duration = None
        try:
            duration = (datetime.fromisoformat(m["end_time"])
                        - datetime.fromisoformat(m["start_time"])).total_seconds() / 60
        except (KeyError, TypeError, ValueError):
            pass
        row.update(
            status=v.get("status") or "not_validated", warnings=v.get("warnings") or [],
            excluded=v.get("excluded_events_found"), checked_at=v.get("checked_at"),
            start_time=m.get("start_time"), duration_min=duration,
            activities=m.get("activities") or [], profile=m.get("profile"),
            drop_pct=(m.get("drops") or {}).get("drop_pct"))
        out.append(row)
    return out


def build_state(paths: Paths) -> dict:
    runs, runs_meta = _runs(paths)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(paths.root),
        "runs": runs,
        "runs_meta": runs_meta,
        "control_experiments": list(CONTROL_EXPERIMENTS),
        "leakage": _leakage(paths),
        "splits": _splits(paths),
        "ingest": _ingest(paths),
        "sessions": _sessions(paths),
    }


def read_log(paths: Paths, run_id: str) -> str | None:
    """Last lines of a run's log, or None for an unknown or malformed run id."""
    if not RUN_ID_RE.match(run_id):
        return None
    path = paths.results / "logs" / f"{run_id}.log"
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    return "\n".join(lines[-_LOG_LINES:])
