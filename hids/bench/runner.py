"""Sequential, resumable benchmark runner.

Leakage rules: unsupervised fit sees only split=train/role=normal; supervised fit sees
only split=train; thresholds come from validation only (thr_fpr from NORMAL validation
windows); test labels feed metrics only.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from hids.bench.bootstrap import bootstrap_groups, grouped_bootstrap
from hids.bench.metrics import (evaluate_scores, false_alarms_per_hour, pr_auc_fast,
                                recording_rates, roc_auc_fast, time_to_detect)
from hids.bench.prep import apply_train_cap, densify
from hids.bench.provenance import RunSpec, lib_versions, run_id
from hids.bench.thresholds import threshold_f1, threshold_fpr
from hids.config import Config
from hids.features.build import FEATURE_INPUT, build_features
from hids.features.cache import CacheKey, FeatureCache
from hids.features.store import SequenceStore, window_ts
from hids.features.windows import window_codes
from hids.models.spec import make_detector
from hids.paths import Paths

RESULT_KEYS = (
    "run_id", "experiment", "dataset", "scenario", "modality", "paradigm", "family", "model",
    "feature_set", "window_size", "seed", "status", "error", "degenerate_scores", "attempt",
    "preprocessing", "class_weight_used", "train_cap_applied", "n_train_samples", "n_features",
    "n_threads", "batch_size_used", "train_time_s", "infer_time_per_window_ms", "peak_ram_mb",
    "peak_gpu_ram_mb", "pr_auc", "roc_auc", "thr_fpr", "thr_f1", "tpr_at_fpr",
    "fpr_val_at_fpr", "fpr_test_at_fpr", "precision_at_fpr", "f1_at_fpr", "tp_at_fpr",
    "fp_at_fpr", "tn_at_fpr", "fn_at_fpr", "specificity_at_fpr", "accuracy_at_fpr",
    "balanced_accuracy_at_fpr", "mcc_at_fpr", "detection_rate_at_fpr",
    "false_alarm_rec_rate_at_fpr", "tpr_at_f1", "fpr_val_at_f1", "fpr_test_at_f1",
    "precision_at_f1", "f1_at_f1", "tp_at_f1", "fp_at_f1", "tn_at_f1", "fn_at_f1",
    "specificity_at_f1", "accuracy_at_f1", "balanced_accuracy_at_f1", "mcc_at_f1",
    "detection_rate_at_f1", "false_alarm_rec_rate_at_f1",
    "pr_auc_ci_low", "pr_auc_ci_high", "roc_auc_ci_low", "roc_auc_ci_high",
    "tpr_at_fpr_ci_low", "tpr_at_fpr_ci_high", "fpr_test_at_fpr_ci_low",
    "fpr_test_at_fpr_ci_high", "ttd_s_median_at_fpr", "ttd_s_p90_at_fpr",
    "ttd_calls_median_at_fpr", "ttd_calls_p90_at_fpr", "ttd_s_median_at_f1",
    "ttd_s_p90_at_f1", "ttd_calls_median_at_f1", "ttd_calls_p90_at_f1",
    "fa_per_hour_at_fpr", "fa_per_hour_at_f1", "fa_per_hour_at_fpr_ci_low",
    "fa_per_hour_at_fpr_ci_high", "host_leak_score", "leak_flag",
    "code_version", "is_dirty", "data_fingerprint", "lib_versions", "started_at",
    "finished_at")

_S, _F, _I, _B = pl.String, pl.Float64, pl.Int64, pl.Boolean
RESULT_SCHEMA = {k: _F for k in RESULT_KEYS}
RESULT_SCHEMA.update({k: _S for k in (
    "run_id", "experiment", "dataset", "scenario", "modality", "paradigm", "family", "model",
    "feature_set", "status", "error", "preprocessing", "code_version", "data_fingerprint",
    "lib_versions", "started_at", "finished_at")})
RESULT_SCHEMA.update({k: _I for k in ("window_size", "seed", "attempt", "n_train_samples",
                                      "n_features", "n_threads", "batch_size_used",
                                      "tp_at_fpr", "fp_at_fpr", "tn_at_fpr",
                                      "fn_at_fpr", "tp_at_f1", "fp_at_f1", "tn_at_f1",
                                      "fn_at_f1")})
RESULT_SCHEMA.update({k: _B for k in ("degenerate_scores", "class_weight_used",
                                      "train_cap_applied", "is_dirty", "leak_flag")})


@dataclass
class RunContext:
    paths: Paths
    cfg: Config
    stores: Mapping[str, SequenceStore]  # dataset -> store
    windows: dict[int, pl.DataFrame]
    traces: pl.DataFrame
    registry: dict
    code_version: str
    is_dirty: bool
    fingerprint: dict[int, str]  # keyed by window size
    splits: pl.DataFrame
    cache: FeatureCache | None
    file_hashes: dict[str, str]  # "splits", f"w{w}" -> sha256 of the file
    caps: pl.DataFrame | None = None  # window caps: session_id, split, pre_cap, kept


@dataclass
class BatchSummary:
    executed: int
    skipped_existing: int
    failed: int


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scenario(dataset: str) -> str | None:
    if dataset.startswith("lidds/"):
        return dataset.split("lidds/", 1)[1]
    return "adfa" if dataset == "adfa" else None


def _row(spec: RunSpec, ctx, status: str, started_at: str, *, error=None,
         **fields) -> dict:
    """The single constructor of result rows, so every status has the same keys.

    `ctx` is only read for registry, code_version, is_dirty and fingerprint, so
    callers outside a full RunContext (the scheduler) may pass a light stand-in."""
    row = dict.fromkeys(RESULT_KEYS)
    model = ctx.registry.get(spec.model)
    row.update(
        run_id=run_id(spec, ctx.code_version, ctx.fingerprint[spec.window_size]),
        experiment=spec.experiment, dataset=spec.dataset, scenario=_scenario(spec.dataset),
        modality=spec.modality, paradigm=spec.paradigm,
        family=model.family if model else None, model=spec.model,
        feature_set=spec.feature_set, window_size=spec.window_size, seed=spec.seed,
        status=status, error=error, attempt=1, code_version=ctx.code_version,
        is_dirty=ctx.is_dirty, data_fingerprint=ctx.fingerprint[spec.window_size],
        lib_versions=json.dumps(lib_versions(), sort_keys=True),
        started_at=started_at, finished_at=_now())
    unknown = set(fields) - set(RESULT_KEYS)
    if unknown:
        raise KeyError(f"unknown result keys {sorted(unknown)}")
    row.update(fields)
    return row


def _select(w: pl.DataFrame, split: str, roles: list[str]) -> pl.DataFrame:
    return w.filter((pl.col("split") == split) & pl.col("role").is_in(roles))


_FA_SESSION_SCHEMA = {"trace_id": pl.String, "start_ts": pl.Int64,
                      "duration_s": pl.Float64, "coverage": pl.Float64}


def _fa_sessions(ctx: RunContext, test: pl.DataFrame) -> pl.DataFrame:
    """Local test sessions with their coverage: kept/pre-cap of the test split, 1.0
    when the session's windows were not capped."""
    local = ctx.traces.filter(pl.col("source") == "local")
    if not local.height or not test.height:
        return pl.DataFrame(schema=_FA_SESSION_SCHEMA)
    sess = (local.join(test.select("trace_id").unique(), on="trace_id", how="semi")
            .select("trace_id", "session_id", "start_ts", "duration_s"))
    if ctx.caps is not None and sess.height:
        caps = (ctx.caps.filter((pl.col("split") == "test")
                                & pl.col("dataset").is_in(test["dataset"].unique().to_list()))
                .select("session_id", coverage=pl.col("kept") / pl.col("pre_cap")))
        sess = sess.join(caps, on="session_id", how="left").with_columns(
            pl.col("coverage").fill_null(1.0))
    else:
        sess = sess.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("coverage"))
    return sess.select("trace_id", "start_ts", "duration_s", "coverage")


def _peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _peak_gpu_ram_mb() -> float | None:
    """Only meaningful if torch is already imported and its CUDA context is up."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        return torch.cuda.max_memory_allocated() / 2**20
    return None


def _batch_size(det) -> int | None:
    """Batch size of a GPU detector, also when wrapped by an adapter (PyOD models)."""
    for obj in (det, getattr(det, "estimator", None)):
        bs = getattr(obj, "batch_size", None)
        if bs is not None:
            return int(bs)
    return None


def _two_class(fn) -> callable:
    """Wrap a two-class metric so single-class resamples are skipped (None)."""

    def call(s: np.ndarray, y: np.ndarray) -> float | None:
        if not ((y == 1).any() and (y == 0).any()):
            return None
        return float(fn(y, s))

    return call


def _bootstrap_ci_fields(s_test: np.ndarray, y_test: np.ndarray, test: pl.DataFrame,
                         cfg: Config, thr_fpr: float | None) -> dict:
    """Grouped-bootstrap CI bounds (SPEC §10.3); tau_fpr held fixed inside resamples."""
    metrics = {"pr_auc": _two_class(pr_auc_fast), "roc_auc": _two_class(roc_auc_fast)}
    if thr_fpr is not None:

        def tpr(s: np.ndarray, y: np.ndarray) -> float | None:
            pos = int((y == 1).sum())
            return float(((s >= thr_fpr) & (y == 1)).sum() / pos) if pos else None

        def fpr(s: np.ndarray, y: np.ndarray) -> float | None:
            neg = int((y == 0).sum())
            return float(((s >= thr_fpr) & (y == 0)).sum() / neg) if neg else None

        metrics["tpr_at_fpr"] = tpr
        metrics["fpr_test_at_fpr"] = fpr
    res = grouped_bootstrap(s_test, y_test, bootstrap_groups(test), metrics,
                            cfg.bootstrap_resamples, cfg.seed)
    fields: dict = {}
    for name in ("pr_auc", "roc_auc", "tpr_at_fpr", "fpr_test_at_fpr"):
        low, high = res.get(name, (None, None))
        fields[f"{name}_ci_low"], fields[f"{name}_ci_high"] = low, high
    return fields


def execute_run(spec: RunSpec, ctx: RunContext) -> tuple[dict, pl.DataFrame | None]:
    started = _now()
    try:
        return _execute(spec, ctx, started)
    except Exception as e:
        tb = "".join(traceback.format_exc().splitlines(keepends=True)[-20:])
        return _row(spec, ctx, "failed", started, error=f"{type(e).__name__}: {e}\n{tb}"), None


def _features(spec: RunSpec, ctx: RunContext, fit: pl.DataFrame, val: pl.DataFrame,
              test: pl.DataFrame, cap_hash: str | None) -> tuple:
    """Train/val/test matrices for the run's feature set; cache-backed when available."""
    store = ctx.stores[spec.dataset]
    kind = FEATURE_INPUT[spec.feature_set]

    def win(df: pl.DataFrame) -> list:
        return window_ts(store, df) if kind == "ts" else window_codes(store, df)

    if ctx.cache is None:
        return build_features(spec.feature_set, spec.window_size, win(fit), win(val),
                              win(test), top_k=ctx.cfg.ngram_top_k)
    key = CacheKey(code_version=ctx.code_version, experiment=spec.experiment,
                   dataset=spec.dataset, splits_hash=ctx.file_hashes["splits"],
                   windows_hash=ctx.file_hashes[f"w{spec.window_size}"],
                   window_size=spec.window_size, feature_set=spec.feature_set,
                   paradigm=spec.paradigm, cap_hash=cap_hash or "none")
    return ctx.cache.get_or_build(key, lambda: build_features(
        spec.feature_set, spec.window_size, win(fit), win(val), win(test),
        top_k=ctx.cfg.ngram_top_k))


def _execute(spec: RunSpec, ctx: RunContext, started: str) -> tuple[dict, pl.DataFrame | None]:
    model = ctx.registry[spec.model]
    supervised = spec.paradigm == "supervised"
    w = ctx.windows[spec.window_size].filter(pl.col("dataset") == spec.dataset)
    if supervised:
        fit = _select(w, "train", ["normal", "attack"])
        n_attack = (ctx.splits.filter((pl.col("role") == "attack")
                                      & (pl.col("dataset") == spec.dataset))
                    ["trace_id"].n_unique())
        if n_attack < 3 or not (fit["label"] == 1).any():
            return _row(spec, ctx, "skipped_insufficient_data", started,
                        error=None, n_train_samples=fit.height, train_cap_applied=False), None
    else:
        fit = _select(w, "train", ["normal"])
    val = _select(w, "val", ["normal", "attack"])
    test = _select(w, "test", ["normal", "attack"])

    fit, cap_hash = apply_train_cap(fit, model.train_cap, spec.seed, stratify=supervised)
    Xtr, Xva, Xte, _ = _features(spec, ctx, fit, val, test, cap_hash)

    sparse_input = sp.issparse(Xtr)
    if model.dense_only and any(sp.issparse(m) for m in (Xtr, Xva, Xte)):
        dense = densify([Xtr, Xva, Xte], ctx.cfg.dense_limit)
        if dense is None:
            return _row(spec, ctx, "skipped_memory", started, error=None,
                        n_train_samples=fit.height, n_features=int(Xtr.shape[1]),
                        train_cap_applied=cap_hash is not None, n_threads=1,
                        peak_ram_mb=_peak_ram_mb()), None
        Xtr, Xva, Xte = dense
        sparse_input = False

    det, prep = make_detector(model, spec.seed, sparse=sparse_input)
    y = fit["label"].to_numpy() if supervised else None

    def fit_score(d) -> tuple[float, np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        d.fit(Xtr, y)
        train_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        s_val, s_test = np.asarray(d.score(Xva)), np.asarray(d.score(Xte))
        n_eval = val.height + test.height
        infer_ms = (time.perf_counter() - t0) / max(n_eval, 1) * 1000
        return train_time, s_val, s_test, infer_ms

    batch_used = None
    if model.device == "gpu":
        import torch
        try:
            train_time, s_val, s_test, infer_ms = fit_score(det)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            try:
                bs = _batch_size(det)
                det, prep = make_detector(model, spec.seed, sparse=sparse_input,
                                          batch_size=bs // 2 if bs else None)
                train_time, s_val, s_test, infer_ms = fit_score(det)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                return _row(spec, ctx, "oom", started, error=f"{type(e).__name__}: {e}",
                            preprocessing=prep, n_train_samples=fit.height,
                            n_features=int(Xtr.shape[1]),
                            train_cap_applied=cap_hash is not None, n_threads=1,
                            batch_size_used=None, peak_ram_mb=_peak_ram_mb(),
                            peak_gpu_ram_mb=_peak_gpu_ram_mb()), None
        batch_used = _batch_size(det)
    else:
        train_time, s_val, s_test, infer_ms = fit_score(det)

    if not (np.isfinite(s_val).all() and np.isfinite(s_test).all()):
        return _row(spec, ctx, "failed", started, error="non_finite_scores",
                    preprocessing=prep,
                    class_weight_used=bool(model.supports_class_weight and supervised),
                    n_train_samples=fit.height, n_features=int(Xtr.shape[1]),
                    train_time_s=train_time, infer_time_per_window_ms=infer_ms,
                    train_cap_applied=cap_hash is not None, n_threads=1,
                    batch_size_used=batch_used, peak_ram_mb=_peak_ram_mb(),
                    peak_gpu_ram_mb=_peak_gpu_ram_mb()), None

    y_val, y_test = val["label"].to_numpy(), test["label"].to_numpy()
    normal_val = s_val[y_val == 0]
    thr_fpr = threshold_fpr(normal_val, ctx.cfg.fpr_quantile) if len(normal_val) else None
    thr_f1 = threshold_f1(s_val, y_val)
    sessions = _fa_sessions(ctx, test)

    fields: dict = {}
    for tag, thr in (("fpr", thr_fpr), ("f1", thr_f1)):
        if thr is None:
            continue
        m_val = evaluate_scores(s_val, y_val, thr)
        m_test = evaluate_scores(s_test, y_test, thr)
        rec = recording_rates(s_test, y_test, test["trace_id"], test["role"],
                              test["source"], thr)
        ttd = time_to_detect(test, s_test, thr, ctx.traces)
        fa = false_alarms_per_hour(test, s_test, thr, sessions,
                                   ctx.cfg.bootstrap_resamples, ctx.cfg.seed)
        fields.update({f"{k}_at_{tag}": v for k, v in ttd.items()})
        fields.update({f"tpr_at_{tag}": m_test["tpr"], f"fpr_val_at_{tag}": m_val["fpr"],
                       f"fpr_test_at_{tag}": m_test["fpr"],
                       f"precision_at_{tag}": m_test["precision"], f"f1_at_{tag}": m_test["f1"],
                       f"tp_at_{tag}": m_test["tp"], f"fp_at_{tag}": m_test["fp"],
                       f"tn_at_{tag}": m_test["tn"], f"fn_at_{tag}": m_test["fn"],
                       f"specificity_at_{tag}": m_test["specificity"],
                       f"accuracy_at_{tag}": m_test["accuracy"],
                       f"balanced_accuracy_at_{tag}": m_test["balanced_accuracy"],
                       f"mcc_at_{tag}": m_test["mcc"],
                       f"detection_rate_at_{tag}": rec["detection_rate"],
                       f"false_alarm_rec_rate_at_{tag}": rec["false_alarm_rec_rate"],
                       f"fa_per_hour_at_{tag}": fa["fa_per_hour"]})
        if tag == "fpr":
            fields["fa_per_hour_at_fpr_ci_low"] = fa["ci_low"]
            fields["fa_per_hour_at_fpr_ci_high"] = fa["ci_high"]
    m = evaluate_scores(s_test, y_test, None)
    row = _row(spec, ctx, "ok", started, degenerate_scores=m["degenerate"],
               preprocessing=prep,
               class_weight_used=bool(model.supports_class_weight and supervised),
               n_train_samples=fit.height, n_features=int(Xtr.shape[1]),
               train_time_s=train_time, infer_time_per_window_ms=infer_ms,
               train_cap_applied=cap_hash is not None, n_threads=1,
               batch_size_used=batch_used, peak_ram_mb=_peak_ram_mb(),
               peak_gpu_ram_mb=_peak_gpu_ram_mb(),
               pr_auc=m["pr_auc"], roc_auc=m["roc_auc"], thr_fpr=thr_fpr, thr_f1=thr_f1,
               **fields,
               **_bootstrap_ci_fields(s_test, y_test, test, ctx.cfg, thr_fpr))
    scores = pl.DataFrame({
        "window_id": val["window_id"].to_list() + test["window_id"].to_list(),
        "score": np.concatenate([s_val, s_test]).astype(np.float64)},
        schema={"window_id": pl.String, "score": pl.Float64})
    return row, scores


def atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def run_batch(runs: list[RunSpec], ctx: RunContext, execute=execute_run) -> BatchSummary:
    res = ctx.paths.results
    res.mkdir(parents=True, exist_ok=True)
    for tmp in res.rglob("*.tmp"):
        tmp.unlink()
    executed = skipped = failed = 0
    for spec in runs:
        rid = run_id(spec, ctx.code_version, ctx.fingerprint[spec.window_size])
        if (res / "runs" / f"{rid}.parquet").exists():
            skipped += 1
            continue
        started = _now()
        try:
            row, scores = execute(spec, ctx)
        except Exception as e:
            tb = "".join(traceback.format_exc().splitlines(keepends=True)[-20:])
            row, scores = _row(spec, ctx, "failed", started,
                               error=f"{type(e).__name__}: {e}\n{tb}"), None
        if row["status"] == "ok" and scores is not None:
            atomic_write_parquet(scores, res / "scores" / f"{rid}.parquet")
        atomic_write_parquet(pl.DataFrame([row], schema=RESULT_SCHEMA),
                             res / "runs" / f"{rid}.parquet")
        executed += 1
        failed += row["status"] == "failed"
    return BatchSummary(executed, skipped, failed)


CONFIG_KEY = ["experiment", "dataset", "model", "feature_set", "window_size", "seed"]


def _aligned(f: Path) -> pl.DataFrame:
    """Read a result file in RESULT_KEYS order / RESULT_SCHEMA dtypes, backfilling keys
    that predate newer metrics with null."""
    df = pl.read_parquet(f)
    return df.select([pl.col(k).cast(RESULT_SCHEMA[k]) if k in df.columns
                      else pl.lit(None, dtype=RESULT_SCHEMA[k]).alias(k)
                      for k in RESULT_KEYS])


L2_FILE = Path("leakage") / "l2.parquet"


def _fill_leak(df: pl.DataFrame, l2: pl.DataFrame) -> pl.DataFrame:
    """Left-join host_leak_score/leak_flag from l2.parquet by run_id; rows without an
    L2 row keep the null written by the runner."""
    cols = df.columns
    return (df.drop("host_leak_score", "leak_flag")
            .join(l2.select("run_id", "host_leak_score", "leak_flag"),
                  on="run_id", how="left")
            .select(cols))


def compact_results(paths: Paths) -> pl.DataFrame:
    """Latest row per configuration (by finished_at, ties -> last file in sorted order) goes
    to runs.parquet; superseded rows go to runs_history.parquet."""
    files = sorted((paths.results / "runs").glob("*.parquet"))
    if not files:
        df = pl.DataFrame(schema=RESULT_SCHEMA)
        atomic_write_parquet(df, paths.results / "runs.parquet")
        atomic_write_parquet(df, paths.results / "runs_history.parquet")
        return df
    allr = (pl.concat([_aligned(f).with_columns(_i=pl.lit(i, dtype=pl.Int64))
                       for i, f in enumerate(files)])
            .sort("finished_at", "_i").with_row_index("_r")
            .with_columns(_last=pl.col("_r") == pl.col("_r").max().over(CONFIG_KEY)))
    latest = allr.filter(pl.col("_last")).sort("_i").drop("_i", "_r", "_last")
    history = allr.filter(~pl.col("_last")).sort("_i").drop("_i", "_r", "_last")
    l2_file = paths.results / L2_FILE
    if l2_file.exists():
        l2 = pl.read_parquet(l2_file)
        latest, history = _fill_leak(latest, l2), _fill_leak(history, l2)
    atomic_write_parquet(latest, paths.results / "runs.parquet")
    atomic_write_parquet(history, paths.results / "runs_history.parquet")
    return latest
