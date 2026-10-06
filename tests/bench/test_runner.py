import numpy as np
import polars as pl
import pytest
import torch
from dataclasses import replace

from hids.bench import runner
from hids.bench.provenance import RunSpec, plan_runs, run_id
from hids.bench.runner import (RESULT_KEYS, atomic_write_parquet, compact_results, execute_run,
                               run_batch)
from hids.models.registry import REGISTRY
from hids.models.spec import ModelSpec

LOGREG = RunSpec("E2", "adfa", "sk_logreg_l2", "F1", 100, 42, "supervised", "tabular")
STIDE = RunSpec("E2", "adfa", "seq_stide", "F4", 100, 42, "unsupervised", "sequence")
IFOREST = RunSpec("E2", "adfa", "pyod_iforest", "F1", 100, 42, "unsupervised", "tabular")
ECOD = RunSpec("E2", "adfa", "pyod_ecod", "F1", 100, 42, "unsupervised", "tabular")


def _n_eval(ctx):
    w = ctx.windows[100]
    return w.filter(pl.col("split").is_in(["val", "test"])).height


def test_execute_run_ok(tiny_ctx):
    row, scores = execute_run(LOGREG, tiny_ctx)
    assert row["status"] == "ok" and row["pr_auc"] > 0.9
    assert scores.height == _n_eval(tiny_ctx) and scores.columns == ["window_id", "score"]
    assert row["run_id"] == run_id(LOGREG, "test", "fp")
    assert row["scenario"] == "adfa" and row["family"] == "linear" and row["attempt"] == 1
    assert row["class_weight_used"] is True and row["n_train_samples"] == 36
    assert row["n_features"] == 16 and row["error"] is None
    assert row["train_time_s"] >= 0 and row["infer_time_per_window_ms"] >= 0
    assert row["started_at"] <= row["finished_at"] and row["started_at"].endswith("+00:00")
    assert isinstance(row["lib_versions"], str)
    assert row["train_cap_applied"] is False and row["n_threads"] == 1
    assert row["batch_size_used"] is None and row["peak_gpu_ram_mb"] is None
    assert row["peak_ram_mb"] > 0
    n_test = tiny_ctx.windows[100].filter(pl.col("split") == "test").height
    assert row["detection_rate_at_f1"] is not None
    assert (row["tp_at_f1"] + row["fp_at_f1"] + row["tn_at_f1"] + row["fn_at_f1"]) == n_test


def test_result_row_has_all_keys_for_every_status(tiny_ctx, tiny_ctx_no_attacks):
    ok, _ = execute_run(STIDE, tiny_ctx)
    skipped, _ = execute_run(LOGREG, tiny_ctx_no_attacks)
    assert set(ok) == set(skipped) == set(RESULT_KEYS)


def test_unsupervised_trains_on_normal_only(tiny_ctx, monkeypatch):
    seen = {}

    class Spy:
        def fit(self, X, y=None):
            seen["n"], seen["y"] = X.shape[0], y
            return self

        def score(self, X):
            return np.zeros(X.shape[0])

    monkeypatch.setattr(runner, "make_detector",
                        lambda spec, seed, sparse=False, batch_size=None: (Spy(), "none"))
    row, _ = execute_run(IFOREST, tiny_ctx)
    assert seen["n"] == 24 and seen["y"] is None  # train/normal windows only
    assert row["n_train_samples"] == 24
    assert row["n_features"] == 11  # 10 normal codes + UNK; attack codes never in vocab
    assert row["class_weight_used"] is False


def test_supervised_fits_on_train_only_with_labels(tiny_ctx, monkeypatch):
    seen = {}

    class Spy:
        def fit(self, X, y=None):
            seen["n"], seen["y"] = X.shape[0], np.asarray(y)
            return self

        def score(self, X):
            return np.zeros(X.shape[0])

    monkeypatch.setattr(runner, "make_detector",
                        lambda spec, seed, sparse=False, batch_size=None: (Spy(), "none"))
    execute_run(LOGREG, tiny_ctx)
    assert seen["n"] == 36 and sorted(set(seen["y"].tolist())) == [0, 1]
    assert int(seen["y"].sum()) == 12


def test_thr_fpr_uses_normal_validation_windows_only(tiny_ctx):
    row, scores = execute_run(STIDE, tiny_ctx)
    assert row["thr_fpr"] == 0.0  # normal val windows score 0; attacks (score 1) excluded
    # scores tie at the threshold (>= convention), so normals are flagged at fpr 1.0
    assert row["fpr_val_at_fpr"] == 1.0 and row["tpr_at_fpr"] == 1.0
    assert row["thr_f1"] is not None and row["pr_auc"] == 1.0


def test_supervised_skipped_without_attacks(tiny_ctx_no_attacks):
    row, scores = execute_run(LOGREG, tiny_ctx_no_attacks)
    assert row["status"] == "skipped_insufficient_data" and scores is None
    assert row["pr_auc"] is None


def test_supervised_skipped_with_fewer_than_three_attack_traces(tiny_ctx):
    ctx = tiny_ctx
    keep = ctx.splits.filter((pl.col("role") != "attack")
                             | pl.col("trace_id").is_in(["attack_00", "attack_01"]))
    ctx.splits = keep
    ctx.windows = {100: ctx.windows[100].filter(pl.col("trace_id").is_in(keep["trace_id"].to_list()))}
    assert execute_run(LOGREG, ctx)[0]["status"] == "skipped_insufficient_data"


def test_execute_run_single_class_test_is_ok(tiny_ctx_val_attacks_only):
    row, scores = execute_run(STIDE, tiny_ctx_val_attacks_only)
    assert row["status"] == "ok" and row["pr_auc"] is None and scores is not None


def test_execute_run_exception_is_failed(tiny_ctx, monkeypatch):
    def boom(spec, seed, sparse=False, batch_size=None):
        raise RuntimeError("kaput")
    monkeypatch.setattr(runner, "make_detector", boom)
    row, scores = execute_run(STIDE, tiny_ctx)
    assert row["status"] == "failed" and scores is None
    assert row["error"].startswith("RuntimeError: kaput\n") and set(row) == set(RESULT_KEYS)


def _five(ctx):
    # the six Plan 1 models all fit the tiny synthetic data (newer catalog entries
    # like sk_qda / sk_nusvc legitimately fail at this scale with library defaults)
    reg = {n: REGISTRY[n] for n in ("sk_logreg_l2", "sk_random_forest", "pyod_iforest",
                                    "pyod_ecod", "pyod_gmm5", "seq_stide")}
    runs = plan_runs("E2", ["adfa"], reg, ["F1", "F4"], [100], 42)
    return [r for r in runs if r.model != "pyod_gmm5"]


def test_exception_becomes_failed_and_batch_continues(tiny_ctx):
    def boom(spec, ctx):
        if spec.model == "pyod_ecod":
            raise RuntimeError("x")
        return execute_run(spec, ctx)
    s = run_batch(_five(tiny_ctx), tiny_ctx, execute=boom)
    assert s.failed == 1 and s.executed == 5
    r = compact_results(tiny_ctx.paths)
    assert r.filter(pl.col("status") == "failed")["error"][0].startswith("RuntimeError: x")
    assert r.height == 5 and (tiny_ctx.paths.results / "runs.parquet").exists()
    scores_dir = tiny_ctx.paths.results / "scores"
    assert len(list(scores_dir.glob("*.parquet"))) == 4  # failed run writes no scores


def test_resume_skips_finished(tiny_ctx):
    runs = _five(tiny_ctx)
    first = run_batch(runs, tiny_ctx)
    assert first.executed == 5
    second = run_batch(runs, tiny_ctx)
    assert second.executed == 0 and second.skipped_existing == 5


def test_orphan_tmp_removed(tiny_ctx):
    d = tiny_ctx.paths.results / "runs"
    d.mkdir(parents=True)
    (d / "zz.parquet.tmp").write_bytes(b"junk")
    run_batch([], tiny_ctx)
    assert not (d / "zz.parquet.tmp").exists()


def test_atomic_write_leaves_no_tmp(tmp_path):
    p = tmp_path / "a.parquet"
    atomic_write_parquet(pl.DataFrame({"a": [1]}), p)
    assert pl.read_parquet(p)["a"].to_list() == [1]
    assert not list(tmp_path.glob("*.tmp"))


NEW_METRIC_KEYS = (
    "tp_at_fpr", "fp_at_fpr", "tn_at_fpr", "fn_at_fpr", "specificity_at_fpr", "accuracy_at_fpr",
    "balanced_accuracy_at_fpr", "mcc_at_fpr", "detection_rate_at_fpr",
    "false_alarm_rec_rate_at_fpr", "tp_at_f1", "fp_at_f1", "tn_at_f1", "fn_at_f1",
    "specificity_at_f1", "accuracy_at_f1", "balanced_accuracy_at_f1", "mcc_at_f1",
    "detection_rate_at_f1", "false_alarm_rec_rate_at_f1")


def test_compact_tolerates_old_runs_without_new_columns(tiny_ctx):
    runs = _five(tiny_ctx)[:1]
    run_batch(runs, tiny_ctx)
    f = next((tiny_ctx.paths.results / "runs").glob("*.parquet"))
    atomic_write_parquet(pl.read_parquet(f).drop(NEW_METRIC_KEYS), f)  # pre-change result file
    tiny_ctx.code_version = "test-v2"
    run_batch(runs, tiny_ctx)
    df = compact_results(tiny_ctx.paths)
    assert df.height == 1 and df.columns == list(RESULT_KEYS)
    assert df["tp_at_f1"].dtype == pl.Int64 and df["mcc_at_f1"].dtype == pl.Float64
    assert df["tp_at_f1"][0] is not None  # latest row is the new-format run
    hist = pl.read_parquet(tiny_ctx.paths.results / "runs_history.parquet")
    assert hist.height == 1 and hist["tp_at_f1"][0] is None  # old row backfilled with null


def test_compact_keeps_latest_row_per_config_and_archives_history(tiny_ctx):
    from hids.report.leaderboard import write_leaderboards
    runs = [r for r in _five(tiny_ctx) if r.model != "pyod_ecod"]  # ECOD warns; not needed
    n = len(runs)
    run_batch(runs, tiny_ctx)
    tiny_ctx.code_version = "test-v2"  # new commit => new run_ids, same configurations
    run_batch(runs, tiny_ctx)
    res = tiny_ctx.paths.results
    assert len(list((res / "runs").glob("*.parquet"))) == 2 * n
    df = compact_results(tiny_ctx.paths)
    assert df.height == n and set(df["code_version"]) == {"test-v2"}
    hist = pl.read_parquet(res / "runs_history.parquet")
    assert hist.height == n and set(hist["code_version"]) == {"test"}
    assert pl.read_parquet(res / "runs.parquet").height == n
    out = tiny_ctx.paths.reports / "lb"
    write_leaderboards(df, out)
    for f in out.glob("E2__*.csv"):
        m = pl.read_csv(f)["model"]
        assert m.is_unique().all()


def test_cap_applied_and_recorded(tiny_ctx):
    ctx = tiny_ctx
    ctx.registry = {**ctx.registry,
                    "fake_slow": replace(REGISTRY["sk_logreg_l2"], name="fake_slow",
                                         train_cap=10)}
    spec = RunSpec("E2", "adfa", "fake_slow", "F1", 100, 42, "supervised", "tabular")
    row, _ = execute_run(spec, ctx)
    assert row["status"] == "ok"
    assert row["n_train_samples"] == 10 and row["train_cap_applied"] is True


def test_skipped_memory(tiny_ctx):
    ctx = tiny_ctx
    ctx.cfg = replace(ctx.cfg, dense_limit=1)
    row, scores = execute_run(RunSpec("E2", "adfa", "pyod_knn", "F2", 100, 42,
                                      "unsupervised", "tabular"), ctx)
    assert row["status"] == "skipped_memory" and scores is None
    assert row["n_train_samples"] == 24 and row["n_features"] > 0
    assert row["train_cap_applied"] is False and row["n_threads"] == 1


def test_non_finite_scores_failed(tiny_ctx, monkeypatch):
    class NanScorer:
        def fit(self, X, y=None):
            return self

        def score(self, X):
            return np.full(X.shape[0], np.nan)

    monkeypatch.setattr(runner, "make_detector",
                        lambda spec, seed, sparse=False, batch_size=None: (NanScorer(), "none"))
    row, scores = execute_run(STIDE, tiny_ctx)
    assert row["status"] == "failed" and row["error"] == "non_finite_scores"
    assert scores is None and row["n_train_samples"] == 24


class _FakeGpu:
    def __init__(self, seed, batch_size=None):
        self.batch_size = batch_size or 16

    def fit(self, X, y=None):
        if self.batch_size > 8:
            raise torch.cuda.OutOfMemoryError("fake oom at batch > 8")
        return self

    def score(self, X):
        return np.full(X.shape[0], 0.5)


class _AlwaysOom(_FakeGpu):
    def fit(self, X, y=None):
        raise torch.cuda.OutOfMemoryError("always oom")


def _gpu_spec(name, detector_cls):
    return ModelSpec(name=name, family="hids_sequence", paradigm="unsupervised",
                     modality="sequence", inputs=frozenset({"F4"}), dense_only=False,
                     needs_scaling=False, needs_pca=False, supports_class_weight=False,
                     device="gpu", cost="fast", train_cap=None,
                     factory=lambda seed, batch_size=None: detector_cls(seed, batch_size))


def _with_gpu_registry(ctx):
    ctx.registry = {**ctx.registry, "fake_gpu": _gpu_spec("fake_gpu", _FakeGpu),
                    "fake_gpu2": _gpu_spec("fake_gpu2", _AlwaysOom)}
    return ctx


def test_gpu_oom_retry_halves_batch(tiny_ctx):
    spec = RunSpec("E2", "adfa", "fake_gpu", "F4", 100, 42, "unsupervised", "sequence")
    row, scores = execute_run(spec, _with_gpu_registry(tiny_ctx))
    assert row["status"] == "ok" and scores is not None
    assert row["batch_size_used"] == 8 and row["error"] is None


def test_gpu_double_oom_is_oom(tiny_ctx):
    spec = RunSpec("E2", "adfa", "fake_gpu2", "F4", 100, 42, "unsupervised", "sequence")
    row, scores = execute_run(spec, _with_gpu_registry(tiny_ctx))
    assert row["status"] == "oom" and scores is None
    assert "always oom" in row["error"]


def test_cache_shared_between_models(tiny_ctx_cached):
    ctx = tiny_ctx_cached
    built_flags = []
    orig = ctx.cache.get_or_build

    def recording(key, build):
        out = orig(key, build)
        built_flags.append(out[3])
        return out

    ctx.cache.get_or_build = recording
    a, _ = execute_run(IFOREST, ctx)
    b, _ = execute_run(ECOD, ctx)
    assert a["status"] == "ok" and b["status"] == "ok"
    assert built_flags == [True, False]
    assert len([p for p in ctx.cache.root.iterdir() if p.is_dir()]) == 1


def test_ok_run_has_bootstrap_ci(tiny_ctx):
    ctx = tiny_ctx
    ctx.cfg = replace(ctx.cfg, bootstrap_resamples=50)
    row, _ = execute_run(LOGREG, ctx)
    assert row["status"] == "ok"
    assert row["pr_auc_ci_low"] is not None and row["pr_auc_ci_high"] is not None
    assert row["pr_auc_ci_low"] <= row["pr_auc"] <= row["pr_auc_ci_high"]
    assert row["roc_auc_ci_low"] is not None and row["roc_auc_ci_high"] is not None


def test_batch_size_found_through_pyod_adapter():
    from hids.bench.runner import _batch_size
    from hids.models.registry import REGISTRY
    from hids.models.spec import make_detector
    det, _ = make_detector(REGISTRY["pyod_deepsvdd"], 0, batch_size=8)
    assert _batch_size(det) == 8
    det, _ = make_detector(REGISTRY["sk_logreg_l2"], 0)
    assert _batch_size(det) is None


def test_runner_reports_fa_keys(tiny_ctx_local, tiny_ctx):
    e3 = RunSpec("E3", "e3", "seq_stide", "F4", 100, 42, "unsupervised", "sequence")
    ctx = tiny_ctx_local
    ctx.cfg = replace(ctx.cfg, bootstrap_resamples=50)
    row, _ = execute_run(e3, ctx)
    assert row["status"] == "ok"
    # 2 test sessions x 1 window, each 30 min -> 2 alarms / 1.0 h
    assert row["fa_per_hour_at_fpr"] == pytest.approx(2.0)
    assert row["fa_per_hour_at_fpr_ci_low"] is not None
    assert row["fa_per_hour_at_fpr_ci_high"] is not None
    assert row["fa_per_hour_at_f1"] is not None
    e2row, _ = execute_run(STIDE, tiny_ctx)
    assert e2row["status"] == "ok"
    assert e2row["fa_per_hour_at_fpr"] is None and e2row["fa_per_hour_at_f1"] is None
    assert e2row["fa_per_hour_at_fpr_ci_low"] is None
    assert e2row["fa_per_hour_at_fpr_ci_high"] is None


def test_runner_fa_coverage_from_own_dataset_caps(tiny_ctx_local):
    """Coverage comes from the run's dataset's test-split caps; another dataset's caps
    row for the same session (L3 shares sessions across datasets) is ignored."""
    spec = RunSpec("E3", "e3", "seq_stide", "F4", 100, 42, "unsupervised", "sequence")
    ctx = tiny_ctx_local
    ctx.cfg = replace(ctx.cfg, bootstrap_resamples=50)
    ctx.caps = pl.DataFrame(
        {"dataset": ["e3", "e3", "other", "e3"], "session_id": ["s6", "s7", "s6", "s0"],
         "split": ["test", "test", "test", "train"], "pre_cap": [10, 10, 10, 10],
         "kept": [5, 5, 1, 1]})
    row, _ = execute_run(spec, ctx)
    # 2 alarms over 2 sessions x 0.5 h x coverage 0.5
    assert row["fa_per_hour_at_fpr"] == pytest.approx(4.0)
