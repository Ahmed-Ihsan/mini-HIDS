import numpy as np
import polars as pl

from hids.bench import runner
from hids.bench.provenance import RunSpec, plan_runs, run_id
from hids.bench.runner import (RESULT_KEYS, atomic_write_parquet, compact_results, execute_run,
                               run_batch)
from hids.models.registry import REGISTRY

LOGREG = RunSpec("E2", "adfa", "sk_logreg_l2", "F1", 100, 42, "supervised", "tabular")
STIDE = RunSpec("E2", "adfa", "seq_stide", "F4", 100, 42, "unsupervised", "sequence")
IFOREST = RunSpec("E2", "adfa", "pyod_iforest", "F1", 100, 42, "unsupervised", "tabular")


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

    monkeypatch.setattr(runner, "make_detector", lambda spec, seed: (Spy(), "none"))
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

    monkeypatch.setattr(runner, "make_detector", lambda spec, seed: (Spy(), "none"))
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
    def boom(spec, seed):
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
