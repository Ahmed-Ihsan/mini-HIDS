import numpy as np
import polars as pl
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, matthews_corrcoef, roc_auc_score)

from hids.bench.metrics import (evaluate_scores, false_alarms_per_hour, merge_alarms,
                                pr_auc_fast, recording_rates, time_to_detect, roc_auc_fast)
from hids.bench.thresholds import threshold_f1, threshold_fpr


def test_threshold_fpr():
    assert threshold_fpr(np.arange(100.0), 0.99) == pytest.approx(98.01)


def test_threshold_f1():
    t = threshold_f1(np.array([.1,.4,.35,.8]), np.array([0,0,1,1]))
    assert t == pytest.approx(0.35) and type(t) is float
    assert threshold_f1(np.array([.1,.2]), np.array([0,0])) is None


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1); s = rng.random(200); y = (rng.random(200) < .2).astype(int)
    m = evaluate_scores(s, y, 0.5)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, s)) and m["roc_auc"] == pytest.approx(roc_auc_score(y, s))
    assert m["tpr"] == pytest.approx(((s >= .5) & (y == 1)).sum() / y.sum())
    assert all(type(v) in (int, float, bool) for v in m.values() if v is not None)
    assert all(type(m[k]) is int for k in ("tp", "fp", "tn", "fn"))


def test_single_class_metrics_are_none():
    m = evaluate_scores(np.array([.1, .2]), np.array([0, 0]), 0.15)
    assert m["pr_auc"] is None and m["roc_auc"] is None and m["tpr"] is None and m["fpr"] == 0.5
    assert m["precision"] == 0.0 and m["f1"] is None


def test_degenerate_and_no_thr():
    m = evaluate_scores(np.ones(4), np.array([0, 1, 0, 1]), None)
    assert m["degenerate"] is True and "tpr" not in m


def test_confusion_matrix_metrics_match_sklearn():
    s = np.array([.9, .8, .7, .6, .4, .3, .2, .1])
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    m = evaluate_scores(s, y, 0.5)          # flagged: first 4 windows
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (3, 1, 3, 1)
    assert all(type(m[k]) is int for k in ("tp", "fp", "tn", "fn"))
    assert m["tpr"] == pytest.approx(3 / 4) and m["fpr"] == pytest.approx(1 / 4)
    assert m["specificity"] == pytest.approx(3 / 4)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, s >= .5))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, s >= .5))
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, s >= .5))


def test_confusion_matrix_none_cases():
    m = evaluate_scores(np.array([.1, .2]), np.array([0, 0]), 0.15)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (0, 1, 1, 0)
    assert m["specificity"] == 0.5 and m["accuracy"] == 0.5
    assert m["balanced_accuracy"] is None and m["mcc"] is None
    m2 = evaluate_scores(np.array([.9, .8]), np.array([1, 1]), 0.5)
    assert m2["specificity"] is None and m2["mcc"] is None
    assert m2["balanced_accuracy"] is None and m2["accuracy"] == 1.0


def test_recording_rates():
    scores = [0.9, 0.1, 0.1, 0.9, 0.1, 0.9, 0.1, 0.1, 0.9]
    labels = [1, 0, 1, 0, 0, 0, 0, 0, 0]
    trace = ["attack_a", "attack_a", "attack_b", "attack_b",
             "norm_a", "norm_a", "norm_b", "norm_b", "loc_a"]
    roles = ["attack"] * 4 + ["normal"] * 5
    sources = ["lidds"] * 4 + ["adfa"] * 4 + ["local"]
    r = recording_rates(scores, labels, trace, roles, sources, 0.5)
    # attack_a has a flagged label-1 window; attack_b's only flagged window is label 0
    assert r["detection_rate"] == pytest.approx(1 / 2) and type(r["detection_rate"]) is float
    # norm_a flagged; loc_a ignored (source == local)
    assert r["false_alarm_rec_rate"] == pytest.approx(1 / 2)
    assert type(r["false_alarm_rec_rate"]) is float


def test_recording_rates_none_denominators():
    r = recording_rates([0.9], [0], ["n0"], ["normal"], ["local"], 0.5)
    assert r["detection_rate"] is None and r["false_alarm_rec_rate"] is None


def test_fast_auc_matches_sklearn():
    rng = np.random.default_rng(5)
    for _ in range(50):
        n = int(rng.integers(2, 80))
        y = (rng.random(n) < 0.4).astype(int)
        if y.sum() in (0, n):
            continue
        s = np.round(rng.random(n), 1)  # tie-heavy
        assert roc_auc_fast(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
        assert pr_auc_fast(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    s = np.full(10, 0.5)
    y = np.r_[np.ones(3), np.zeros(7)].astype(int)
    assert roc_auc_fast(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert pr_auc_fast(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_ttd_hand_computed():
    # one attack trace, exploit at ts=10 s / idx=50; flagged label-1 windows end at
    # 12 s/idx 80 and 15 s/idx 99 -> first by end_idx gives 2.0 s, 30 calls
    test = pl.DataFrame({
        "trace_id": ["lidds:S1:x"] * 4, "role": ["attack"] * 4,
        "label": [1, 0, 1, 1],
        "end_ts": [11_000_000_000, 13_000_000_000, 12_000_000_000, 15_000_000_000],
        "end_idx": [55, 70, 80, 99]})
    scores = [0.3, 0.9, 0.8, 0.7]     # flagged: label-0 idx 70 (ignored), label-1 idx 80, 99
    traces = pl.DataFrame({"trace_id": ["lidds:S1:x"], "exploit_start_ts": [10_000_000_000],
                           "exploit_start_idx": [50]})
    d = time_to_detect(test, scores, 0.5, traces)
    assert set(d) == {"ttd_s_median", "ttd_s_p90", "ttd_calls_median", "ttd_calls_p90"}
    assert d["ttd_s_median"] == pytest.approx(2.0) and d["ttd_s_p90"] == pytest.approx(2.0)
    assert d["ttd_calls_median"] == 30.0 and d["ttd_calls_p90"] == 30.0


def test_ttd_null_for_adfa():
    test = pl.DataFrame({"trace_id": ["adfa:attack:00"], "role": ["attack"], "label": [1],
                         "end_ts": [12_000_000_000], "end_idx": [80]},
                        schema={"trace_id": pl.String, "role": pl.String, "label": pl.Int64,
                                "end_ts": pl.Int64, "end_idx": pl.Int64})
    traces = pl.DataFrame({"trace_id": ["adfa:attack:00"], "exploit_start_ts": [None],
                           "exploit_start_idx": [None]},
                          schema={"trace_id": pl.String, "exploit_start_ts": pl.Int64,
                                  "exploit_start_idx": pl.Int64})
    d = time_to_detect(test, [0.9], 0.5, traces)
    assert all(v is None for v in d.values())


def _win(trace_id, tid, s, e, ts, source="local", label=0):
    return dict(trace_id=trace_id, tid=tid, start_pos=s, end_pos=e, start_ts=ts,
                source=source, label=label)


def test_merge_alarms():
    flagged = pl.DataFrame(
        [_win("t1", 1, 400, 500, 400), _win("t2", 2, 0, 100, 0), _win("t1", 1, 50, 150, 50),
         _win("t1", 1, 150, 250, 150), _win("t1", 1, 0, 100, 0), _win("t2", 2, 400, 500, 400),
         _win("t2", 2, 50, 150, 50), _win("t2", 2, 150, 250, 150)])
    out = merge_alarms(flagged)
    assert out.columns == ["trace_id", "start_ts"]
    assert out.height == 4
    for t in ("t1", "t2"):
        first = out.filter(pl.col("trace_id") == t).sort("start_ts")["start_ts"].to_list()
        assert first == [0, 400]


def _sessions(rows):
    return pl.DataFrame(rows, schema={"trace_id": pl.String, "start_ts": pl.Int64,
                                      "duration_s": pl.Float64, "coverage": pl.Float64},
                        orient="row")


def test_fa_per_hour_basic():
    test = pl.DataFrame([_win("t", 1, 0, 10, 0), _win("t", 1, 20, 30, 20),
                         _win("t", 1, 40, 50, 40)])
    fa = false_alarms_per_hour(test, [1.0, 1.0, 1.0], 0.5,
                               _sessions([("t", 0, 1800.0, 1.0)]), 100, 0)
    assert fa["fa_per_hour"] == pytest.approx(6.0)
    assert fa["ci_low"] <= 6.0 <= fa["ci_high"]


def test_fa_per_hour_scales_hours_by_cap_coverage():
    test = pl.DataFrame([_win("t", 1, 0, 10, 0), _win("t", 1, 20, 30, 20),
                         _win("t", 1, 40, 50, 40)])
    fa = false_alarms_per_hour(test, [1.0, 1.0, 1.0], 0.5,
                               _sessions([("t", 0, 1800.0, 0.1)]), 100, 0)
    assert fa["fa_per_hour"] == pytest.approx(60.0)


def test_fa_per_hour_ignores_non_local_and_attack_windows():
    test = pl.DataFrame([
        _win("t", 1, 0, 10, 0),
        _win("l", 1, 0, 10, 0, source="lidds"),
        _win("t", 1, 100, 110, 100, label=1),
        _win("t", 1, 200, 210, 200)])
    fa = false_alarms_per_hour(test, [1.0, 1.0, 1.0, 0.0], 0.5,
                               _sessions([("t", 0, 1800.0, 1.0)]), 100, 0)
    assert fa["fa_per_hour"] == pytest.approx(2.0)


def test_fa_per_hour_none_without_local():
    test = pl.DataFrame([_win("l", 1, 0, 10, 0, source="lidds")])
    fa = false_alarms_per_hour(test, [1.0], 0.5, _sessions([]), 10, 0)
    assert fa == {"fa_per_hour": None, "ci_low": None, "ci_high": None}


def test_fa_per_hour_ci_independent_of_row_order():
    """The CI resamples blocks by position, so block order must be canonical."""
    blk = 600_000_000_000
    wins = [_win(t, 1, i * 10, i * 10 + 10, i * blk) for t in ("a", "b", "c") for i in range(3)]
    scores = [1.0 if i % 2 else 0.0 for i in range(len(wins))]
    sess = _sessions([(t, 0, 1800.0, 1.0) for t in ("a", "b", "c")])
    ref = false_alarms_per_hour(pl.DataFrame(wins), scores, 0.5, sess, 200, 3)
    rng = np.random.default_rng(0)
    for _ in range(5):
        perm = rng.permutation(len(wins))
        got = false_alarms_per_hour(pl.DataFrame([wins[i] for i in perm]),
                                    [scores[i] for i in perm], 0.5,
                                    sess.sample(fraction=1.0, shuffle=True, seed=int(perm[0])),
                                    200, 3)
        assert got == ref
