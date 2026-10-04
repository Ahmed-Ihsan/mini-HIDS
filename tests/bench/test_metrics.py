import numpy as np
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, matthews_corrcoef, roc_auc_score)

from hids.bench.metrics import evaluate_scores, recording_rates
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
