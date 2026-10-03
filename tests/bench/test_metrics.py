import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from hids.bench.metrics import evaluate_scores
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
    assert all(type(v) in (float, bool) for v in m.values() if v is not None)


def test_single_class_metrics_are_none():
    m = evaluate_scores(np.array([.1, .2]), np.array([0, 0]), 0.15)
    assert m["pr_auc"] is None and m["roc_auc"] is None and m["tpr"] is None and m["fpr"] == 0.5
    assert m["precision"] == 0.0 and m["f1"] is None


def test_degenerate_and_no_thr():
    m = evaluate_scores(np.ones(4), np.array([0, 1, 0, 1]), None)
    assert m["degenerate"] is True and "tpr" not in m
