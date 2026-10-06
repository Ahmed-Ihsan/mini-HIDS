"""Grouped bootstrap confidence intervals."""
import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from hids.bench.bootstrap import bootstrap_groups, bootstrap_ratio, grouped_bootstrap


def _roc_or_none(s, y):
    if not ((y == 1).any() and (y == 0).any()):
        return None
    return float(roc_auc_score(y, s))


def _ap_or_none(s, y):
    if not ((y == 1).any() and (y == 0).any()):
        return None
    return float(average_precision_score(y, s))


def test_bootstrap_resamples_groups_not_windows():
    # 2 groups: group A all positives scored high, group B all negatives low; any resample
    # with both groups -> AUC 1 (group resampling never mixes their windows)
    s = np.array([0.9, 0.95, 0.1, 0.05])
    y = np.array([1, 1, 0, 0])
    g = np.array(["A", "A", "B", "B"])
    lo, hi = grouped_bootstrap(s, y, g, {"roc": _roc_or_none}, 200, 0)["roc"]
    assert lo == hi == 1.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(7)
    y = (rng.random(400) < 0.3).astype(int)
    s = np.where(y == 1, 0.8, 0.2) + rng.normal(0, 0.1, 400)
    g = np.repeat(np.arange(40), 10)
    ap = float(average_precision_score(y, s))
    lo, hi = grouped_bootstrap(s, y, g, {"pr": _ap_or_none}, 200, 0)["pr"]
    assert lo is not None and hi is not None and lo <= ap <= hi and lo < hi


def test_bootstrap_seeded():
    rng = np.random.default_rng(3)
    y = (rng.random(120) < 0.4).astype(int)
    s = rng.random(120)
    g = np.repeat(np.arange(12), 10)
    a = grouped_bootstrap(s, y, g, {"pr": _ap_or_none, "roc": _roc_or_none}, 50, 123)
    b = grouped_bootstrap(s, y, g, {"pr": _ap_or_none, "roc": _roc_or_none}, 50, 123)
    assert a == b


def test_bootstrap_all_none_metrics_give_none_ci():
    s = np.array([0.9, 0.1])
    y = np.array([0, 0])
    g = np.array(["A", "B"])  # every resample is single-class -> no valid values
    assert grouped_bootstrap(s, y, g, {"pr": _ap_or_none}, 10, 0)["pr"] == (None, None)


def test_bootstrap_groups_local_blocks():
    test = pl.DataFrame({
        "trace_id": ["lidds:S1:a", "local:loc:s1", "local:loc:s1", "local:loc:s2"],
        "source": ["lidds", "local", "local", "local"],
        "session_id": ["x", "s1", "s1", "s1"],
        "start_ts": [0, 5_999_000_000_000, 600_100_000_000_000, 1_200_000_000_000],
    })
    g = bootstrap_groups(test)
    assert g.tolist() == ["lidds:S1:a", "s1|9", "s1|1000", "s1|2"]


def test_bootstrap_ratio_brackets_point():
    num = np.array([3.0, 0.0])
    den = np.array([0.5, 0.5])
    point = num.sum() / den.sum()
    lo, hi = bootstrap_ratio(num, den, 500, 0)
    assert lo <= point <= hi and lo < hi
    lo2, hi2 = bootstrap_ratio(np.array([3.0, 3.0]), den, 500, 0)
    assert lo2 == pytest.approx(6.0) and hi2 == pytest.approx(6.0)
    assert bootstrap_ratio(np.array([1.0, 1.0]), np.array([0.0, 0.0]), 50, 0) == (None, None)
