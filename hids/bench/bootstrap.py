"""Grouped bootstrap confidence intervals (SPEC §10.3)."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl

_LOCAL_BLOCK_NS = 600_000_000_000  # 10 minutes


def bootstrap_groups(test: pl.DataFrame) -> np.ndarray:
    """Group key per test window: trace_id; for local sessions session_id|10-min block."""
    return test.select(
        pl.when(pl.col("source") == "local")
        .then(pl.col("session_id") + "|"
              + (pl.col("start_ts") // _LOCAL_BLOCK_NS).cast(pl.String))
        .otherwise(pl.col("trace_id")).alias("group"))["group"].to_numpy()


def grouped_bootstrap(scores, labels, groups, metrics: dict[str, Callable[[np.ndarray, np.ndarray], float | None]],
                      n: int, seed: int) -> dict[str, tuple[float | None, float | None]]:
    """Resample groups with replacement n times; per metric the 2.5/97.5 percentiles over
    resamples with a computable value; (None, None) with fewer than 2 valid resamples."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    idx_by_group = [np.flatnonzero(inv == k) for k in range(uniq.size)]
    picks = np.random.default_rng(seed).integers(0, uniq.size, size=(n, uniq.size))
    values: dict[str, list[float]] = {name: [] for name in metrics}
    for row in picks:
        idx = np.concatenate([idx_by_group[k] for k in row])
        s, y = scores[idx], labels[idx]
        for name, fn in metrics.items():
            v = fn(s, y)
            if v is not None:
                values[name].append(v)
    out: dict[str, tuple[float | None, float | None]] = {}
    for name, vals in values.items():
        if len(vals) < 2:
            out[name] = (None, None)
        else:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[name] = (float(lo), float(hi))
    return out
