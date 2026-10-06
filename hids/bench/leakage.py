"""Leakage checks over compacted results (ADR-0011, SPEC section 9.2).

L2 matches every ok E3 run to its E3C control rerun (same dataset, model, feature
set, window size, seed); the control ROC-AUC becomes the host-leak score.
"""
from __future__ import annotations

import polars as pl

from hids.config import Config

_L2_KEY = ["dataset", "model", "feature_set", "window_size", "seed"]


def l2_table(runs: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """One row per ok E3 run with its control ROC-AUC and the leak flag: true when
    the score exceeds the absolute bound, comes within the margin of the real
    ROC-AUC, or cannot be verified (control failed, or E3 ROC-AUC unknown)."""
    e3 = runs.filter((pl.col("experiment") == "E3") & (pl.col("status") == "ok"))
    e3c = (runs.filter((pl.col("experiment") == "E3C") & (pl.col("status") == "ok"))
           .select(_L2_KEY + [pl.col("roc_auc").alias("host_leak_score")]))
    m = e3.drop("host_leak_score", "leak_flag").join(e3c, on=_L2_KEY, how="left")
    flagged = ((pl.col("host_leak_score") > cfg.leak_flag_abs)
               | (pl.col("host_leak_score") >= pl.col("roc_auc") - cfg.leak_flag_margin))
    return m.select(
        pl.col("run_id"), pl.col("model"), pl.col("feature_set"), pl.col("window_size"),
        pl.col("roc_auc"), pl.col("host_leak_score"),
        pl.when(pl.col("host_leak_score").is_null() | pl.col("roc_auc").is_null())
        .then(pl.lit(True, dtype=pl.Boolean)).otherwise(flagged).alias("leak_flag"))
