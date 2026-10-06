"""Group ranks, rank matrix and top-k model selection over compacted runs."""
from __future__ import annotations

import polars as pl

from hids.report.leaderboard import GROUP


def _ok(runs: pl.DataFrame) -> pl.DataFrame:
    return runs.filter(pl.col("status") == "ok", pl.col("pr_auc").is_not_null())


def group_ranks(runs: pl.DataFrame) -> pl.DataFrame:
    return _ok(runs).with_columns(
        pl.col("pr_auc").rank(method="min", descending=True)
        .over(GROUP).cast(pl.Int64).alias("rank"))


def rank_matrix(runs: pl.DataFrame) -> pl.DataFrame:
    return (group_ranks(runs)
            .group_by("model", "modality", "experiment", "dataset")
            .agg(median_rank=pl.col("rank").median())
            .select("model", "modality", "experiment", "dataset", "median_rank"))


def top_k_models(runs: pl.DataFrame, experiments: list[str], k: int) -> dict[str, list[str]]:
    cells = rank_matrix(runs).filter(pl.col("experiment").is_in(list(experiments)))
    scored = (cells.group_by("model", "modality")
              .agg(score=pl.col("median_rank").median())
              .sort("score", "model"))
    out: dict[str, list[str]] = {"tabular": [], "sequence": []}
    for mod, g in scored.group_by("modality", maintain_order=True):
        if mod[0] in out:
            out[mod[0]] = g["model"].to_list()[:k]
    return out


def best_run(runs: pl.DataFrame) -> dict | None:
    """The best ok run: higher pr_auc, then smaller window_size, then feature_set name."""
    ok = _ok(runs)
    if ok.is_empty():
        return None
    return (ok.sort(["pr_auc", "window_size", "feature_set"], descending=[True, False, False])
            .row(0, named=True))


def best_config(runs: pl.DataFrame, experiment: str, model: str) -> tuple[str, int] | None:
    row = best_run(runs.filter(pl.col("experiment") == experiment, pl.col("model") == model))
    return None if row is None else (row["feature_set"], row["window_size"])
