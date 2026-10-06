"""Per dataset x modality leaderboards from the compacted run table."""
from __future__ import annotations

from pathlib import Path

import polars as pl

GROUP = ["experiment", "dataset", "modality", "window_size", "feature_set"]


def write_leaderboards(runs: pl.DataFrame, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    ok = runs.filter(pl.col("status") == "ok")
    for key, g in ok.group_by(GROUP, maintain_order=True):
        exp, ds, mod, w, fs = key
        name = f"{exp}__{str(ds).replace('/', '_')}__{mod}__w{w}__{fs}.csv"
        path = out_dir / name
        g = g.sort("pr_auc", descending=True, nulls_last=True)
        best_low = g["pr_auc_ci_low"][0]
        tied = [True] + [h is not None and best_low is not None and h >= best_low
                         for h in g["pr_auc_ci_high"].to_list()[1:]]
        if "leak_flag" in g.columns:
            g = g.with_columns(leak_marker=pl.when(pl.col("leak_flag"))
                               .then(pl.lit("⚠")).otherwise(pl.lit("")))
        (g.with_columns(tied_with_best=pl.Series(tied, dtype=pl.Boolean))
          .write_csv(path))
        written.append(path)
    summary = (runs.group_by("experiment", "status").agg(count=pl.len())
               .sort("experiment", "status"))
    path = out_dir / "status_summary.csv"
    summary.write_csv(path)
    written.append(path)
    return written
