"""Non-syscall filtering and vectorised entry/exit merging for sysdig-style traces."""

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class MergeStats:
    merged_pairs: int
    unmatched_entries: int
    unmatched_exits: int


def filter_non_syscall(raw: pl.DataFrame, drop: frozenset[str]) -> tuple[pl.DataFrame, int]:
    """Drop rows whose syscall is a non-syscall event. Returns (kept, n_dropped)."""
    kept = raw.filter(~pl.col("syscall").is_in(list(drop)))
    return kept, raw.height - kept.height


def merge_entry_exit(raw: pl.DataFrame) -> tuple[pl.DataFrame, MergeStats]:
    """Merge adjacent (per-tid) entry '>' / exit '<' rows of the same syscall.

    A pair becomes one row (entry timestamp, exit ret). Unpaired rows are kept as-is.
    Output keeps the original row order of the kept row and has no `dir` column.
    """
    out_cols = [c for c in raw.columns if c != "dir"]
    if raw.height == 0:
        return raw.select(out_cols), MergeStats(0, 0, 0)

    is_entry = pl.col("dir") == ">"
    is_exit = pl.col("dir") == "<"
    df = raw.with_row_index("_pos").with_columns(
        _nd=pl.col("dir").shift(-1).over("tid"),
        _ns=pl.col("syscall").shift(-1).over("tid"),
        _nr=pl.col("ret").shift(-1).over("tid"),
        _pd=pl.col("dir").shift(1).over("tid"),
        _ps=pl.col("syscall").shift(1).over("tid"),
    )
    paired = (is_entry & (pl.col("_nd") == "<") & (pl.col("_ns") == pl.col("syscall"))).fill_null(False)
    consumed = (is_exit & (pl.col("_pd") == ">") & (pl.col("_ps") == pl.col("syscall"))).fill_null(False)
    df = df.with_columns(_paired=paired, _consumed=consumed)

    n_pairs = int(df["_paired"].sum())
    n_consumed = int(df["_consumed"].sum())
    n_entries = int(df.select(is_entry.sum()).item())
    n_exits = int(df.select(is_exit.sum()).item())

    out = (
        df.filter(~pl.col("_consumed"))
        .with_columns(ret=pl.when(pl.col("_paired")).then(pl.col("_nr")).otherwise(pl.col("ret")))
        .sort("_pos")
        .select(out_cols)
    )
    return out, MergeStats(n_pairs, n_entries - n_pairs, n_exits - n_consumed)
