"""Per-(trace, thread) sequence store: identity-encoded syscall codes."""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import polars as pl


@dataclass
class Seq:
    event_idx: np.ndarray  # int64
    codes: np.ndarray      # int32
    labels: np.ndarray     # int8
    ts: np.ndarray | None  # int64, None when all timestamps are null


@dataclass
class SequenceStore:
    codebook: list[str]
    seqs: dict[tuple[str, int], Seq] = field(default_factory=dict)
    trace_meta: dict[str, dict] = field(default_factory=dict)


def build_store(events: pl.LazyFrame, trace_ids: Collection[str]) -> SequenceStore:
    ids = sorted(set(trace_ids))
    lf = events.filter(pl.col("trace_id").is_in(ids))
    df = lf.select("trace_id", "tid", "event_idx", "timestamp", "syscall", "label").collect()
    codebook = sorted(df["syscall"].unique().drop_nulls().to_list())
    index = {n: i for i, n in enumerate(codebook)}
    df = df.with_columns(
        pl.col("tid").fill_null(-1).cast(pl.Int64).alias("_tid"),
        pl.col("syscall").replace_strict(index, return_dtype=pl.Int32).alias("_code"),
    ).drop("tid", "syscall").sort("trace_id", "_tid", "event_idx")

    store = SequenceStore(codebook=codebook)
    for (trace_id, tid), g in df.group_by(["trace_id", "_tid"], maintain_order=True):
        ts = g["timestamp"]
        store.seqs[(trace_id, int(tid))] = Seq(
            event_idx=g["event_idx"].to_numpy().astype(np.int64),
            codes=g["_code"].to_numpy().astype(np.int32),
            labels=g["label"].to_numpy().astype(np.int8),
            ts=None if ts.null_count() == ts.len() else ts.to_numpy().astype(np.int64),
        )
    del df
    meta = (lf.group_by("trace_id").agg(
        pl.col("source").first(), pl.col("scenario").first(), pl.col("session_id").first(),
        pl.col("attack_type").drop_nulls().first(),
        pl.col("label_source").drop_nulls().first()).collect())
    for r in meta.iter_rows(named=True):
        store.trace_meta[r.pop("trace_id")] = r
    return store
