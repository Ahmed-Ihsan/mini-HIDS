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
    df = (events.filter(pl.col("trace_id").is_in(ids))
          .select("trace_id", "tid", "event_idx", "timestamp", "syscall", "label",
                  "source", "scenario", "session_id", "attack_type", "label_source")
          .collect())
    codebook = sorted(df["syscall"].unique().drop_nulls().to_list())
    index = {n: i for i, n in enumerate(codebook)}
    df = df.with_columns(
        pl.col("tid").fill_null(-1).cast(pl.Int64).alias("_tid"),
        pl.col("syscall").replace_strict(index, return_dtype=pl.Int32).alias("_code"),
    ).sort("trace_id", "_tid", "event_idx")

    store = SequenceStore(codebook=codebook)
    for (tid_key, tid), g in df.group_by(["trace_id", "_tid"], maintain_order=True):
        ts = g["timestamp"]
        store.seqs[(tid_key, int(tid))] = Seq(
            event_idx=g["event_idx"].to_numpy().astype(np.int64),
            codes=g["_code"].to_numpy().astype(np.int32),
            labels=g["label"].to_numpy().astype(np.int8),
            ts=None if ts.null_count() == ts.len() else ts.to_numpy().astype(np.int64),
        )
    for (trace_id,), g in df.group_by(["trace_id"], maintain_order=True):
        at = g["attack_type"].drop_nulls()
        ls = g["label_source"].drop_nulls()
        store.trace_meta[trace_id] = {
            "source": g["source"][0], "scenario": g["scenario"][0],
            "session_id": g["session_id"][0],
            "attack_type": at[0] if at.len() else None,
            "label_source": ls[0] if ls.len() else None,
        }
    return store
