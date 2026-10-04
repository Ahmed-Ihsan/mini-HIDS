"""Split-respecting windower. Windows are built per (trace_id, tid) AFTER split
assignment, so every window inherits its trace's split (SPEC 13.4)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from hids.features.store import SequenceStore
from hids.lineage import (sha256_file, splits_file, windows_file, windows_lineage_file,
                          write_lineage)
from hids.paths import Paths

_SCHEMA = {
    "window_id": pl.String, "split": pl.String, "role": pl.String,
    "dataset": pl.String, "source": pl.String, "scenario": pl.String,
    "session_id": pl.String, "trace_id": pl.String, "tid": pl.Int64,
    "start_idx": pl.Int64, "end_idx": pl.Int64, "start_ts": pl.Int64,
    "end_ts": pl.Int64, "n_events": pl.Int64, "is_partial": pl.Boolean,
    "window_size": pl.Int64, "label": pl.Int8, "attack_type": pl.String,
    "label_source": pl.String, "start_pos": pl.Int64, "end_pos": pl.Int64,
}


def window_positions(n: int, w: int, min_partial: int,
                     stride: int | None = None) -> list[tuple[int, int, bool]]:
    stride = w // 2 if stride is None else stride
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    floor = w // 4
    if n < w:
        return [(0, n, True)] if n >= max(min_partial, floor) else []
    out: list[tuple[int, int, bool]] = []
    s = 0
    while s + w <= n:
        out.append((s, s + w, False))
        s += stride
    last_end = out[-1][1]
    if n - last_end >= floor:
        out.append((n - w, n, False))
    return out


def make_windows(store: SequenceStore, splits: pl.DataFrame, w: int, cfg) -> pl.DataFrame:
    info = {r["trace_id"]: r for r in splits.iter_rows(named=True)}
    rows = []
    for (trace_id, tid) in sorted(store.seqs):
        if trace_id not in info:
            continue
        sp, meta, seq = info[trace_id], store.trace_meta[trace_id], store.seqs[(trace_id, tid)]
        for s, e, partial in window_positions(len(seq.codes), w, cfg.partial_min_events,
                                           int(w * cfg.stride_ratio)):
            label = int(seq.labels[s:e].max())
            rows.append({
                "window_id": f"{trace_id}|{tid}|{s}|{w}",
                "split": sp["split"], "role": sp["role"], "dataset": sp["dataset"],
                "source": meta["source"], "scenario": meta["scenario"],
                "session_id": meta["session_id"], "trace_id": trace_id, "tid": tid,
                "start_idx": int(seq.event_idx[s]), "end_idx": int(seq.event_idx[e - 1]),
                "start_ts": None if seq.ts is None else int(seq.ts[s]),
                "end_ts": None if seq.ts is None else int(seq.ts[e - 1]),
                "n_events": e - s, "is_partial": partial, "window_size": w,
                "label": label,
                "attack_type": meta["attack_type"] if label == 1 else None,
                "label_source": meta["label_source"], "start_pos": s, "end_pos": e,
            })
    return pl.DataFrame(rows, schema=_SCHEMA)


def cap_windows(windows: pl.DataFrame, max_per_session: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    df = windows.with_row_index("_i")
    keep = np.ones(df.height, dtype=bool)
    loc = df.filter(pl.col("source") == "local")
    groups = sorted(loc.select("session_id", "split").unique().iter_rows())
    for sid, sp in groups:
        idx = loc.filter((pl.col("session_id") == sid) & (pl.col("split") == sp))["_i"].to_numpy()
        if len(idx) > max_per_session:
            chosen = rng.choice(idx, size=max_per_session, replace=False)
            keep[np.setdiff1d(idx, chosen)] = False
    return df.filter(pl.Series(keep)).drop("_i")


def window_codes(store: SequenceStore, windows: pl.DataFrame) -> list[np.ndarray]:
    out = []
    for t, tid, s, e, n in windows.select("trace_id", "tid", "start_pos", "end_pos",
                                          "n_events").iter_rows():
        codes = store.seqs[(t, tid)].codes
        if e > len(codes) or e - s != n:
            raise ValueError(
                f"stale or corrupt window ({t}|{tid}|{s}): end_pos={e} n_events={n} but "
                f"the sequence has {len(codes)} events; rerun `hids split` / `hids window`")
        out.append(codes[s:e])
    return out


def save_windows(paths: Paths, experiment: str, w: int, df: pl.DataFrame,
                 store_hashes: dict[str, str]) -> Path:
    p = windows_file(paths, experiment, w)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(p)
    write_lineage(windows_lineage_file(paths, experiment, w), {
        "traces_hash": sha256_file(paths.traces_file),
        "splits_hash": sha256_file(splits_file(paths, experiment)),
        "store_hashes": store_hashes})
    return p


def load_windows(paths: Paths, experiment: str, w: int) -> pl.DataFrame:
    return pl.read_parquet(windows_file(paths, experiment, w))
