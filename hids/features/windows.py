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


def window_positions_array(n: int, w: int, min_partial: int,
                           stride: int | None = None,
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Window boundaries as (starts, ends, partial) int64/bool arrays (no per-window
    Python objects)."""
    stride = w // 2 if stride is None else stride
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    floor = w // 4
    if n < w:
        if n >= max(min_partial, floor):
            return (np.array([0], np.int64), np.array([n], np.int64),
                    np.array([True]))
        empty: np.ndarray = np.empty(0, np.int64)
        return empty, empty, np.empty(0, bool)
    starts = np.arange(0, n - w + 1, stride, dtype=np.int64)
    ends = starts + w
    if n - int(ends[-1]) >= floor:
        starts = np.append(starts, n - w)
        ends = np.append(ends, n)
    return starts, ends, np.zeros(len(starts), bool)


def window_positions(n: int, w: int, min_partial: int,
                     stride: int | None = None) -> list[tuple[int, int, bool]]:
    starts, ends, partial = window_positions_array(n, w, min_partial, stride)
    return list(zip(starts.tolist(), ends.tolist(), partial.tolist()))


def make_windows(store: SequenceStore, splits: pl.DataFrame, w: int, cfg) -> pl.DataFrame:
    info = {r["trace_id"]: r for r in splits.iter_rows(named=True)}
    frames: list[pl.DataFrame] = []
    for (trace_id, tid) in sorted(store.seqs):
        if trace_id not in info:
            continue
        sp, meta, seq = info[trace_id], store.trace_meta[trace_id], store.seqs[(trace_id, tid)]
        starts, ends, partial = window_positions_array(
            len(seq.codes), w, cfg.partial_min_events, int(w * cfg.stride_ratio))
        if not len(starts):
            continue
        csum = np.concatenate(([0], np.cumsum(seq.labels, dtype=np.int64)))
        variable = {
            "start_pos": starts, "end_pos": ends, "is_partial": partial,
            "start_idx": seq.event_idx[starts], "end_idx": seq.event_idx[ends - 1],
            "label": ((csum[ends] - csum[starts]) > 0).astype(np.int8),
            "n_events": ends - starts,
        }
        if seq.ts is not None:
            variable["start_ts"] = seq.ts[starts]
            variable["end_ts"] = seq.ts[ends - 1]
        exprs = [
            pl.concat_str([pl.lit(f"{trace_id}|{tid}|"),
                           pl.col("start_pos").cast(pl.String),
                           pl.lit(f"|{w}")]).alias("window_id"),
            pl.lit(sp["split"], dtype=pl.String).alias("split"),
            pl.lit(sp["role"], dtype=pl.String).alias("role"),
            pl.lit(sp["dataset"], dtype=pl.String).alias("dataset"),
            pl.lit(meta["source"], dtype=pl.String).alias("source"),
            pl.lit(meta["scenario"], dtype=pl.String).alias("scenario"),
            pl.lit(meta["session_id"], dtype=pl.String).alias("session_id"),
            pl.lit(trace_id, dtype=pl.String).alias("trace_id"),
            pl.lit(tid, dtype=pl.Int64).alias("tid"),
            pl.lit(w, dtype=pl.Int64).alias("window_size"),
            pl.when(pl.col("label") == 1).then(pl.lit(meta["attack_type"], dtype=pl.String))
            .otherwise(pl.lit(None, dtype=pl.String)).alias("attack_type"),
            pl.lit(meta["label_source"], dtype=pl.String).alias("label_source"),
        ]
        if seq.ts is None:
            exprs += [pl.lit(None, dtype=pl.Int64).alias("start_ts"),
                      pl.lit(None, dtype=pl.Int64).alias("end_ts")]
        frames.append(pl.DataFrame(variable).with_columns(exprs).select(list(_SCHEMA)))
    if not frames:
        return pl.DataFrame(schema=_SCHEMA)
    return pl.concat(frames, how="vertical")


def relabel_control(windows: pl.DataFrame) -> pl.DataFrame:
    """Control rerun (L2): windows whose trace stands in as the attack class (LID-DS
    control-pool normals in the E3C split) get label 1 with a control label source."""
    attack = pl.col("role") == "attack"
    return windows.with_columns(
        pl.when(attack).then(pl.lit(1, dtype=pl.Int8)).otherwise(pl.col("label"))
        .alias("label"),
        pl.when(attack).then(pl.lit("control", dtype=pl.String))
        .otherwise(pl.col("attack_type")).alias("attack_type"),
        pl.when(attack).then(pl.lit("control", dtype=pl.String))
        .otherwise(pl.col("label_source")).alias("label_source"))


def cap_windows(windows: pl.DataFrame, max_per_session: int,
                seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Downsample local windows to max_per_session per (dataset, session_id, split);
    returns the kept rows (input order) plus one caps row per local (dataset,
    session_id, split) with the pre-cap and kept counts. Capping per dataset keeps
    experiments whose datasets share sessions (L3) independent of each other."""
    rng = np.random.default_rng(seed)
    df = windows.with_row_index("_i")
    keep = np.ones(df.height, dtype=bool)
    loc = df.filter(pl.col("source") == "local")
    groups = sorted(loc.select("dataset", "session_id", "split").unique().iter_rows())
    caps = []
    for ds, sid, sp in groups:
        idx = loc.filter((pl.col("dataset") == ds) & (pl.col("session_id") == sid)
                         & (pl.col("split") == sp))["_i"].to_numpy()
        kept = len(idx)
        if kept > max_per_session:
            chosen = rng.choice(idx, size=max_per_session, replace=False)
            keep[np.setdiff1d(idx, chosen)] = False
            kept = max_per_session
        caps.append({"dataset": ds, "session_id": sid, "split": sp, "pre_cap": len(idx),
                     "kept": kept})
    return (df.filter(pl.Series(keep)).drop("_i"),
            pl.DataFrame(caps, schema={"dataset": pl.String, "session_id": pl.String,
                                       "split": pl.String,
                                       "pre_cap": pl.Int64, "kept": pl.Int64}))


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


def load_windows(paths: Paths, experiment: str, w: int,
                 dataset: str | None = None) -> pl.DataFrame:
    lf = pl.scan_parquet(windows_file(paths, experiment, w))
    if dataset is not None:
        lf = lf.filter(pl.col("dataset") == dataset)
    return lf.collect()
