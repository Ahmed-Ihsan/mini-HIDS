"""Per-(trace, thread) sequence store: identity-encoded syscall codes."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from hids.datasets.common import trace_event_files
from hids.paths import Paths

_HASH_CHUNK = 1 << 20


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


def _replace_target(d: Path) -> None:
    """Clear d (or a symlink pointing at a store) so os.replace can move tmp into place."""
    if d.is_symlink():
        d.unlink()
    elif d.exists():
        shutil.rmtree(d)


def save_store(store: SequenceStore, d: Path) -> str:
    """Persist a store as memory-mappable .npy arrays plus index/metadata; returns the
    content hash over the arrays, the index file and the codebook."""
    d = Path(d)
    tmp = d.parent / (d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    keys = sorted(store.seqs)
    seqs = [store.seqs[k] for k in keys]
    ts_parts, has_ts = [], []
    for s in seqs:
        ts_parts.append(s.ts if s.ts is not None else np.zeros(len(s.codes), np.int64))
        has_ts.append(s.ts is not None)
    arrays = {
        "codes": np.concatenate([s.codes for s in seqs]).astype(np.int32, copy=False)
                 if seqs else np.empty(0, np.int32),
        "labels": np.concatenate([s.labels for s in seqs]).astype(np.int8, copy=False)
                  if seqs else np.empty(0, np.int8),
        "event_idx": np.concatenate([s.event_idx for s in seqs]).astype(np.int64, copy=False)
                     if seqs else np.empty(0, np.int64),
        "ts": np.concatenate(ts_parts).astype(np.int64, copy=False)
              if seqs else np.empty(0, np.int64),
    }
    offsets = np.cumsum([0] + [len(s.codes) for s in seqs]).tolist()
    index = pl.DataFrame({
        "trace_id": [k[0] for k in keys], "tid": [k[1] for k in keys],
        "offset": offsets[:-1], "length": [offsets[i + 1] - offsets[i]
                                           for i in range(len(seqs))],
        "has_ts": has_ts,
    }, schema={"trace_id": pl.String, "tid": pl.Int64, "offset": pl.Int64,
               "length": pl.Int64, "has_ts": pl.Boolean})
    for name, arr in arrays.items():
        np.save(tmp / f"{name}.npy", arr)
    index.write_parquet(tmp / "index.parquet")
    h = hashlib.sha256()
    for name in arrays:
        h.update(arrays[name].tobytes())
    h.update((tmp / "index.parquet").read_bytes())
    h.update(json.dumps(store.codebook, sort_keys=True).encode())
    meta = {"codebook": store.codebook, "trace_meta": store.trace_meta,
            "content_hash": h.hexdigest()}
    (tmp / "meta.json").write_text(json.dumps(meta, sort_keys=True))
    _replace_target(d)
    os.replace(tmp, d)
    return meta["content_hash"]


def link_store(src: Path, dst: Path) -> None:
    """Point dst at an already-written store through a relative symlink (no copy)."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _replace_target(dst)
    os.symlink(os.path.relpath(src, dst.parent), dst)


def _stream_codebook(files: list[Path], alias: Mapping[str, str] | None) -> list[str]:
    if not files:
        return []
    expr = pl.col("syscall").replace(alias) if alias else pl.col("syscall")
    lf = pl.scan_parquet([str(f) for f in files])
    return sorted(lf.select(expr.unique().drop_nulls()).collect()["syscall"].to_list())


def write_store(paths: Paths, trace_ids: Collection[str], d: Path,
                alias: Mapping[str, str] | None = None) -> str:
    """Stream a store trace by trace straight into memory-mapped .npy files: peak memory
    is one trace. Writes the same layout, arrays and content hash as
    save_store(build_store(...)) for the same input."""
    d = Path(d)
    tmp = d.parent / (d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    ids = sorted(set(trace_ids))
    traces = pl.read_parquet(paths.traces_file).filter(pl.col("trace_id").is_in(ids))
    place = {r["trace_id"]: (r["source"], r["scenario"], r["session_id"])
             for r in traces.iter_rows(named=True)}
    files = {t: trace_event_files(paths, *place[t]) for t in ids}
    codebook = _stream_codebook([f for t in ids for f in files[t]], alias)
    encode = {n: i for i, n in enumerate(codebook)}
    total = sum(pl.scan_parquet(str(f)).select(pl.len()).collect().item()
                for t in ids for f in files[t])
    arrays = {name: np.lib.format.open_memmap(tmp / f"{name}.npy", mode="w+", dtype=dt,
                                              shape=(total,))
              for name, dt in (("codes", np.int32), ("labels", np.int8),
                               ("event_idx", np.int64), ("ts", np.int64))}
    index_rows: list[tuple] = []
    trace_meta: dict[str, dict] = {}
    pos = 0
    for tid in ids:
        df = pl.read_parquet([str(f) for f in files[tid]])
        if alias:
            df = df.with_columns(pl.col("syscall").replace(alias))
        df = (df.with_columns(
                  pl.col("tid").fill_null(-1).cast(pl.Int64).alias("_tid"),
                  pl.col("syscall").replace_strict(encode, return_dtype=pl.Int32)
                  .alias("_code"))
              .drop("tid", "syscall").sort("_tid", "event_idx"))
        at = df["attack_type"].drop_nulls()
        ls = df["label_source"].drop_nulls()
        trace_meta[tid] = {"source": place[tid][0], "scenario": place[tid][1],
                           "session_id": place[tid][2],
                           "attack_type": at[0] if at.len() else None,
                           "label_source": ls[0] if ls.len() else None}
        for (gtid,), g in df.group_by("_tid", maintain_order=True):
            n = g.height
            ts = g["timestamp"]
            has = ts.null_count() != n
            sl = slice(pos, pos + n)
            arrays["codes"][sl] = g["_code"].to_numpy()
            arrays["labels"][sl] = g["label"].to_numpy().astype(np.int8)
            arrays["event_idx"][sl] = g["event_idx"].to_numpy().astype(np.int64)
            arrays["ts"][sl] = ts.to_numpy().astype(np.int64) if has else 0
            index_rows.append((tid, int(gtid), pos, n, has))
            pos += n
        del df
    index = pl.DataFrame({
        "trace_id": [r[0] for r in index_rows], "tid": [r[1] for r in index_rows],
        "offset": [r[2] for r in index_rows], "length": [r[3] for r in index_rows],
        "has_ts": [r[4] for r in index_rows],
    }, schema={"trace_id": pl.String, "tid": pl.Int64, "offset": pl.Int64,
               "length": pl.Int64, "has_ts": pl.Boolean})
    index.write_parquet(tmp / "index.parquet")
    h = hashlib.sha256()
    for arr in arrays.values():
        arr.flush()
        for s in range(0, total, _HASH_CHUNK):
            h.update(arr[s:s + _HASH_CHUNK].tobytes())
    h.update((tmp / "index.parquet").read_bytes())
    h.update(json.dumps(codebook, sort_keys=True).encode())
    meta = {"codebook": codebook, "trace_meta": trace_meta, "content_hash": h.hexdigest()}
    (tmp / "meta.json").write_text(json.dumps(meta, sort_keys=True))
    del arrays
    _replace_target(d)
    os.replace(tmp, d)
    return meta["content_hash"]


def load_store(d: Path) -> SequenceStore:
    """Open a saved store; every Seq holds views of the memory-mapped arrays."""
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    mmap = {name: np.load(d / f"{name}.npy", mmap_mode="r")
            for name in ("codes", "labels", "event_idx", "ts")}
    index = pl.read_parquet(d / "index.parquet")
    store = SequenceStore(codebook=meta["codebook"], trace_meta=meta["trace_meta"])
    for r in index.iter_rows(named=True):
        s, e = r["offset"], r["offset"] + r["length"]
        store.seqs[(r["trace_id"], int(r["tid"]))] = Seq(
            event_idx=mmap["event_idx"][s:e], codes=mmap["codes"][s:e],
            labels=mmap["labels"][s:e], ts=mmap["ts"][s:e] if r["has_ts"] else None)
    return store


def window_ts(store: SequenceStore, windows: pl.DataFrame) -> list[np.ndarray]:
    out = []
    for t, tid, s, e, n in windows.select("trace_id", "tid", "start_pos", "end_pos",
                                          "n_events").iter_rows():
        seq = store.seqs[(t, tid)]
        if seq.ts is None:
            raise ValueError(f"window {t}|{tid}|{s} has no timestamps")
        if e > len(seq.codes) or e - s != n:
            raise ValueError(
                f"stale or corrupt window ({t}|{tid}|{s}): end_pos={e} n_events={n} but "
                f"the sequence has {len(seq.codes)} events; rerun `hids split` / `hids window`")
        out.append(seq.ts[s:e])
    return out
