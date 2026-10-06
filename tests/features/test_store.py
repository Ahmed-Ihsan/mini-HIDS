import json
import os

import numpy as np
import polars as pl
import pytest

from hids.config import load_alias_map
from hids.datasets.common import EVENT_SCHEMA, write_trace_events
from hids.features.store import (build_store, link_store, load_store, save_store,
                                 window_ts, write_store)
from hids.paths import Paths


def events(rows):
    return pl.DataFrame(rows, schema=EVENT_SCHEMA, orient="row").lazy()


def ev(trace, src, tid, idx, sc, ts=None, label=0, at=None, ls="assumed_normal_local"):
    d = dict.fromkeys(EVENT_SCHEMA)
    d.update(source=src, scenario="s", session_id=trace + "_sess", trace_id=trace,
             event_idx=idx, timestamp=ts, tid=tid, syscall=sc, label=label,
             attack_type=at, label_source=ls)
    return tuple(d[c] for c in EVENT_SCHEMA)


def persist(paths, rows):
    """Write the fixture events to the on-disk layout plus a matching traces.parquet."""
    paths.processed.mkdir(parents=True, exist_ok=True)
    df = events(rows).collect()
    df.select("trace_id", "source", "scenario", "session_id").unique().sort(
        "trace_id").write_parquet(paths.traces_file)
    for key, g in df.group_by(["source", "scenario", "session_id"], maintain_order=True):
        write_trace_events(paths, g)
    return df["trace_id"].unique().sort().to_list()


def test_store_groups_by_thread_and_null_tid():
    rows = [ev("A", "lidds", 1, 2, "read", 20), ev("A", "lidds", 2, 0, "open", 5),
            ev("A", "lidds", 1, 0, "write", 10), ev("A", "lidds", 1, 1, "close", 15),
            ev("B", "adfa", None, 0, "execve"), ev("B", "adfa", None, 1, "read"),
            ev("C", "adfa", None, 0, "ignored")]
    s = build_store(events(rows), {"A", "B"})
    assert set(s.seqs) == {("A", 1), ("A", 2), ("B", -1)}
    assert [s.codebook[c] for c in s.seqs[("A", 1)].codes] == ["write", "close", "read"]
    assert s.seqs[("A", 1)].event_idx.tolist() == [0, 1, 2]
    assert s.seqs[("A", 1)].ts.tolist() == [10, 15, 20]
    assert s.seqs[("B", -1)].ts is None
    assert s.codebook == sorted(s.codebook) == ["close", "execve", "open", "read", "write"]
    assert s.seqs[("A", 1)].codes.dtype == np.int32
    assert s.seqs[("A", 1)].labels.dtype == np.int8
    assert set(s.trace_meta) == {"A", "B"}


def test_trace_meta():
    rows = [ev("A", "lidds", 1, 0, "read", 1, 0, None, "dataset_trace"),
            ev("A", "lidds", 1, 1, "read", 2, 1, "exploit", "dataset_trace")]
    m = build_store(events(rows), ["A"]).trace_meta["A"]
    assert m == {"source": "lidds", "scenario": "s", "session_id": "A_sess",
                 "attack_type": "exploit", "label_source": "dataset_trace"}


def test_store_roundtrip_mmap(tmp_path, small_store):
    h = save_store(small_store, tmp_path / "s")
    back = load_store(tmp_path / "s")
    assert back.codebook == small_store.codebook and back.trace_meta == small_store.trace_meta
    for k, s in small_store.seqs.items():
        b = back.seqs[k]
        assert np.array_equal(b.codes, s.codes) and np.array_equal(b.labels, s.labels)
        assert np.array_equal(b.event_idx, s.event_idx)
        assert (b.ts is None) == (s.ts is None)
        if s.ts is not None:
            assert np.array_equal(b.ts, s.ts)
        assert isinstance(b.codes, np.memmap)  # slices of a memmap stay memmaps (no copy)
    assert h == json.loads((tmp_path / "s/meta.json").read_text())["content_hash"]


def test_save_store_replaces_atomically(tmp_path, small_store):
    h1 = save_store(small_store, tmp_path / "s")
    h2 = save_store(small_store, tmp_path / "s")  # second save over the existing dir
    assert h1 == h2 == json.loads((tmp_path / "s/meta.json").read_text())["content_hash"]
    assert set(load_store(tmp_path / "s").seqs) == set(small_store.seqs)
    assert not list(tmp_path.glob("*.tmp"))


def test_window_ts_slices_and_rejects_missing(small_store):
    w = pl.DataFrame({"trace_id": ["T1", "T3"], "tid": [1, 1],
                      "start_pos": [2, 0], "end_pos": [5, 4], "n_events": [3, 4]})
    ts = window_ts(small_store, w)
    assert np.array_equal(ts[0], small_store.seqs[("T1", 1)].ts[2:5])
    assert np.array_equal(ts[1], small_store.seqs[("T3", 1)].ts[0:4])
    assert np.shares_memory(ts[0], small_store.seqs[("T1", 1)].ts)
    no_ts = pl.DataFrame({"trace_id": ["T2"], "tid": [-1],
                          "start_pos": [1], "end_pos": [3], "n_events": [2]})
    with pytest.raises(ValueError, match="has no timestamps"):
        window_ts(small_store, no_ts)


def test_write_store_matches_build_save(tmp_path):
    p = Paths(tmp_path)
    rows = [ev("A", "lidds", 1, 2, "read", 20), ev("A", "lidds", 2, 0, "open", 5),
            ev("A", "lidds", 1, 0, "write", 10), ev("A", "lidds", 1, 1, "close", 15),
            ev("B", "adfa", None, 0, "execve"), ev("B", "adfa", None, 1, "read"),
            ev("B", "adfa", None, 2, "execve", label=1, at="adduser", ls="dataset_trace")]
    ids = persist(p, rows)
    ref = tmp_path / "ref"
    h_ref = save_store(build_store(events(rows), ids), ref)
    h_new = write_store(p, ids, tmp_path / "new")
    assert h_new == h_ref
    assert h_new == json.loads((tmp_path / "new/meta.json").read_text())["content_hash"]
    a, b = load_store(ref), load_store(tmp_path / "new")
    assert a.codebook == b.codebook and a.trace_meta == b.trace_meta
    assert set(a.seqs) == set(b.seqs)
    for k in a.seqs:
        x, y = a.seqs[k], b.seqs[k]
        assert np.array_equal(x.codes, y.codes) and np.array_equal(x.labels, y.labels)
        assert np.array_equal(x.event_idx, y.event_idx)
        assert (x.ts is None) == (y.ts is None)
        if x.ts is not None:
            assert np.array_equal(x.ts, y.ts)


def test_write_store_applies_alias(tmp_path):
    p = Paths(tmp_path)
    rows = [ev("A", "lidds", 1, 0, "mmap2", 5), ev("A", "lidds", 1, 1, "mmap", 6),
            ev("A", "lidds", 1, 2, "read", 7)]
    ids = persist(p, rows)
    h = write_store(p, ids, tmp_path / "s", alias={"mmap2": "mmap"})
    st = load_store(tmp_path / "s")
    assert st.codebook == ["mmap", "read"]
    assert [st.codebook[c] for c in st.seqs[("A", 1)].codes] == ["mmap", "mmap", "read"]
    assert h != write_store(p, ids, tmp_path / "s2")


def test_alias_map_passthrough_unmapped(tmp_path):
    p = Paths(tmp_path)
    rows = [ev("A", "lidds", 1, 0, "mmap2", 5), ev("A", "lidds", 1, 1, "socketcall", 6),
            ev("A", "lidds", 1, 2, "ipc", 7), ev("A", "lidds", 1, 3, "read", 8)]
    ids = persist(p, rows)
    write_store(p, ids, tmp_path / "s", alias=load_alias_map())
    st = load_store(tmp_path / "s")
    assert st.codebook == ["ipc", "mmap", "read", "socketcall"]
    assert [st.codebook[c] for c in st.seqs[("A", 1)].codes] == [
        "mmap", "socketcall", "ipc", "read"]


def test_link_store_and_resave(tmp_path, small_store):
    src = tmp_path / "src"
    h = save_store(small_store, src)
    link_store(src, tmp_path / "dst")
    dst = tmp_path / "dst"
    assert dst.is_symlink()
    assert not os.path.isabs(os.readlink(dst))
    back = load_store(dst)
    assert back.codebook == small_store.codebook and set(back.seqs) == set(small_store.seqs)
    h2 = save_store(small_store, dst)  # resave over the link path
    assert h2 == h and dst.is_dir() and not dst.is_symlink()
    assert src.is_dir() and not src.is_symlink()
    assert load_store(src).codebook == small_store.codebook
