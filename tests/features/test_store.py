import json

import numpy as np
import polars as pl
import pytest

from hids.datasets.common import EVENT_SCHEMA
from hids.features.store import build_store, load_store, save_store, window_ts


def events(rows):
    return pl.DataFrame(rows, schema=EVENT_SCHEMA, orient="row").lazy()


def ev(trace, src, tid, idx, sc, ts=None, label=0, at=None, ls="assumed_normal_local"):
    d = dict.fromkeys(EVENT_SCHEMA)
    d.update(source=src, scenario="s", session_id=trace + "_sess", trace_id=trace,
             event_idx=idx, timestamp=ts, tid=tid, syscall=sc, label=label,
             attack_type=at, label_source=ls)
    return tuple(d[c] for c in EVENT_SCHEMA)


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
