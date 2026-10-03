import numpy as np
import polars as pl

from hids.datasets.common import EVENT_SCHEMA
from hids.features.store import build_store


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
