import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from hids.config import load_config
from hids.features.store import Seq, SequenceStore, build_store
from hids.features.windows import (_SCHEMA, cap_windows, load_windows, make_windows,
                                   relabel_control, save_windows, window_codes,
                                   window_positions, window_positions_array)
from hids.lineage import windows_file
from hids.paths import Paths
from tests.features.test_store import ev, events

CFG = load_config()


@pytest.mark.parametrize("n,w,exp", [
    (1000, 500, [(0, 500, False), (250, 750, False), (500, 1000, False)]),
    (1100, 500, [(0, 500, False), (250, 750, False), (500, 1000, False)]),
    (1200, 500, [(0, 500, False), (250, 750, False), (500, 1000, False), (700, 1200, False)]),
    (130, 500, [(0, 130, True)]), (120, 500, []), (30, 100, [(0, 30, True)]), (9, 100, [])])
def test_window_positions(n, w, exp):
    assert window_positions(n, w, 10) == exp


def seq(n, labels=None, ts=True, base=100):
    return Seq(event_idx=np.arange(base, base + n, dtype=np.int64),
               codes=np.arange(n, dtype=np.int32) % 3,
               labels=np.array(labels if labels is not None else [0] * n, dtype=np.int8),
               ts=np.arange(n, dtype=np.int64) * 10 if ts else None)


def meta(src, sess, at=None, ls="dataset_trace"):
    return {"source": src, "scenario": "sc", "session_id": sess, "attack_type": at,
            "label_source": ls}


def splits(rows):
    return pl.DataFrame(rows, schema={"trace_id": pl.String, "split": pl.String,
                                      "role": pl.String, "dataset": pl.String}, orient="row")


def store():
    lab = [0] * 4 + [1] * 4 + [0] * 4
    return SequenceStore(
        codebook=["a", "b", "c"],
        seqs={("T1", 1): seq(12, lab), ("T1", 2): seq(8), ("T2", -1): seq(8, ts=False),
              ("T3", 1): seq(8)},
        trace_meta={"T1": meta("lidds", "T1", "exploit"), "T2": meta("adfa", "T2"),
                    "T3": meta("lidds", "T3")})


def _make_windows_reference(store: SequenceStore, splits: pl.DataFrame, w: int,
                            cfg) -> pl.DataFrame:
    """The original per-window implementation, kept as the oracle."""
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


def test_vectorised_make_windows_equals_reference():
    rng = np.random.default_rng(7)
    seqs, trace_meta, split_rows = {}, {}, []
    for i in range(12):
        t, tid = f"T{i}", (1 if i % 3 else -1)
        n = int(rng.integers(0, 60))
        seqs[(t, tid)] = Seq(
            event_idx=np.arange(100, 100 + n, dtype=np.int64),
            codes=rng.integers(0, 5, size=n).astype(np.int32),
            labels=(rng.random(n) < 0.3).astype(np.int8),
            ts=np.arange(n, dtype=np.int64) * 7 if i % 4 else None)
        trace_meta[t] = meta("lidds" if i % 2 else "adfa", t,
                             "exploit" if i % 5 == 0 else None)
        split_rows.append((t, ["train", "val", "test"][i % 3],
                           "attack" if i % 5 == 0 else "normal", f"d{i % 2}"))
    st = SequenceStore(codebook=[f"c{i}" for i in range(5)], seqs=seqs,
                       trace_meta=trace_meta)
    sp = splits(split_rows)
    for w in (10, 25, 100):  # full windows with tails, short/partial-only, all dropped
        assert_frame_equal(make_windows(st, sp, w, CFG),
                           _make_windows_reference(st, sp, w, CFG))


def test_window_label_is_max_and_attack_type_only_on_positive():
    sp = splits([("T1", "test", "attack", "d"), ("T2", "train", "normal", "d")])
    w = make_windows(store(), sp, 8, CFG).filter(pl.col("trace_id") == "T1", pl.col("tid") == 1)
    # n=12, w=8: (0,8), (4,12) regular; stride 4
    assert w["start_pos"].to_list() == [0, 4] and w["end_pos"].to_list() == [8, 12]
    assert w["label"].to_list() == [1, 1]
    assert w["attack_type"].to_list() == ["exploit", "exploit"]
    t1_2 = make_windows(store(), sp, 8, CFG).filter(pl.col("trace_id") == "T1", pl.col("tid") == 2)
    assert t1_2["label"].to_list() == [0] and t1_2["attack_type"].to_list() == [None]
    w4 = make_windows(store(), sp, 4, CFG).filter(pl.col("trace_id") == "T1", pl.col("tid") == 1)
    assert w4.filter(pl.col("start_pos") == 0)["attack_type"].to_list() == [None]
    assert w4.filter(pl.col("start_pos") == 4)["attack_type"].to_list() == ["exploit"]
    assert w4.filter(pl.col("start_pos") == 2)["label"].to_list() == [1]
    assert w4.filter(pl.col("start_pos") == 8)["label"].to_list() == [0]


def test_window_fields():
    sp = splits([("T1", "test", "attack", "d"), ("T2", "train", "normal", "d")])
    w = make_windows(store(), sp, 8, CFG)
    r = w.filter(pl.col("window_id") == "T1|1|4|8").row(0, named=True)
    assert (r["start_idx"], r["end_idx"], r["start_ts"], r["end_ts"]) == (104, 111, 40, 110)
    assert (r["n_events"], r["is_partial"], r["window_size"]) == (8, False, 8)
    assert (r["source"], r["role"], r["dataset"], r["label_source"]) == (
        "lidds", "attack", "d", "dataset_trace")
    t2 = w.filter(pl.col("trace_id") == "T2").row(0, named=True)
    assert t2["tid"] == -1 and t2["start_ts"] is None and t2["end_ts"] is None
    assert w.columns == [
        "window_id", "split", "role", "dataset", "source", "scenario", "session_id",
        "trace_id", "tid", "start_idx", "end_idx", "start_ts", "end_ts", "n_events",
        "is_partial", "window_size", "label", "attack_type", "label_source",
        "start_pos", "end_pos"]


def test_windows_inherit_trace_split_and_never_mix():
    sp = splits([("T1", "test", "attack", "d"), ("T2", "train", "normal", "d"),
                 ("T3", "val", "normal", "d")])
    w = make_windows(store(), sp, 4, CFG)
    want = dict(zip(sp["trace_id"], sp["split"]))
    assert all(want[t] == s for t, s in zip(w["trace_id"], w["split"]))
    # each window sits inside one (trace, tid) sequence
    for r in w.iter_rows(named=True):
        n = len(store().seqs[(r["trace_id"], r["tid"])].codes)
        assert 0 <= r["start_pos"] < r["end_pos"] <= n
    assert set(w["trace_id"]) == {"T1", "T2", "T3"}
    # trace not in splits is excluded
    w2 = make_windows(store(), sp.filter(pl.col("trace_id") != "T3"), 4, CFG)
    assert "T3" not in set(w2["trace_id"])
    assert w2.equals(w2.sort("trace_id", "tid", "start_pos"))


def test_window_ids_deterministic():
    sp = splits([("T1", "test", "attack", "d"), ("T2", "train", "normal", "d")])
    a, b = make_windows(store(), sp, 4, CFG), make_windows(store(), sp, 4, CFG)
    assert a["window_id"].to_list() == b["window_id"].to_list()
    assert a["window_id"].n_unique() == a.height
    assert a["window_id"][0] == "T1|1|0|4"


def _cap_frame():
    rows = []
    for src, sid, n in [("local", "s1", 10), ("lidds", "L", 10)]:
        for i in range(n):
            rows.append({"window_id": f"{sid}{i}", "dataset": "d", "source": src,
                         "session_id": sid, "split": "train"})
    rows += [{"window_id": f"s2_{i}", "dataset": "d", "source": "local", "session_id": "s2",
              "split": "train"} for i in range(3)]
    return pl.DataFrame(rows)


def _cap_windows_reference(windows: pl.DataFrame, max_per_session: int,
                           seed: int) -> pl.DataFrame:
    """The original cap implementation, kept as the oracle for the kept rows."""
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


def test_cap_windows_reports_pre_cap_counts():
    rows = []
    for sid, n in (("s1", 10), ("s2", 3), ("s3", 5)):
        for sp in ("train", "test"):
            for i in range(n):
                rows.append({"window_id": f"{sid}|{sp}|{i}", "dataset": "d",
                             "source": "local", "session_id": sid, "split": sp})
    rows.append({"window_id": "L|train|0", "dataset": "d", "source": "lidds",
                 "session_id": "L", "split": "train"})
    df = pl.DataFrame(rows)
    out, caps = cap_windows(df, 5, 42)
    assert caps.columns == ["dataset", "session_id", "split", "pre_cap", "kept"]
    got = {(r["session_id"], r["split"]): (r["pre_cap"], r["kept"])
           for r in caps.iter_rows(named=True)}
    assert got == {("s1", "train"): (10, 5), ("s1", "test"): (10, 5),
                   ("s2", "train"): (3, 3), ("s2", "test"): (3, 3),
                   ("s3", "train"): (5, 5), ("s3", "test"): (5, 5)}
    assert out.equals(_cap_windows_reference(df, 5, 42))


def test_cap_is_per_dataset():
    """The same session in two datasets (L3) is capped independently in each."""
    rows = [{"window_id": f"{ds}|s1|{i}", "dataset": ds, "source": "local",
             "session_id": "s1", "split": "train"} for ds in ("a", "b") for i in range(10)]
    out, caps = cap_windows(pl.DataFrame(rows), 4, 42)
    assert out.group_by("dataset").len().sort("dataset")["len"].to_list() == [4, 4]
    assert caps.select("dataset", "pre_cap", "kept").sort("dataset").rows() == [
        ("a", 10, 4), ("b", 10, 4)]


def test_cap_only_local_per_session_split():
    out, _ = cap_windows(_cap_frame(), 4, 42)
    assert out.filter(pl.col("source") == "local", pl.col("session_id") == "s1").height == 4
    assert out.filter(pl.col("source") == "local", pl.col("session_id") == "s2").height == 3
    assert out.filter(pl.col("source") == "lidds").height == 10
    # seeded determinism and input order preserved
    again, _ = cap_windows(_cap_frame(), 4, 42)
    assert out["window_id"].to_list() == again["window_id"].to_list()
    order = _cap_frame()["window_id"].to_list()
    ids = out["window_id"].to_list()
    assert ids == sorted(ids, key=order.index)


def test_cap_is_per_split():
    df = pl.DataFrame({"window_id": [str(i) for i in range(12)], "dataset": ["d"] * 12,
                       "source": ["local"] * 12, "session_id": ["s"] * 12,
                       "split": ["train"] * 6 + ["val"] * 6})
    out, _ = cap_windows(df, 4, 1)
    assert out.group_by("split").len().sort("split")["len"].to_list() == [4, 4]


def test_relabel_control():
    sp = splits([("T1", "test", "attack", "d"), ("T2", "train", "normal", "d"),
                 ("T3", "val", "control", "d")])
    w = make_windows(store(), sp, 4, CFG)
    before = w["label"].to_list()
    out = relabel_control(w)
    att = out.filter(pl.col("role") == "attack")
    assert att.height == w.filter(pl.col("role") == "attack").height
    assert (att["label"] == 1).all()
    assert (att["attack_type"] == "control").all()
    assert (att["label_source"] == "control").all()
    # non-attack rows (normals and control-pool rows still labeled normal) untouched
    assert out.filter(pl.col("role") != "attack").equals(w.filter(pl.col("role") != "attack"))
    assert out.columns == w.columns
    assert w["label"].to_list() == before  # input frame unchanged


def test_window_codes_are_views_and_save_load(tmp_path):
    sp = splits([("T1", "test", "attack", "d"), ("T2", "train", "normal", "d")])
    st = store()
    w = make_windows(st, sp, 4, CFG)
    codes = window_codes(st, w)
    assert len(codes) == w.height
    r0 = w.row(0, named=True)
    exp = st.seqs[(r0["trace_id"], r0["tid"])].codes[r0["start_pos"]:r0["end_pos"]]
    assert np.array_equal(codes[0], exp) and np.shares_memory(codes[0], st.seqs[("T1", 1)].codes)
    p = save_windows(Paths(tmp_path), "E1", 4, w, {})
    assert p == tmp_path / "data/processed/windows/E1/w=4.parquet"
    assert load_windows(Paths(tmp_path), "E1", 4).equals(w)


def test_stride_follows_config_ratio():
    sp = splits([("T1", "test", "attack", "d")])
    w = make_windows(store(), sp, 8, load_config(stride_ratio=0.25)).filter(
        pl.col("trace_id") == "T1", pl.col("tid") == 1)
    assert w["start_pos"].to_list() == [0, 2, 4]  # stride 2; tail (4,12) already covered
    assert window_positions(12, 8, 1, stride=2)[:2] == [(0, 8, False), (2, 10, False)]


def test_zero_stride_raises():
    with pytest.raises(ValueError):
        window_positions(100, 10, 1, stride=0)
    with pytest.raises(ValueError):
        window_positions(100, 1, 1)


def test_window_positions_array_matches_tuples():
    for w in (100, 250):
        for n in range(3001):
            starts, ends, partial = window_positions_array(n, w, 10)
            assert starts.dtype == np.int64 and ends.dtype == np.int64
            assert partial.dtype == np.bool_
            assert (starts.tolist() == [s for s, _, _ in window_positions(n, w, 10)]
                    and ends.tolist() == [e for _, e, _ in window_positions(n, w, 10)]
                    and partial.tolist() == [p for _, _, p in window_positions(n, w, 10)])


def test_window_codes_rejects_out_of_bounds_window():
    store = SequenceStore(codebook=["a", "b", "c"], seqs={("t", 1): seq(20)},
                          trace_meta={"t": meta("adfa", "t")})
    splits = pl.DataFrame({"trace_id": ["t"], "split": ["train"], "role": ["normal"],
                           "dataset": ["adfa"]})
    w = make_windows(store, splits, 10, CFG)
    assert len(window_codes(store, w)) == w.height
    bad = w.with_columns(end_pos=pl.col("end_pos") + 50, n_events=pl.col("n_events") + 50)
    with pytest.raises(ValueError, match="stale or corrupt"):
        window_codes(store, bad)
    with pytest.raises(ValueError, match="stale or corrupt"):
        window_codes(store, w.with_columns(n_events=pl.col("n_events") + 1))


def test_per_dataset_windowing_matches_all_at_once(tmp_path):
    rows = []
    for i in range(9):
        rows.append(ev("adfa:A1", "adfa", None, i, "read" if i % 2 else "write"))
        rows.append(ev("lidds:L1", "lidds", 1, i, "open", ts=1_000 + i * 10))
    for i in range(6):
        rows.append(ev("adfa:A2", "adfa", None, i, "execve"))  # adfa-only syscall
        rows.append(ev("lidds:L2", "lidds", 1, i, "mmap", ts=500 + i * 10))
    lf = events(rows)
    sp = splits([("adfa:A1", "train", "normal", "adfa"), ("adfa:A2", "val", "normal", "adfa"),
                 ("lidds:L1", "train", "normal", "lidds/SYN"),
                 ("lidds:L2", "test", "attack", "lidds/SYN")])
    ids = sp["trace_id"].to_list()
    single = make_windows(build_store(lf, ids), sp, 4, CFG)
    parts = []
    for d in sorted(sp["dataset"].unique().to_list()):
        d_ids = sp.filter(pl.col("dataset") == d)["trace_id"].to_list()
        parts.append(make_windows(build_store(lf, d_ids), sp, 4, CFG))
    per = pl.concat(parts)
    assert set(per["dataset"].to_list()) == {"adfa", "lidds/SYN"}
    assert per.height == single.height
    keyed = {r["window_id"]: r for r in single.iter_rows(named=True)}
    assert {r["window_id"] for r in per.iter_rows(named=True)} == set(keyed)
    for r in per.iter_rows(named=True):
        assert r == keyed[r["window_id"]]


def test_load_windows_filters_dataset(tmp_path):
    p = Paths(tmp_path)
    df = pl.DataFrame({"dataset": ["a"] * 2 + ["b"] * 3,
                       "window_id": [f"w{i}" for i in range(5)]})
    f = windows_file(p, "E1", 100)
    f.parent.mkdir(parents=True)
    df.write_parquet(f)
    assert load_windows(p, "E1", 100).height == 5
    out = load_windows(p, "E1", 100, dataset="b")
    assert out.height == 3 and set(out["dataset"]) == {"b"}
    assert load_windows(p, "E1", 100, dataset="zz").height == 0
