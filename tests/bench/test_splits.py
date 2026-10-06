import polars as pl
import pytest

from hids.bench.splits import (
    InsufficientSessions, allocate, assign_splits, load_splits, save_splits,
    split_adfa, split_lidds, split_local,
)
from hids.config import load_config
from hids.datasets.common import TRACE_SCHEMA
from hids.paths import Paths


def mk(**kw):
    base = dict(source="lidds", scenario="S1", session_id=None, source_file="f",
                native_split=None, kind="normal", group=None, run=None,
                start_ts=0, duration_s=1.0, n_events=10,
                exploit_start_ts=None, exploit_start_idx=None)
    base.update(kw)
    return base


def frame(rows):
    return pl.DataFrame(rows, schema=TRACE_SCHEMA)


def lidds_rows(prefix, scenario, n, kind, native):
    return [mk(trace_id=f"{prefix}{i:03d}", scenario=scenario, kind=kind,
               native_split=native, session_id=f"{prefix}{i}") for i in range(n)]


def lidds_table():
    rows = (lidds_rows("S1a", "S1", 10, "attack", "test")
            + lidds_rows("S2a", "S2", 3, "attack", "test")
            + lidds_rows("S1t", "S1", 4, "normal", "training")
            + lidds_rows("S1v", "S1", 4, "normal", "validation")
            + lidds_rows("S1e", "S1", 4, "normal", "test"))
    return frame(rows)


def adfa_table():
    rows = [mk(trace_id=f"tr{i:02d}", source="adfa", scenario="adfa",
               native_split="training") for i in range(5)]
    rows += [mk(trace_id=f"va{i:02d}", source="adfa", scenario="adfa",
                native_split="validation") for i in range(10)]
    for r in range(10):
        for j in range(2):
            rows.append(mk(trace_id=f"at{r:02d}_{j}", source="adfa", scenario="adfa",
                           native_split=None, kind="attack", group="Adduser", run=r))
    return frame(rows)


def local_table(n):
    return frame([mk(trace_id=f"l{i}", source="local", scenario="local",
                     session_id=f"session_{i:03d}", start_ts=100 + i * 10)
                  for i in range(n)][::-1])


def cfg(**kw):
    return load_config(**kw)


@pytest.mark.parametrize("n,r,exp", [(10, (.4, .2, .4), (4, 2, 4)), (3, (.4, .2, .4), (1, 1, 1)),
                                     (7, (.4, .2, .4), (3, 1, 3)), (5, (.6, .2, .2), (3, 1, 1)),
                                     (10, (.6, .2, .2), (6, 2, 2))])
def test_allocate(n, r, exp):
    assert allocate(n, r) == exp


def test_allocate_too_small():
    with pytest.raises(ValueError):
        allocate(2, (.4, .2, .4))


def all_outputs():
    c = cfg()
    return [split_lidds(lidds_table(), c), split_adfa(adfa_table(), c),
            split_local(local_table(8), c)]


def test_no_trace_in_two_splits():
    for out in all_outputs():
        assert out.columns == ["trace_id", "split", "role"]
        assert out["trace_id"].is_unique().all()
        assert set(out["split"]) <= {"train", "val", "test"}
        assert set(out["role"]) <= {"normal", "attack", "control"}


def test_deterministic_and_seed_sensitive():
    t = lidds_table()
    assert split_lidds(t, cfg()).equals(split_lidds(t, cfg()))
    # input row order must not matter
    assert split_lidds(t, cfg()).equals(split_lidds(t.reverse(), cfg()))
    assert not split_lidds(t, cfg()).equals(split_lidds(t, cfg(seed=43)))
    a = adfa_table()
    assert not split_adfa(a, cfg()).equals(split_adfa(a, cfg(seed=43)))


def test_local_time_ordered():
    out = split_local(local_table(5), cfg())
    m = dict(zip(out["trace_id"], out["split"]))
    assert [m[f"l{i}"] for i in range(5)] == ["train", "train", "train", "val", "test"]
    assert set(out["role"]) == {"normal"}


def test_local_needs_five_sessions():
    with pytest.raises(InsufficientSessions):
        split_local(local_table(4), cfg())


def test_adfa_runs_grouped_and_allocated():
    out = split_adfa(adfa_table(), cfg())
    att = out.filter(pl.col("trace_id").str.starts_with("at")).with_columns(
        run=pl.col("trace_id").str.slice(2, 2))
    assert (att["role"] == "attack").all()
    per_run = att.group_by("run").agg(pl.col("split").n_unique().alias("k"))
    assert (per_run["k"] == 1).all()
    runs = att.group_by("run").agg(pl.col("split").first())
    assert runs["split"].value_counts().sort("split")["count"].to_list() == [4, 4, 2]  # test,train,val
    assert att.group_by("split").len().filter(pl.col("split") == "train")["len"][0] == 8
    tr = out.filter(pl.col("trace_id").str.starts_with("tr"))
    assert set(tr["split"]) == {"train"}
    va = out.filter(pl.col("trace_id").str.starts_with("va"))
    assert va["split"].value_counts().sort("split")["count"].to_list() == [5, 5]
    assert set(va["split"]) == {"val", "test"}


def test_adfa_family_too_few_runs():
    rows = [mk(trace_id=f"x{r}", source="adfa", scenario="adfa", kind="attack",
               group="Java_Meterpreter", run=r) for r in range(2)]
    with pytest.raises(ValueError, match="Java_Meterpreter"):
        split_adfa(frame(rows), cfg())


def test_lidds_attacks_allocated_per_scenario():
    out = split_lidds(lidds_table(), cfg())
    s1 = out.filter(pl.col("trace_id").str.starts_with("S1a"))
    s2 = out.filter(pl.col("trace_id").str.starts_with("S2a"))
    cnt = lambda d: {k: v for k, v in d["split"].value_counts().iter_rows()}
    assert cnt(s1) == {"train": 4, "val": 2, "test": 4}
    assert cnt(s2) == {"train": 1, "val": 1, "test": 1}
    assert set(s1["role"]) == {"attack"}


def test_lidds_few_attacks_all_test():
    rows = lidds_rows("S9a", "S9", 2, "attack", "test")
    out = split_lidds(frame(rows), cfg())
    assert set(out["split"]) == {"test"}
    assert set(out["role"]) == {"attack"}


def test_lidds_control_pool_half_per_split():
    out = split_lidds(lidds_table(), cfg())
    tr = out.filter(pl.col("trace_id").str.starts_with("S1t"))
    assert set(tr["split"]) == {"train"}
    assert sorted(tr["role"].to_list()) == ["control", "control", "normal", "normal"]
    va = out.filter(pl.col("trace_id").str.starts_with("S1v"))
    assert set(va["split"]) == {"val"}
    te = out.filter(pl.col("trace_id").str.starts_with("S1e"))
    assert set(te["split"]) == {"test"}


def test_lidds_normal_without_native_split_raises():
    rows = [mk(trace_id="n0", kind="normal", native_split=None)]
    with pytest.raises(ValueError):
        split_lidds(frame(rows), cfg())


def full_table():
    return pl.concat([lidds_table(), adfa_table(), local_table(6)])


def test_e1_excludes_control_e3_includes():
    t, c = full_table(), cfg()
    e1 = assign_splits(t, "E1", c)
    assert e1.columns == ["trace_id", "split", "role", "dataset"]
    assert "control" not in e1["role"].to_list()
    assert set(e1["dataset"]) == {"lidds/S1", "lidds/S2"}
    e3 = assign_splits(t, "E3", c)
    assert "control" in e3["role"].to_list()
    assert set(e3["dataset"]) == {"e3"}
    assert any(x.startswith("l") and not x.startswith("lidds") for x in e3["trace_id"])
    assert e3["trace_id"].is_unique().all()


def test_e3c_split_replaces_attacks_with_controls():
    t, c = full_table(), cfg()
    e3 = assign_splits(t, "E3", c)
    e3c = assign_splits(t, "E3C", c)
    assert set(e3c["dataset"]) == {"e3"}
    assert e3c.columns == ["trace_id", "split", "role", "dataset"]
    lidds_attacks = set(t.filter((pl.col("source") == "lidds")
                                 & (pl.col("kind") == "attack"))["trace_id"])
    assert not set(e3c["trace_id"]) & lidds_attacks
    controls = set(split_lidds(t, c).filter(pl.col("role") == "control")["trace_id"])
    got = dict(zip(e3c["trace_id"], e3c["role"]))
    assert all(got[i] == "attack" for i in controls)
    assert "control" not in e3c["role"].to_list()
    # local and normal-pool rows identical to E3, which keeps its control rows
    assert e3c.filter(pl.col("role") == "normal").sort("trace_id").equals(
        e3.filter(pl.col("role") == "normal").sort("trace_id"))


def test_e4_split_directions():
    t, c = full_table(), cfg()
    e4 = assign_splits(t, "E4", c)
    assert e4.columns == ["trace_id", "split", "role", "dataset"]
    assert set(e4["dataset"]) == {"lidds_to_adfa", "adfa_to_lidds"}
    assert e4["trace_id"].is_unique().all()
    assert "control" not in e4["role"].to_list()
    fwd = e4.filter(pl.col("dataset") == "lidds_to_adfa")
    bwd = e4.filter(pl.col("dataset") == "adfa_to_lidds")
    assert not set(fwd["trace_id"]) & set(bwd["trace_id"])
    ld = split_lidds(t, c).filter(pl.col("role") != "control")
    ad = split_adfa(t, c)

    def m(df, *cols):
        return set(zip(df["trace_id"], *(df[c] for c in cols)))

    assert m(fwd, "split", "role") == m(ld.filter(pl.col("split").is_in(["train", "val"])),
                                        "split", "role") \
        | m(ad.filter(pl.col("split") == "test"), "split", "role")
    assert m(bwd, "split", "role") == m(ad.filter(pl.col("split").is_in(["train", "val"])),
                                        "split", "role") \
        | m(ld.filter(pl.col("split") == "test"), "split", "role")
    assert set(fwd.filter(pl.col("split") != "test")["trace_id"].str.slice(0, 1)) == {"S"}
    assert set(fwd.filter(pl.col("split") == "test")["trace_id"].str.slice(0, 1)) == {"v", "a"}
    assert set(bwd.filter(pl.col("split") != "test")["trace_id"].str.slice(0, 1)) == {"t", "v", "a"}
    assert set(bwd.filter(pl.col("split") == "test")["trace_id"].str.slice(0, 1)) == {"S"}


def test_l3_split_every_session_held_out_once():
    t, c = pl.concat([lidds_table(), local_table(5)]), cfg()
    out = assign_splits(t, "L3", c)
    assert out.columns == ["trace_id", "split", "role", "dataset"]
    sessions = [(f"l{i}", f"session_{i:03d}") for i in range(5)]
    sid_of = dict(sessions)
    datasets = sorted(out["dataset"].unique().to_list())
    assert datasets == [f"l3_{sid}" for _, sid in sessions]
    ld_tv = set(split_lidds(t, c)
                .filter(pl.col("split").is_in(["train", "val"])
                        & pl.col("role").is_in(["normal", "attack"]))
                .select("trace_id", "split", "role").iter_rows())
    held_out = []
    for d in datasets:
        sub = out.filter(pl.col("dataset") == d)
        held = sub.filter(pl.col("split") == "test")
        assert held["role"].to_list() == ["normal"]
        held_out.append(held["trace_id"][0])
        assert d == f"l3_{sid_of[held_out[-1]]}"
        rest = [t for t, _ in sessions if t != held_out[-1]]  # start_ts order
        loc = sub.filter(pl.col("trace_id").str.starts_with("l"))
        tr = loc.filter(pl.col("split") == "train")
        va = loc.filter(pl.col("split") == "val")
        assert sorted(tr["trace_id"].to_list()) == sorted(rest[:3])
        assert sorted(va["trace_id"].to_list()) == rest[3:]
        got = set(sub.select("trace_id", "split", "role").iter_rows())
        assert {(i, s, r) for i, s, r in got if i.startswith("S")} == ld_tv
        assert all(r in {"normal", "attack"} for _, _, r in got)
    assert sorted(held_out) == [t for t, _ in sessions]


def test_l3_needs_three_sessions():
    with pytest.raises(InsufficientSessions, match="has 2 sessions"):
        assign_splits(pl.concat([lidds_table(), local_table(2)]), "L3", cfg())
    out = assign_splits(pl.concat([lidds_table(), local_table(3)]), "L3", cfg())
    sub = out.filter(pl.col("dataset") == "l3_session_001")
    loc = sub.filter(pl.col("trace_id").str.starts_with("l"))
    assert loc.filter(pl.col("split") == "train").height == 1
    assert loc.filter(pl.col("split") == "val").height == 1
    assert loc.filter(pl.col("split") == "test")["trace_id"].to_list() == ["l1"]


def test_l3_datasets_share_trace_set():
    t, c = full_table(), cfg()
    out = assign_splits(t, "L3", c)
    ids = {d: set(out.filter(pl.col("dataset") == d)["trace_id"].to_list())
           for d in out["dataset"].unique().to_list()}
    assert len(ids) == 6 and len({frozenset(v) for v in ids.values()}) == 1
    assert "control" not in out["role"].to_list()
    assert not any(x.startswith(("tr", "va", "at")) for x in ids["l3_session_000"])
    ld = split_lidds(t, c)
    expected = set(ld.filter(pl.col("split").is_in(["train", "val"])
                             & pl.col("role").is_in(["normal", "attack"]))["trace_id"])
    expected |= {f"l{i}" for i in range(6)}
    assert ids["l3_session_000"] == expected


def test_e2_adfa_and_sorted():
    e2 = assign_splits(full_table(), "E2", cfg())
    assert set(e2["dataset"]) == {"adfa"}
    assert e2["trace_id"].to_list() == sorted(e2["trace_id"].to_list())
    assert all(c == pl.String for c in e2.schema.values())


def test_unknown_experiment():
    with pytest.raises(ValueError):
        assign_splits(full_table(), "E9", cfg())


def test_save_load_roundtrip(tmp_path):
    p = Paths(tmp_path)
    df = assign_splits(full_table(), "E2", cfg())
    path = save_splits(p, "E2", df)
    assert path == p.splits / "E2.parquet" and path.exists()
    assert load_splits(p, "E2").equals(df)


def test_lidds_scenario_assignments_independent_of_other_scenarios():
    only_s1 = frame(lidds_rows("S1a", "S1", 10, "attack", "test")
                    + lidds_rows("S1t", "S1", 4, "normal", "training")
                    + lidds_rows("S1v", "S1", 4, "normal", "validation")
                    + lidds_rows("S1e", "S1", 4, "normal", "test"))
    more = pl.concat([only_s1, frame(lidds_rows("S0a", "S0", 9, "attack", "test")
                                     + lidds_rows("S0t", "S0", 6, "normal", "training")),
                      frame(lidds_rows("S2a", "S2", 7, "attack", "test"))])
    a = split_lidds(only_s1, cfg()).sort("trace_id")
    b = split_lidds(more, cfg()).filter(pl.col("trace_id").str.starts_with("S1")).sort("trace_id")
    assert a.equals(b)


def test_adfa_family_assignments_independent_of_other_families():
    base = adfa_table()
    extra = frame([mk(trace_id=f"aa{r:02d}", source="adfa", scenario="adfa", kind="attack",
                      group="Aaaa", run=r) for r in range(6)])
    a = split_adfa(base, cfg()).filter(pl.col("trace_id").str.starts_with("at"))
    b = split_adfa(pl.concat([base, extra]), cfg()).filter(pl.col("trace_id").str.starts_with("at"))
    assert a.equals(b)
