import shutil

import polars as pl
import pytest

from hids.config import load_config
from hids.datasets import ingest as ingest_mod
from hids.datasets.common import TRACE_SCHEMA, IngestStats, TraceData
from hids.datasets.ingest import IngestFailed, ingest_source
from hids.paths import Paths
from tests.fixtures.adfa import make_adfa
from tests.fixtures.lidds import make_recording

NORMAL = {"exploit": False, "time": {}}


def _lidds(p):
    make_recording(p.raw / "lidds" / "S1" / "training", "r1",
                   ["1 0 1 a 1 read > fd=1", "2 0 1 a 1 read < res=1"], NORMAL)


def test_ingest_writes_all_tables(tmp_path):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    s = ingest_source("adfa", p, load_config())
    assert (s.traces_ok, s.traces_failed) == (3, 0)
    assert s.events == 3 + 2 + 3
    traces = pl.read_parquet(p.traces_file)
    assert traces.height == 3 and dict(traces.schema) == TRACE_SCHEMA
    stats = pl.read_parquet(p.ingest_stats_file)
    assert stats.height == 4 and "source" in stats.columns
    assert stats.filter(pl.col("error") == "empty_trace").height == 1
    assert pl.read_parquet(p.sources_file).height == 3


def test_reingest_replaces_only_that_source(tmp_path):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa"); _lidds(p)
    cfg = load_config()
    ingest_source("adfa", p, cfg)
    ingest_source("lidds", p, cfg)
    stale = p.events / "adfa" / "adfa" / "stale.parquet"
    stale.write_bytes(b"x")
    ingest_source("adfa", p, cfg)
    assert not stale.exists()
    traces = pl.read_parquet(p.traces_file)
    assert traces.filter(pl.col("source") == "adfa").height == 3
    assert traces.filter(pl.col("source") == "lidds").height == 1
    stats = pl.read_parquet(p.ingest_stats_file)
    assert stats.filter(pl.col("source") == "adfa").height == 4
    assert stats.filter(pl.col("source") == "lidds").height == 1
    assert len(list((p.events / "lidds").rglob("*.parquet"))) == 1


def _fake_loader(n_ok, n_bad):
    def gen(root, table):
        for i in range(n_ok):
            yield TraceData(pl.DataFrame({"source": ["adfa"]}),
                            {"trace_id": f"ok{i}"}, IngestStats(f"ok{i}"))
        for i in range(n_bad):
            yield TraceData(None, {"trace_id": f"bad{i}"},
                            IngestStats(f"bad{i}", error="parse_error: x"))
    return gen


def test_failure_ratio_raises_keeps_previous_ingest(tmp_path, monkeypatch):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    ingest_source("adfa", p, load_config())
    before = _snapshot(p)
    monkeypatch.setattr(ingest_mod, "iter_adfa", _fake_loader(98, 2))
    monkeypatch.setattr(ingest_mod, "write_trace_events", lambda paths, df: None)
    with pytest.raises(IngestFailed, match="parse_error: x"):
        ingest_source("adfa", p, load_config())
    # R14: stats written (inspectable) but previous events/traces kept
    stats = pl.read_parquet(p.ingest_stats_file)
    assert stats.filter(pl.col("error").is_not_null()).filter(
        pl.col("error").str.starts_with("parse_error")).height == 2
    files, traces, _ = _snapshot(p)
    assert files == before[0] and traces.equals(before[1])
    assert not list(p.events.glob(".*staging"))


def test_missing_raw_dir_raises_and_keeps_previous(tmp_path):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    ingest_source("adfa", p, load_config())
    before = _snapshot(p)
    with pytest.raises(IngestFailed, match="not found"):
        ingest_source("lidds", p, load_config())
    _assert_untouched(p, before)
    shutil.rmtree(p.raw / "adfa")
    with pytest.raises(IngestFailed, match="not found"):
        ingest_source("adfa", p, load_config())
    _assert_untouched(p, before)


def test_zero_traces_raises_and_keeps_previous(tmp_path):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    ingest_source("adfa", p, load_config())
    before = _snapshot(p)
    nested = p.raw / "adfa" / "nested"
    nested.mkdir()
    for d in list((p.raw / "adfa").iterdir()):
        if d != nested:
            shutil.move(str(d), nested)
    with pytest.raises(IngestFailed, match="no traces"):
        ingest_source("adfa", p, load_config())
    _assert_untouched(p, before)


def test_duplicate_trace_id_raises(tmp_path, monkeypatch):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    real = ingest_mod.iter_adfa

    def twice(root, table):
        first = next(iter(real(root, table)))
        yield first
        yield first
    monkeypatch.setattr(ingest_mod, "iter_adfa", twice)
    with pytest.raises(IngestFailed, match="duplicate trace_id"):
        ingest_source("adfa", p, load_config())


def _snapshot(p):
    files = sorted(str(f.relative_to(p.events)) for f in p.events.rglob("*.parquet"))
    return (files, pl.read_parquet(p.traces_file), pl.read_parquet(p.ingest_stats_file))


def _assert_untouched(p, before):
    files, traces, stats = _snapshot(p)
    assert files == before[0]
    assert traces.equals(before[1]) and stats.equals(before[2])
    assert not list(p.events.glob(".*staging"))


def test_loader_raising_midway_leaves_previous_ingest(tmp_path, monkeypatch):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    ingest_source("adfa", p, load_config())
    before = _snapshot(p)
    real = ingest_mod.iter_adfa

    def boom(root, table):
        yield next(iter(real(root, table)))
        raise RuntimeError("boom")
    monkeypatch.setattr(ingest_mod, "iter_adfa", boom)
    with pytest.raises(RuntimeError):
        ingest_source("adfa", p, load_config())
    _assert_untouched(p, before)


def test_duplicate_trace_id_leaves_previous_ingest(tmp_path, monkeypatch):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    ingest_source("adfa", p, load_config())
    before = _snapshot(p)
    real = ingest_mod.iter_adfa

    def twice(root, table):
        first = next(iter(real(root, table)))
        yield first
        yield first
    monkeypatch.setattr(ingest_mod, "iter_adfa", twice)
    with pytest.raises(IngestFailed, match="duplicate trace_id"):
        ingest_source("adfa", p, load_config())
    _assert_untouched(p, before)
