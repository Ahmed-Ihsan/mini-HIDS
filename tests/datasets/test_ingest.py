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


def test_failure_ratio_raises(tmp_path, monkeypatch):
    p = Paths(tmp_path)
    monkeypatch.setattr(ingest_mod, "iter_adfa", _fake_loader(98, 2))
    monkeypatch.setattr(ingest_mod, "write_trace_events", lambda paths, df: None)
    with pytest.raises(IngestFailed, match="parse_error: x"):
        ingest_source("adfa", p, load_config())
    # stats written before raising
    assert pl.read_parquet(p.ingest_stats_file).filter(pl.col("error").is_not_null()).height == 2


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
