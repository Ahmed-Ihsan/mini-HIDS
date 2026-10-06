import polars as pl
import pytest

from hids.datasets.common import (
    EVENT_COLUMNS, SOURCE_META, conform_events, make_trace_id, read_events, trace_event_files,
    write_trace_events, write_trace_part,
)
from hids.paths import Paths


def _row(**kw):
    base = {"source": ["lidds"], "scenario": ["S1"], "session_id": ["r1"],
            "trace_id": ["lidds:S1:r1"], "source_file": ["x.scap"], "event_idx": [0],
            "syscall": ["read"], "label": [0], "label_source": ["dataset_recording"]}
    base.update(kw)
    return pl.DataFrame(base)


def test_event_columns_in_spec_order():
    assert EVENT_COLUMNS == ["source","scenario","session_id","trace_id","source_file","event_idx",
        "timestamp","pid","tid","ppid","comm","exe","syscall","ret","label","attack_type","label_source"]


def test_make_trace_id():
    assert make_trace_id("lidds", "CVE-2017-7529", "rec_1") == "lidds:CVE-2017-7529:rec_1"


def test_conform_fills_missing_and_casts():
    df = conform_events(pl.DataFrame({"source": ["adfa"], "scenario": ["adfa"], "session_id": ["t1"],
        "trace_id": ["adfa:adfa:t1"], "source_file": ["x.txt"], "event_idx": [0], "syscall": ["read"],
        "label": [0], "label_source": ["dataset_trace"]}))
    assert df.columns == EVENT_COLUMNS
    assert df.schema["tid"] == pl.Int32 and df["tid"][0] is None and df.schema["label"] == pl.Int8
    assert df.schema["syscall"] == pl.String


@pytest.mark.parametrize("bad", [{"label_source": ["guess"]}, {"syscall": ["42"]}])
def test_conform_rejects(bad):
    with pytest.raises(ValueError):
        conform_events(_row(**bad))


def test_events_roundtrip(tmp_path):
    p = Paths(tmp_path); p.ensure()
    df = conform_events(_row())
    path = write_trace_events(p, df)
    assert path == tmp_path / "data/processed/events/lidds/S1/r1.parquet"
    assert read_events(p, source="lidds").collect().equals(df)
    assert read_events(p, source="lidds", scenario="S1").collect().equals(df)


def test_trace_event_files_single_and_parts(tmp_path):
    p = Paths(tmp_path); p.ensure()
    df = conform_events(_row())
    single = write_trace_events(p, df)
    assert trace_event_files(p, "lidds", "S1", "r1") == [single]
    single.unlink()
    part0 = write_trace_part(p, df, 0)
    part1 = write_trace_part(p, df, 1)
    assert part0.name == "r1.part-00000.parquet" and part1.name == "r1.part-00001.parquet"
    assert trace_event_files(p, "lidds", "S1", "r1") == [part0, part1]
    assert trace_event_files(p, "lidds", "S1", "missing") == []
    assert read_events(p, source="lidds").collect().height == 2


def test_ensure_mode(tmp_path):
    p = Paths(tmp_path); p.ensure()
    assert (p.cache.stat().st_mode & 0o777) == 0o700


def test_source_meta():
    assert SOURCE_META["adfa"].timestamp_available is False
    assert SOURCE_META["local"].exe_available is True and SOURCE_META["lidds"].native_split is True
    assert SOURCE_META["lidds"].ppid_available is False and SOURCE_META["local"].native_split is False
