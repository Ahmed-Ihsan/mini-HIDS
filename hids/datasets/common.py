"""Canonical event/trace schema shared by all dataset loaders."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from hids.paths import Paths

EVENT_SCHEMA: dict[str, pl.DataType] = {
    "source": pl.String, "scenario": pl.String, "session_id": pl.String,
    "trace_id": pl.String, "source_file": pl.String, "event_idx": pl.Int64,
    "timestamp": pl.Int64, "pid": pl.Int32, "tid": pl.Int32, "ppid": pl.Int32,
    "comm": pl.String, "exe": pl.String, "syscall": pl.String, "ret": pl.Int64,
    "label": pl.Int8, "attack_type": pl.String, "label_source": pl.String,
}
EVENT_COLUMNS: list[str] = list(EVENT_SCHEMA)

TRACE_SCHEMA: dict[str, pl.DataType] = {
    "trace_id": pl.String, "source": pl.String, "scenario": pl.String,
    "session_id": pl.String, "source_file": pl.String, "native_split": pl.String,
    "kind": pl.String, "group": pl.String, "run": pl.Int32, "start_ts": pl.Int64,
    "duration_s": pl.Float64, "n_events": pl.Int64, "exploit_start_ts": pl.Int64,
    "exploit_start_idx": pl.Int64,
}
TRACE_COLUMNS: list[str] = list(TRACE_SCHEMA)

LABEL_SOURCES = frozenset(
    {"assumed_normal_local", "dataset_recording", "exploit_time", "dataset_trace"}
)


@dataclass(frozen=True)
class SourceMeta:
    timestamp_available: bool
    ppid_available: bool
    exe_available: bool
    native_split: bool


SOURCE_META: dict[str, SourceMeta] = {
    "local": SourceMeta(True, True, True, False),
    "lidds": SourceMeta(True, False, False, True),
    "adfa": SourceMeta(False, False, False, True),
}


@dataclass
class IngestStats:
    trace_id: str
    raw_events: int = 0
    non_syscall_dropped: int = 0
    merged_pairs: int = 0
    unmatched_entries: int = 0
    unmatched_exits: int = 0
    malformed_lines: int = 0
    final_events: int = 0
    error: str | None = None
    unknown_syscalls: int = 0


@dataclass
class TraceData:
    events: pl.DataFrame | None
    trace: dict
    stats: IngestStats
    parts_written: int = 0


@dataclass
class VerifyReport:
    ok: bool
    counts: dict[str, int]
    problems: list[str]


def make_trace_id(source: str, scenario: str, session_id: str) -> str:
    return f"{source}:{scenario}:{session_id}"


def conform_events(df: pl.DataFrame) -> pl.DataFrame:
    """Add missing columns as nulls, cast to EVENT_SCHEMA, order columns, validate."""
    df = df.with_columns(
        [pl.lit(None, dtype=t).alias(c) for c, t in EVENT_SCHEMA.items() if c not in df.columns]
    )
    df = df.select([pl.col(c).cast(t) for c, t in EVENT_SCHEMA.items()])
    bad = df.filter(~pl.col("label_source").is_in(sorted(LABEL_SOURCES)))
    if bad.height:
        raise ValueError(f"unknown label_source: {bad['label_source'].unique().to_list()}")
    num = df.filter(pl.col("syscall").str.contains(r"^\d+$"))
    if num.height:
        raise ValueError(f"numeric syscall values: {num['syscall'].unique().to_list()[:5]}")
    return df


def _session_of(df: pl.DataFrame) -> tuple[str, str, str]:
    row = df.select("source", "scenario", "session_id").unique()
    if row.height != 1:
        raise ValueError("df must contain exactly one (source, scenario, session_id)")
    return row.row(0)


def write_trace_events(paths: Paths, df: pl.DataFrame) -> Path:
    source, scenario, session_id = _session_of(df)
    out = paths.events / source / scenario / f"{session_id}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out


def write_trace_part(paths: Paths, df: pl.DataFrame, part: int) -> Path:
    source, scenario, session_id = _session_of(df)
    out = paths.events / source / scenario / f"{session_id}.part-{part:05d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out


def trace_event_files(paths: Paths, source: str, scenario: str, session_id: str) -> list[Path]:
    """A trace's event files: the single file if present, else its sorted parts."""
    d = paths.events / source / scenario
    single = d / f"{session_id}.parquet"
    if single.exists():
        return [single]
    return sorted(d.glob(f"{session_id}.part-*.parquet"))


def read_events(paths: Paths, source: str | None = None, scenario: str | None = None) -> pl.LazyFrame:
    pattern = paths.events / (source or "*") / (scenario or "*") / "*.parquet"
    return pl.scan_parquet(str(pattern))
