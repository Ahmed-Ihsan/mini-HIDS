"""Drive the dataset loaders and maintain traces / ingest_stats / sources tables."""
from __future__ import annotations

import dataclasses
import functools
import shutil
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import polars as pl

from hids.config import Config
from hids.datasets.adfa import iter_adfa, load_i386_table
from hids.datasets.common import (
    SOURCE_META,
    TRACE_COLUMNS,
    TRACE_SCHEMA,
    IngestStats,
    write_trace_events,
    write_trace_part,
)
from hids.datasets.lidds import iter_lidds
from hids.datasets.local import iter_local, scap_to_text
from hids.paths import Paths

SKIPPED_ERRORS = frozenset({"empty_trace", "invalid_session"})
STATS_SCHEMA: dict[str, pl.DataType] = {
    "source": pl.String, "trace_id": pl.String, "raw_events": pl.Int64,
    "non_syscall_dropped": pl.Int64, "merged_pairs": pl.Int64,
    "unmatched_entries": pl.Int64, "unmatched_exits": pl.Int64,
    "malformed_lines": pl.Int64, "final_events": pl.Int64, "error": pl.String,
    "unknown_syscalls": pl.Int64,
}
assert set(STATS_SCHEMA) == {"source"} | {f.name for f in dataclasses.fields(IngestStats)}


@dataclass(frozen=True)
class IngestSummary:
    source: str
    traces_ok: int
    traces_failed: int
    events: int


class IngestFailed(Exception):
    pass


def _replace_rows(file, source: str, new: pl.DataFrame, schema: dict) -> None:
    if file.exists():
        old = pl.read_parquet(file).filter(pl.col("source") != source)
        new = pl.concat([old.select(list(schema)).cast(schema), new])
    new.write_parquet(file)


def ingest_source(
    source: Literal["adfa", "lidds", "local"], paths: Paths, cfg: Config,
    to_text: Callable | None = None,
) -> IngestSummary:
    root = paths.raw / source
    if not root.is_dir():
        raise IngestFailed(f"{source}: raw directory not found: {root}")
    paths.ensure()
    drop = cfg.non_syscall_events
    staging = paths.events / f".{source}.staging"
    shutil.rmtree(staging, ignore_errors=True)
    stage_paths = types.SimpleNamespace(events=staging)
    if source == "adfa":
        it = iter_adfa(root, load_i386_table())
    elif source == "lidds":
        it = iter_lidds(root, drop)
    elif source == "local":
        tt = to_text or functools.partial(scap_to_text, image=cfg.sysdig_image)
        it = iter_local(root, drop, tt, cfg.ingest_batch_lines,
                        functools.partial(write_trace_part, stage_paths))
    else:
        raise ValueError(f"unknown source: {source}")

    seen: set[str] = set()
    trace_rows: list[dict] = []
    stat_rows: list[dict] = []
    errors: list[str] = []
    ok = failed = events = 0
    try:
        for td in it:
            tid = td.stats.trace_id
            if tid in seen:
                raise IngestFailed(f"duplicate trace_id: {tid}")
            seen.add(tid)
            err = td.stats.error
            stat_rows.append({"source": source, **dataclasses.asdict(td.stats)})
            if err is None and (td.events is not None or td.parts_written > 0):
                if td.events is not None:
                    write_trace_events(stage_paths, td.events)
                    events += td.events.height
                else:
                    events += td.stats.final_events
                trace_rows.append({c: td.trace.get(c) for c in TRACE_COLUMNS})
                ok += 1
            elif err in SKIPPED_ERRORS:
                pass
            else:
                failed += 1
                errors.append(f"{tid}: {err or 'no events'}")

    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    if not stat_rows:
        shutil.rmtree(staging, ignore_errors=True)
        raise IngestFailed(f"{source}: no traces found under {root} "
                           "(wrong or mis-nested directory?); previous ingest left untouched")

    traces = pl.DataFrame(trace_rows, schema=TRACE_SCHEMA, strict=False)
    stats = pl.DataFrame(stat_rows, schema=STATS_SCHEMA)
    _replace_rows(paths.ingest_stats_file, source, stats, STATS_SCHEMA)
    total = ok + failed
    if total and failed / total > cfg.max_failed_trace_ratio:
        # R14: stats stay inspectable, but the new events/traces are not swapped in.
        shutil.rmtree(staging, ignore_errors=True)
        raise IngestFailed(
            f"{source}: failed ratio {failed / total:.3f} > {cfg.max_failed_trace_ratio} "
            f"({failed}/{total}); first errors: {errors[:3]}; previous events/traces kept"
        )
    _replace_rows(paths.traces_file, source, traces, TRACE_SCHEMA)
    final = paths.events / source
    shutil.rmtree(final, ignore_errors=True)
    if (staging / source).exists():
        (staging / source).replace(final)
    shutil.rmtree(staging, ignore_errors=True)
    pl.DataFrame(
        [{"source": s, **dataclasses.asdict(m)} for s, m in SOURCE_META.items()]
    ).write_parquet(paths.sources_file)

    return IngestSummary(source, ok, failed, events)
