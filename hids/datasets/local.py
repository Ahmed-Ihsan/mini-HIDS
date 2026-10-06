"""Local sysdig loader: `.scap` captures converted to text via podman, gated by manifest.

Lines are parsed and entry/exit-merged in bounded batches, so peak memory stays
proportional to the batch size rather than to the session length.
"""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from itertools import chain, islice
from pathlib import Path

import polars as pl

from hids.datasets.common import (
    TRACE_COLUMNS,
    IngestStats,
    TraceData,
    conform_events,
    make_trace_id,
)
from hids.datasets.merge import merge_entry_exit

# The leading "*" makes sysdig print every event, writing <NA> for unavailable fields.
# Without it sysdig silently skips any event lacking one of the fields: every enter
# event (no %evt.rawres) and ~13% of exits on a real desktop capture.
SYSDIG_FORMAT = (
    "*%evt.rawtime\t%proc.pid\t%thread.tid\t%proc.ppid\t%proc.name\t%proc.exepath"
    "\t%evt.type\t%evt.dir\t%evt.rawres"
)
_RAW_SCHEMA = {
    "timestamp": pl.Int64, "pid": pl.Int64, "tid": pl.Int64, "ppid": pl.Int64,
    "comm": pl.String, "exe": pl.String, "syscall": pl.String, "dir": pl.String,
    "ret": pl.Int64,
}


def _opt(s: str) -> str | None:
    return None if s in ("", "<NA>") else s


def parse_sysdig_line(line: str) -> dict | None:
    parts = line.rstrip("\r\n").split("\t")
    if len(parts) != 9:
        return None
    ts, pid, tid, ppid, comm, exe, syscall, direction, ret = (_opt(p) for p in parts)
    if ts is None or pid is None or tid is None or syscall is None or direction not in (">", "<"):
        return None
    try:
        return {
            "timestamp": int(ts), "pid": int(pid), "tid": int(tid),
            "ppid": None if ppid is None else int(ppid),
            "comm": comm, "exe": exe, "syscall": syscall, "dir": direction,
            "ret": None if ret is None else int(ret),
        }
    except ValueError:
        return None


def parse_sysdig_batch(
    lines: list[str], drop: frozenset[str] = frozenset(),
) -> tuple[pl.DataFrame, int, int]:
    """Vectorised twin of `parse_sysdig_line`. Returns (rows, n_malformed, n_dropped).

    Well-shaped (9-field) lines whose event type is in `drop` are removed before the
    field checks: some non-syscall events (e.g. `switch`) have no pid and would
    otherwise count as malformed. Every other line gets the line parser's acceptance
    rules; the line parser plus that type check remains the test oracle."""
    malformed = len(lines)
    s = pl.Series(lines, dtype=pl.String).str.strip_chars_end("\r\n")
    shaped = s.filter(s.str.count_matches("\t", literal=True) == 8)
    malformed -= shaped.len()
    if shaped.is_empty():
        return pl.DataFrame(schema=_RAW_SCHEMA), malformed, 0
    rows = pl.read_csv(
        io.StringIO("\n".join(shaped.to_list())), separator="\t", has_header=False,
        new_columns=list(_RAW_SCHEMA), quote_char=None,
        schema_overrides=dict.fromkeys(_RAW_SCHEMA, pl.String),
    )
    rows = rows.with_columns(
        pl.when(pl.col(c) == "<NA>").then(None).otherwise(pl.col(c)).alias(c)
        for c in _RAW_SCHEMA
    )
    n_dropped = 0
    if drop:
        n_shaped = rows.height
        rows = rows.filter(~pl.col("syscall").is_in(list(drop)).fill_null(False))
        n_dropped = n_shaped - rows.height
    str_ppid, str_ret = rows["ppid"].is_null(), rows["ret"].is_null()
    rows = rows.with_columns(
        pl.col(c).cast(pl.Int64, strict=False)
        for c in ("timestamp", "pid", "tid", "ppid", "ret")
    )
    good = (
        rows["timestamp"].is_not_null() & rows["pid"].is_not_null() & rows["tid"].is_not_null()
        & rows["syscall"].is_not_null() & rows["dir"].is_in([">", "<"])
        & (str_ppid | rows["ppid"].is_not_null()) & (str_ret | rows["ret"].is_not_null())
    )
    out = rows.filter(good).select(list(_RAW_SCHEMA))
    return out, malformed + rows.height - out.height, n_dropped


def _line_batches(lines: Iterable[str], batch_lines: int) -> Iterator[list[str]]:
    it = (line for line in lines if line.strip())
    while True:
        batch = list(islice(it, batch_lines))
        if not batch:
            return
        yield batch


def _hold_trailing_entries(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split off each tid's trailing row when it is an entry: it may pair with an exit
    in a later batch, so at most one row per tid is held back."""
    marked = rows.with_row_index("_pos")
    trailing = (
        marked.group_by("tid")
        .agg(pl.col("_pos").last(), last_dir=pl.col("dir").last())
        .filter(pl.col("last_dir") == ">")
    )
    held_pos = trailing["_pos"].to_list()
    held = marked.filter(pl.col("_pos").is_in(held_pos)).drop("_pos")
    return held, marked.filter(~pl.col("_pos").is_in(held_pos)).drop("_pos")


def iter_merged_batches(
    lines: Iterable[str], drop: frozenset[str], batch_lines: int,
) -> Iterator[tuple[pl.DataFrame, IngestStats]]:
    """Parse and entry/exit-merge `lines` in bounded batches.

    Yields (merged rows without `dir`, stats delta) per batch. Entries held back at a
    batch end are prepended to the next batch and, if still unpaired at end of stream,
    emitted as unmatched entries.
    """
    held: pl.DataFrame | None = None
    for batch in _line_batches(lines, batch_lines):
        rows, n_malformed, n_dropped = parse_sysdig_batch(batch, drop)
        delta = IngestStats("", malformed_lines=n_malformed, raw_events=rows.height + n_dropped,
                            non_syscall_dropped=n_dropped)
        if held is not None:
            rows = pl.concat([held, rows])
        held, rest = _hold_trailing_entries(rows)
        merged, ms = merge_entry_exit(rest)
        delta.merged_pairs, delta.unmatched_entries, delta.unmatched_exits = (
            ms.merged_pairs, ms.unmatched_entries, ms.unmatched_exits,
        )
        yield merged, delta
    if held is not None and held.height:
        merged, ms = merge_entry_exit(held)
        yield merged, IngestStats(
            "", merged_pairs=ms.merged_pairs, unmatched_entries=ms.unmatched_entries,
            unmatched_exits=ms.unmatched_exits,
        )


# How long a reader container gets to exit after SIGTERM before it is force-removed.
_STOP_TIMEOUT_S = 10.0


def sysdig_text(path: Path, image: str, fmt: str) -> Iterator[str]:
    # absolute: podman reads a relative "-v dir:..." source as a named volume
    path = Path(path).resolve()
    # named, so a reader that ignores SIGTERM can be force-removed (SIGKILL on the
    # podman client is not proxied to the container)
    name = f"hids-read-{uuid.uuid4().hex[:12]}"
    argv = ["podman", "run", "--rm", "--name", name, "--entrypoint", "sysdig",
            "-v", f"{path.parent}:/in:ro,Z", image,
            "-r", f"/in/{path.name}", "-p", fmt]
    # stderr goes to a file: a piped stderr nobody drains would block sysdig once full
    # errors="replace": stderr may echo raw process-name bytes; never mask the failure
    with tempfile.TemporaryFile("w+", errors="replace") as err:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=err, text=True,
                                errors="replace")
        try:
            for line in proc.stdout:
                yield line.rstrip("\n")
            rc = proc.wait()
        finally:
            if proc.returncode is None:  # consumer stopped early: stop the container
                proc.terminate()
                try:
                    proc.wait(timeout=_STOP_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    subprocess.run(["podman", "rm", "-f", name], capture_output=True)
                    proc.kill()
                    proc.wait()
            proc.stdout.close()
        if rc != 0:
            err.seek(0)
            raise RuntimeError(f"sysdig failed for {path}: {err.read()}")


def scap_to_text(path: Path, image: str) -> Iterator[str]:
    yield from sysdig_text(path, image, SYSDIG_FORMAT)


def _read_manifest(session: Path) -> dict | None:
    try:
        m = json.loads((session / "manifest.json").read_text())
        if (m.get("validation") or {}).get("status") != "valid":
            return None
        start = datetime.fromisoformat(m["start_time"])
        end = datetime.fromisoformat(m["end_time"])
        return {"duration_s": (end - start).total_seconds()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def iter_local(
    root: Path, drop: frozenset[str], to_text: Callable[[Path], Iterable[str]],
    batch_lines: int, write_part: Callable[[pl.DataFrame, int], Path],
) -> Iterator[TraceData]:
    root = Path(root)
    for sdir in sorted(p for p in root.glob("session_*") if p.is_dir()):
        sid = sdir.name
        tid_ = make_trace_id("local", "local", sid)
        stats = IngestStats(trace_id=tid_)
        trace = dict.fromkeys(TRACE_COLUMNS)
        trace.update(
            trace_id=tid_, source="local", scenario="local", session_id=sid,
            source_file=f"local/{sid}/", native_split=None, kind="normal",
        )
        manifest = _read_manifest(sdir)
        if manifest is None:
            stats.error = "invalid_session"
            yield TraceData(None, trace, stats)
            continue
        trace["duration_s"] = manifest["duration_s"]

        lines = chain.from_iterable(
            to_text(cap) for cap in sorted(sdir.glob("capture-*.scap*")))
        n_events = 0
        start_ts: int | None = None
        parts_written = 0
        for merged, delta in iter_merged_batches(lines, drop, batch_lines):
            stats.raw_events += delta.raw_events
            stats.non_syscall_dropped += delta.non_syscall_dropped
            stats.malformed_lines += delta.malformed_lines
            stats.merged_pairs += delta.merged_pairs
            stats.unmatched_entries += delta.unmatched_entries
            stats.unmatched_exits += delta.unmatched_exits
            if merged.is_empty():
                continue
            df = merged.with_columns(
                event_idx=pl.int_range(n_events, n_events + merged.height, dtype=pl.Int64),
                label=pl.lit(0, pl.Int8), attack_type=pl.lit(None, pl.String),
                label_source=pl.lit("assumed_normal_local"),
                source=pl.lit("local"), scenario=pl.lit("local"), session_id=pl.lit(sid),
                trace_id=pl.lit(tid_), source_file=pl.lit(trace["source_file"]),
            )
            n_events += merged.height
            batch_min = merged["timestamp"].min()
            start_ts = batch_min if start_ts is None else min(start_ts, batch_min)
            write_part(conform_events(df), parts_written)
            parts_written += 1
        stats.final_events = n_events
        trace["n_events"] = n_events
        if n_events == 0:
            stats.error = "empty_trace"
            yield TraceData(None, trace, stats)
            continue
        trace["start_ts"] = int(start_ts)
        yield TraceData(None, trace, stats, parts_written=parts_written)
