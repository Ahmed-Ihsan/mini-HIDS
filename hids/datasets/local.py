"""Local sysdig loader: `.scap` captures converted to text via podman, gated by manifest."""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from pathlib import Path

import polars as pl

from hids.datasets.common import (
    TRACE_COLUMNS,
    IngestStats,
    TraceData,
    conform_events,
    make_trace_id,
)
from hids.datasets.merge import filter_non_syscall, merge_entry_exit

SYSDIG_FORMAT = (
    "%evt.rawtime\t%proc.pid\t%thread.tid\t%proc.ppid\t%proc.name\t%proc.exepath"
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


def sysdig_text(path: Path, image: str, fmt: str) -> Iterator[str]:
    path = Path(path)
    argv = ["podman", "run", "--rm", "--entrypoint", "sysdig",
            "-v", f"{path.parent}:/in:ro,Z", image,
            "-r", f"/in/{path.name}", "-p", fmt]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in proc.stdout:
        yield line.rstrip("\n")
    err = proc.stderr.read()
    if proc.wait() != 0:
        raise RuntimeError(f"sysdig failed for {path}: {err}")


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
    root: Path, drop: frozenset[str], to_text: Callable[[Path], Iterable[str]]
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

        rows = []
        for cap in sorted(sdir.glob("capture-*.scap*")):
            for line in to_text(cap):
                if not line.strip():
                    continue
                p = parse_sysdig_line(line)
                if p is None:
                    stats.malformed_lines += 1
                else:
                    rows.append(p)
        stats.raw_events = len(rows)

        raw = pl.DataFrame(
            {c: [r[c] for r in rows] for c in _RAW_SCHEMA}, schema=_RAW_SCHEMA
        )
        df, stats.non_syscall_dropped = filter_non_syscall(raw, drop)
        df, ms = merge_entry_exit(df)
        stats.merged_pairs, stats.unmatched_entries, stats.unmatched_exits = (
            ms.merged_pairs, ms.unmatched_entries, ms.unmatched_exits,
        )
        stats.final_events = df.height
        trace["n_events"] = df.height
        if df.height == 0:
            stats.error = "empty_trace"
            yield TraceData(None, trace, stats)
            continue

        df = df.sort("timestamp", maintain_order=True)
        trace["start_ts"] = int(df["timestamp"][0])
        df = df.with_row_index("event_idx").with_columns(
            pl.col("event_idx").cast(pl.Int64),
            label=pl.lit(0, pl.Int8), attack_type=pl.lit(None, pl.String),
            label_source=pl.lit("assumed_normal_local"),
            source=pl.lit("local"), scenario=pl.lit("local"), session_id=pl.lit(sid),
            trace_id=pl.lit(tid_), source_file=pl.lit(trace["source_file"]),
        )
        yield TraceData(conform_events(df), trace, stats)
