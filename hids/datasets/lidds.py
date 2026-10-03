"""LID-DS 2021 loader: zips of sysdig-style `.sc` text plus `.json` metadata.

`.sc` field order (official loader, SyscallSplitPart): 0 timestamp(ns), 1 user_id,
2 process_id, 3 process_name, 4 thread_id, 5 syscall_name, 6 direction, 7+ params.
"""
from __future__ import annotations

import ast
import json
import re
import zipfile
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import polars as pl

from hids.datasets.common import (
    TRACE_COLUMNS,
    IngestStats,
    TraceData,
    VerifyReport,
    conform_events,
    make_trace_id,
)
from hids.datasets.merge import filter_non_syscall, merge_entry_exit

_RES_RE = re.compile(r"(?:^|\s)res=(-?\d+)")
_SECONDS_LIMIT = 1e12
_RAW_SCHEMA = {
    "timestamp": pl.Int64, "pid": pl.Int64, "comm": pl.String, "tid": pl.Int64,
    "syscall": pl.String, "dir": pl.String, "ret": pl.Int64,
}


class ScLine(NamedTuple):
    timestamp: int
    pid: int
    comm: str
    tid: int
    syscall: str
    dir: str
    ret: int | None


def parse_sc_line(line: str) -> ScLine | None:
    parts = line.split(maxsplit=7)
    if len(parts) < 7 or parts[6] not in (">", "<"):
        return None
    try:
        ts, pid, tid = int(parts[0]), int(parts[2]), int(parts[4])
    except ValueError:
        return None
    ret = None
    if len(parts) > 7:
        m = _RES_RE.search(parts[7])
        if m:
            ret = int(m.group(1))
    return ScLine(ts, pid, parts[3], tid, parts[5], parts[6], ret)


def read_metadata(raw: str) -> dict:
    try:
        return json.loads(raw)
    except ValueError:
        return ast.literal_eval(raw)


def exploit_start_ns(meta: dict) -> int | None:
    if not meta.get("exploit"):
        return None
    entries = (meta.get("time") or {}).get("exploit") or []
    vals = [e["absolute"] for e in entries if isinstance(e, dict) and e.get("absolute") is not None]
    if not vals:
        return None
    ns = [int(round(v * 1e9)) if v < _SECONDS_LIMIT else int(v) for v in vals]
    return min(ns)


def _recordings(root: Path) -> list[tuple[Path, str, str, str]]:
    """(zip, scenario, native_split, sub) sorted; sub is '' except under test/."""
    out = []
    for sdir in sorted(p for p in root.glob("*") if p.is_dir()):
        for split in ("training", "validation"):
            out += [(z, sdir.name, split, "") for z in sorted((sdir / split).glob("*.zip"))]
        for sub in sorted(p for p in (sdir / "test").glob("*") if p.is_dir()):
            out += [(z, sdir.name, "test", sub.name) for z in sorted(sub.glob("*.zip"))]
    return out


def iter_lidds(root: Path, drop: frozenset[str]) -> Iterator[TraceData]:
    root = Path(root)
    for path, scenario, split, _sub in _recordings(root):
        sid = path.stem
        tid_ = make_trace_id("lidds", scenario, sid)
        stats = IngestStats(trace_id=tid_)
        trace = dict.fromkeys(TRACE_COLUMNS)
        trace.update(
            trace_id=tid_, source="lidds", scenario=scenario, session_id=sid,
            source_file="lidds/" + path.relative_to(root).as_posix(),
            native_split=split, kind="normal",
        )
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                sc = next((n for n in names if n.endswith(".sc")), None)
                js = next((n for n in names if n.endswith(".json")), None)
                missing = [f"{sid}.sc"] if sc is None else []
                missing += [f"{sid}.json"] if js is None else []
                if missing:
                    stats.error = f"missing_member: {missing[0]}"
                    yield TraceData(None, trace, stats)
                    continue
                sc_text = z.read(sc).decode("utf-8", errors="replace")
                meta_raw = z.read(js).decode("utf-8", errors="replace")
        except (zipfile.BadZipFile, OSError, EOFError, zlib.error) as e:
            stats.error = f"bad_zip: {e}"
            yield TraceData(None, trace, stats)
            continue
        try:
            meta = read_metadata(meta_raw)
            if not isinstance(meta, dict):
                raise ValueError("metadata is not an object")
            start = exploit_start_ns(meta)
        except (ValueError, SyntaxError, TypeError, KeyError, MemoryError, RecursionError) as e:
            stats.error = f"bad_metadata: {e}"
            yield TraceData(None, trace, stats)
            continue

        rows = []
        for line in sc_text.splitlines():
            if not line.strip():
                continue
            p = parse_sc_line(line)
            if p is None:
                stats.malformed_lines += 1
            else:
                rows.append(p)
        stats.raw_events = len(rows)

        is_attack = bool(meta.get("exploit"))
        trace["kind"] = "attack" if is_attack else "normal"
        trace["group"] = scenario if is_attack else None
        trace["exploit_start_ts"] = start

        raw = pl.DataFrame(
            {c: [getattr(r, c) for r in rows] for c in _RAW_SCHEMA},
            schema=_RAW_SCHEMA,
        )
        df, stats.non_syscall_dropped = filter_non_syscall(raw, drop)
        df, ms = merge_entry_exit(df)
        df = df.sort("timestamp", maintain_order=True)
        stats.merged_pairs, stats.unmatched_entries, stats.unmatched_exits = (
            ms.merged_pairs, ms.unmatched_entries, ms.unmatched_exits,
        )
        stats.final_events = df.height
        trace["n_events"] = df.height
        if df.height == 0:
            stats.error = "empty_trace"
            yield TraceData(None, trace, stats)
            continue

        df = df.with_row_index("event_idx").with_columns(pl.col("event_idx").cast(pl.Int64))
        if is_attack:
            label = (
                (pl.col("timestamp") >= start).cast(pl.Int8) if start is not None else pl.lit(0, pl.Int8)
            )
            df = df.with_columns(label=label).with_columns(
                attack_type=pl.when(pl.col("label") == 1).then(pl.lit(scenario)),
                label_source=pl.lit("exploit_time"),
            )
            if start is not None:
                hit = df.filter(pl.col("timestamp") >= start)
                trace["exploit_start_idx"] = int(hit["event_idx"][0]) if hit.height else None
        else:
            df = df.with_columns(
                label=pl.lit(0, pl.Int8), attack_type=pl.lit(None, pl.String),
                label_source=pl.lit("dataset_recording"),
            )
        first, last = int(df["timestamp"][0]), int(df["timestamp"][-1])
        trace["start_ts"] = first
        trace["duration_s"] = (last - first) / 1e9
        df = df.with_columns(
            source=pl.lit("lidds"), scenario=pl.lit(scenario), session_id=pl.lit(sid),
            trace_id=pl.lit(tid_), source_file=pl.lit(trace["source_file"]),
        )
        yield TraceData(conform_events(df), trace, stats)


def verify_lidds(root: Path) -> VerifyReport:
    root = Path(root)
    recs = _recordings(root) if root.is_dir() else []
    counts: dict[str, int] = {}
    problems: list[str] = []
    if not recs:
        problems.append("no LID-DS recordings found")
    for _z, scen, split, sub in recs:
        key = f"{scen}/{split}" if split != "test" else f"{scen}/test_{'normal' if sub == 'normal' else 'attack'}"
        counts[key] = counts.get(key, 0) + 1
    for scen in sorted({r[1] for r in recs}):
        for k in ("training", "validation", "test_normal", "test_attack"):
            if counts.setdefault(f"{scen}/{k}", 0) == 0:
                problems.append(f"{scen}: no {k} recordings")
    return VerifyReport(ok=not problems, counts=counts, problems=problems)
