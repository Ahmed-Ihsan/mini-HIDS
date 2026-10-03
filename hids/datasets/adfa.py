"""ADFA-LD loader: space-separated i386 syscall number traces."""
from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from pathlib import Path

import polars as pl

from hids.datasets.common import (
    TRACE_COLUMNS,
    IngestStats,
    TraceData,
    VerifyReport,
    conform_events,
    make_trace_id,
)

DEFAULT_TABLE = Path(__file__).resolve().parents[2] / "configs" / "syscalls_i386.csv"
_RUN_RE = re.compile(r"^(.+)_(\d+)$")
_INT_RE = re.compile(r"^\d+$")


def load_i386_table(path: Path | None = None) -> dict[int, str]:
    with open(path or DEFAULT_TABLE, newline="") as f:
        return {int(r["number"]): r["name"] for r in csv.DictReader(f)}


def _files(root: Path) -> list[tuple[Path, str, str | None, str | None, int | None]]:
    """(path, kind, native_split, family, run) in sorted path order."""
    out = []
    for sub, split in (("Training_Data_Master", "training"), ("Validation_Data_Master", "validation")):
        for p in sorted((root / sub).glob("*.txt")):
            out.append((p, "normal", split, None, None))
    for d in sorted((root / "Attack_Data_Master").glob("*")):
        if not d.is_dir():
            continue
        m = _RUN_RE.match(d.name)
        fam, run = (m.group(1), int(m.group(2))) if m else (d.name, None)
        for p in sorted(d.glob("*.txt")):
            out.append((p, "attack", None, fam, run))
    return out


def iter_adfa(root: Path, table: dict[int, str]) -> Iterator[TraceData]:
    root = Path(root)
    for path, kind, split, fam, run in _files(root):
        sid = path.stem
        tid = make_trace_id("adfa", "adfa", sid)
        stats = IngestStats(trace_id=tid)
        names: list[str] = []
        for tok in path.read_text().split():
            if not _INT_RE.match(tok):
                stats.malformed_lines += 1
                continue
            n = int(tok)
            if n not in table:
                stats.unknown_syscalls += 1
            names.append(table.get(n, f"unknown_{n}"))
        stats.raw_events = stats.final_events = len(names)
        trace = dict.fromkeys(TRACE_COLUMNS)
        trace.update(
            trace_id=tid, source="adfa", scenario="adfa", session_id=sid,
            source_file="adfa/" + path.relative_to(root).as_posix(),
            native_split=split, kind=kind, group=fam, run=run, n_events=len(names),
        )
        if not names:
            stats.error = "empty_trace"
            yield TraceData(None, trace, stats)
            continue
        is_attack = kind == "attack"
        df = pl.DataFrame({
            "event_idx": list(range(len(names))),
            "syscall": names,
        }).with_columns(
            source=pl.lit("adfa"), scenario=pl.lit("adfa"), session_id=pl.lit(sid),
            trace_id=pl.lit(tid), source_file=pl.lit(trace["source_file"]),
            label=pl.lit(1 if is_attack else 0),
            attack_type=pl.lit(fam),
            label_source=pl.lit("dataset_trace"),
        )
        yield TraceData(conform_events(df), trace, stats)


def verify_adfa(root: Path) -> VerifyReport:
    root = Path(root)
    problems: list[str] = []
    for sub in ("Training_Data_Master", "Validation_Data_Master", "Attack_Data_Master"):
        if not (root / sub).is_dir():
            problems.append(f"missing directory: {sub}")
    files = _files(root) if not problems else []
    counts = {
        "training": sum(1 for f in files if f[2] == "training"),
        "validation": sum(1 for f in files if f[2] == "validation"),
        "attack_traces": sum(1 for f in files if f[1] == "attack"),
        "attack_runs": len({(f[3], f[4]) for f in files if f[1] == "attack"}),
        "attack_families": len({f[3] for f in files if f[1] == "attack"}),
    }
    if not problems:
        for k in ("training", "validation", "attack_traces"):
            if counts[k] == 0:
                problems.append(f"no {k} traces found")
    return VerifyReport(ok=not problems, counts=counts, problems=problems)
