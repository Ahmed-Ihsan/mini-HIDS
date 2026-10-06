import json
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from hids.config import load_config
from hids.datasets import local
from hids.datasets.common import read_events
from hids.datasets.ingest import ingest_source
from hids.datasets.local import (
    SYSDIG_FORMAT,
    iter_local,
    iter_merged_batches,
    parse_sysdig_batch,
    parse_sysdig_line,
    scap_to_text,
)
from hids.datasets.merge import merge_entry_exit
from hids.paths import Paths
from tests.fixtures.synthetic import fake_scap_text

BATCH_LINES = 1_000_000


def fake_popen(out=(), rc=0, err="", calls=None):
    """subprocess.Popen stand-in for `sysdig_text`: yields `out` lines, writes `err`
    to the stderr file and exits with `rc`; records argv and terminate() in `calls`."""
    calls = {} if calls is None else calls

    class FakeStdout:
        def __init__(self):
            self.it, self.closed = iter(out), False

        def __iter__(self):
            return self.it

        def close(self):
            self.closed = True

    class FakePopen:
        def __init__(self, argv, stderr=None, **kw):
            calls["argv"], calls["terminated"] = argv, False
            self.stdout, self.returncode = FakeStdout(), None
            calls["stdout"] = self.stdout
            stderr.write(err)

        def wait(self, timeout=None):
            self.returncode = rc
            return rc

        def terminate(self):
            calls["terminated"] = True

    return FakePopen


def real_popen(monkeypatch, script):
    """Run `script` under bash in place of the podman reader (real pipes and signals);
    `podman rm` becomes a no-op. Returns (argv calls, started processes)."""
    real, calls, procs = subprocess.Popen, [], []

    def popen(argv, **kw):
        calls.append(argv)
        if argv[:2] == ["podman", "rm"]:
            argv = ["true"]
        elif argv[0] == "podman":
            argv = ["bash", "-c", script]
        proc = real(argv, **kw)
        procs.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    return calls, procs


def is_dropped_line(line, drop):
    """Oracle for the batch parser's type check: a 9-field line of a dropped type."""
    parts = line.rstrip("\r\n").split("\t")
    return len(parts) == 9 and parts[6] in drop


class PartSink:
    """write_part stand-in collecting the written parts in memory."""

    def __init__(self):
        self.frames = []

    def __call__(self, df: pl.DataFrame, part: int) -> Path:
        self.frames.append(df)
        return Path(f"part-{part:05d}.parquet")


def write_session(root, name, status="valid"):
    d = root / name
    d.mkdir(parents=True)
    (d / "capture-000.scap").write_bytes(b"")
    if status is not None:
        t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=2)))
        (d / "manifest.json").write_text(json.dumps({
            "start_time": t0.isoformat(),
            "end_time": (t0 + timedelta(minutes=30)).isoformat(),
            "validation": {"status": status},
        }))


def fake_to_text(lines):
    return lambda path: iter(lines)


def test_parse_line():
    d = parse_sysdig_line("1700000000000000000\t10\t11\t1\tbash\t/usr/bin/bash\tread\t<\t5")
    assert d == {"timestamp": 1700000000000000000, "pid": 10, "tid": 11, "ppid": 1, "comm": "bash",
                 "exe": "/usr/bin/bash", "syscall": "read", "dir": "<", "ret": 5}


def test_na_fields_become_null():
    d = parse_sysdig_line("1\t2\t2\t<NA>\tkworker/0:1\t<NA>\tread\t>\t<NA>")
    assert d["ppid"] is None and d["exe"] is None and d["ret"] is None


def test_malformed_line_is_none():
    assert parse_sysdig_line("1\t2\tread") is None
    assert parse_sysdig_line("x\t2\t2\t1\tb\t/b\tread\t>\t") is None


def test_parse_sysdig_batch_matches_line_parser():
    lines = [
        "1\t2\t3\t4\tbash\t/bin/bash\tread\t>\t5",
        "6\t7\t8\t<NA>\tkworker/0:1\t<NA>\twrite\t<\t<NA>",
        "only\tthree\tfields",
        "1\t2\t3\t4\tb\t/b\tread\t>",
        "1\t2\t3\t4\tb\t/b\tread\t>\t1\t9",
        "x\t2\t3\t4\tb\t/b\tread\t>\t1",
        "1\t2\t3\t4\tb\t/b\tread\tx\t1",
        "1\t2\t3\tnan\tb\t/b\tread\t>\t1",
        "1\t2\t3\t4\tb\t/b\tread\t>\t",
        "\t\t\t\t\t\t\t\t",
        "9\t<NA>\t0\t<NA>\t<NA>\t<NA>\tswitch\t>\t<NA>",
        "9\t1\t1\t0\tb\t/b\tprocexit\t>\t<NA>",
        "9\t1\t1\t0\tb\t/b\tswitch\t>",
    ]
    for drop in (frozenset(), frozenset({"switch", "procexit"})):
        rows, n_malformed, n_dropped = parse_sysdig_batch(lines, drop)
        kept = [ln for ln in lines if not is_dropped_line(ln, drop)]
        parsed = [d for ln in kept if (d := parse_sysdig_line(ln)) is not None]
        expected = pl.DataFrame({c: [r[c] for r in parsed] for c in local._RAW_SCHEMA},
                                schema=local._RAW_SCHEMA)
        assert n_malformed == sum(parse_sysdig_line(ln) is None for ln in kept)
        assert n_dropped == len(lines) - len(kept)
        assert_frame_equal(rows, expected)


def test_valid_session_ingested(tmp_path):
    write_session(tmp_path, "session_001", status="valid")
    sink = PartSink()
    td = next(iter_local(tmp_path, frozenset(), fake_to_text([
        "100\t1\t1\t0\tbash\t/usr/bin/bash\tread\t>\t", "105\t1\t1\t0\tbash\t/usr/bin/bash\tread\t<\t3"]),
        BATCH_LINES, sink))
    events = pl.concat(sink.frames)
    assert events.select("syscall", "ret", "label_source").rows() == [("read", 3, "assumed_normal_local")]
    assert td.events is None and td.parts_written == 1
    assert td.trace["duration_s"] == 1800.0 and td.trace["start_ts"] == 100
    assert td.trace["n_events"] == 1 and td.trace["scenario"] == "local"
    assert td.trace["source_file"] == "local/session_001/"


def test_malformed_counted_and_empty_trace(tmp_path):
    write_session(tmp_path, "session_001")
    td = next(iter_local(tmp_path, frozenset(), fake_to_text(["garbage", ""]), BATCH_LINES, PartSink()))
    assert td.events is None and td.stats.error == "empty_trace" and td.parts_written == 0
    assert td.stats.malformed_lines == 1


def test_drop_set_and_multiple_files(tmp_path):
    write_session(tmp_path, "session_001")
    (tmp_path / "session_001" / "capture-001.scap").write_bytes(b"")
    seen = []

    def to_text(p):
        seen.append(p.name)
        return iter(["1\t1\t1\t0\tb\t/b\tread\t>\t", "2\t1\t1\t0\tb\t/b\tread\t<\t0",
                     "3\t1\t1\t0\tb\t/b\tswitch\t>\t"])
    sink = PartSink()
    td = next(iter_local(tmp_path, frozenset({"switch"}), to_text, BATCH_LINES, sink))
    assert seen == ["capture-000.scap", "capture-001.scap"]
    assert pl.concat(sink.frames).height == 2 and td.stats.non_syscall_dropped == 2


@pytest.mark.parametrize("status", ["invalid", None])
def test_invalid_or_missing_manifest_skipped(tmp_path, status):
    write_session(tmp_path, "session_002", status=status)
    td = next(iter_local(tmp_path, frozenset(), fake_to_text([]), BATCH_LINES, PartSink()))
    assert td.events is None and td.stats.error == "invalid_session"


def test_scap_to_text_command(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(subprocess, "Popen", fake_popen(["a\n", "b\n"], calls=calls))
    out = list(scap_to_text(tmp_path / "capture-000.scap", "img:1"))
    assert out == ["a", "b"]
    assert not calls["terminated"] and calls["stdout"].closed
    argv = calls["argv"]
    assert argv[3] == "--name" and argv[4].startswith("hids-read-")
    del argv[3:5]  # random per call
    assert argv == ["podman", "run", "--rm", "--entrypoint", "sysdig",
                             "-v", f"{tmp_path}:/in:ro,Z", "img:1",
                             "-r", "/in/capture-000.scap", "-p", SYSDIG_FORMAT]


def test_scap_to_text_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "Popen", fake_popen(rc=2, err="boom"))
    with pytest.raises(RuntimeError, match="boom"):
        list(scap_to_text(tmp_path / "c.scap", "img"))


def _ev(ts, sc, tid=1):
    return [f"{ts}\t1\t{tid}\t0\tb\t/b\t{sc}\t>\t", f"{ts + 1}\t1\t{tid}\t0\tb\t/b\t{sc}\t<\t0"]


def test_event_idx_follows_stream_order_and_start_ts_is_min(tmp_path):
    write_session(tmp_path, "session_001")
    sink = PartSink()
    td = next(iter_local(tmp_path, frozenset(),
                         fake_to_text(_ev(500, "write") + _ev(100, "read")), BATCH_LINES, sink))
    events = pl.concat(sink.frames)
    assert events.select("event_idx", "syscall").rows() == [(0, "write"), (1, "read")]
    assert td.trace["start_ts"] == 100


def test_interleaved_capture_files(tmp_path):
    write_session(tmp_path, "session_001")
    (tmp_path / "session_001" / "capture-001.scap").write_bytes(b"")
    data = {"capture-000.scap": _ev(100, "a") + _ev(300, "c"),
            "capture-001.scap": _ev(200, "b") + _ev(400, "d")}
    sink = PartSink()
    td = next(iter_local(tmp_path, frozenset(), lambda p: iter(data[p.name]), BATCH_LINES, sink))
    assert pl.concat(sink.frames)["syscall"].to_list() == ["a", "c", "b", "d"]
    assert pl.concat(sink.frames)["event_idx"].to_list() == [0, 1, 2, 3]
    assert td.trace["start_ts"] == 100


def test_equal_timestamps_keep_original_order(tmp_path):
    write_session(tmp_path, "session_001")
    lines = [f"100\t1\t{t}\t0\tb\t/b\t{sc}\t>\t" for t, sc in [(1, "x"), (2, "y"), (3, "z")]]
    sink = PartSink()
    td = next(iter_local(tmp_path, frozenset(), fake_to_text(lines), BATCH_LINES, sink))
    assert td.trace["n_events"] == 3
    assert pl.concat(sink.frames)["syscall"].to_list() == ["x", "y", "z"]


def _other_exit(i, ts):
    return f"{ts}\t1\t{100 + i}\t0\tb\t/b\tread\t<\t0"


def test_pair_split_across_batches_merges_once():
    lines = [
        "1\t1\t7\t0\tb\t/b\tpoll\t>\t",
        *(_other_exit(i, 2 + i) for i in range(3)),
        *(_other_exit(i, 10 + i) for i in range(3)),
        "20\t1\t7\t0\tb\t/b\tpoll\t<\t1",
        *(_other_exit(i, 30 + i) for i in range(2)),
    ]
    frames, pairs, entries = [], 0, 0
    for df, delta in iter_merged_batches(lines, frozenset(), 4):
        frames.append(df)
        pairs += delta.merged_pairs
        entries += delta.unmatched_entries
    merged = pl.concat(frames)
    poll = merged.filter((pl.col("tid") == 7) & (pl.col("syscall") == "poll"))
    assert poll.height == 1 and poll["ret"][0] == 1 and poll["timestamp"][0] == 1
    assert merged.height == 9 and "dir" not in merged.columns
    assert (pairs, entries) == (1, 0)


def _mixed_session_lines(n=300):
    vocab = ["read", "write", "openat", "close", "poll", "brk"]
    lines = []
    pending = {}
    for i in range(n):
        tid = 1 + i % 6
        ts = 1_700_000_000_000_000_000 + i * 1_000
        if tid in pending:
            sc, entry_ts = pending.pop(tid)
            lines.append(f"{entry_ts + 500}\t1\t{tid}\t0\tb\t/b\t{sc}\t<\t7")
            continue
        sc = "switch" if i % 17 == 0 else vocab[i % len(vocab)]
        if i == 150:
            lines.append("garbage")
        if sc == "switch":  # as sysdig prints it: no pid, ppid, comm, exe
            lines.append(f"{ts}\t<NA>\t{tid}\t<NA>\t<NA>\t<NA>\tswitch\t>\t<NA>")
        else:
            lines.append(f"{ts}\t1\t{tid}\t0\tb\t/b\t{sc}\t>\t")
        if sc != "switch":
            if i % 9 == 0:
                pending[tid] = (sc, ts)
            else:
                lines.append(f"{ts + 100}\t1\t{tid}\t0\tb\t/b\t{sc}\t<\t{i}")
    return lines


def _in_memory_reference(lines, drop):
    nonblank = [ln for ln in lines if ln.strip()]
    kept_lines = [ln for ln in nonblank if not is_dropped_line(ln, drop)]
    n_dropped = len(nonblank) - len(kept_lines)
    parsed = [d for ln in kept_lines if (d := parse_sysdig_line(ln))]
    kept = pl.DataFrame({c: [r[c] for r in parsed] for c in local._RAW_SCHEMA},
                        schema=local._RAW_SCHEMA)
    merged, ms = merge_entry_exit(kept)
    return {
        "raw_events": kept.height + n_dropped,
        "non_syscall_dropped": n_dropped,
        "malformed_lines": sum(parse_sysdig_line(ln) is None for ln in kept_lines),
        "merged_pairs": ms.merged_pairs,
        "unmatched_entries": ms.unmatched_entries,
        "unmatched_exits": ms.unmatched_exits,
        "final_events": merged.height,
    }, merged


@pytest.mark.parametrize("batch_lines", [7, 50, 10_000])
def test_streaming_equals_in_memory(batch_lines):
    lines = _mixed_session_lines()
    drop = frozenset({"switch"})
    expected_stats, expected = _in_memory_reference(lines, drop)
    frames = []
    totals = dict.fromkeys(("raw_events", "non_syscall_dropped", "malformed_lines",
                            "merged_pairs", "unmatched_entries", "unmatched_exits"), 0)
    for df, delta in iter_merged_batches(lines, drop, batch_lines):
        frames.append(df)
        for k in totals:
            totals[k] += getattr(delta, k)
    got = pl.concat(frames)
    assert totals == {k: expected_stats[k] for k in totals}
    assert got.height == expected_stats["final_events"]
    cols = ["tid", "syscall", "ret", "timestamp"]
    for tid in sorted(got["tid"].unique().to_list()):
        assert (got.filter(pl.col("tid") == tid).select(cols).rows()
                == expected.filter(pl.col("tid") == tid).select(cols).rows())


def test_trailing_entry_at_eof_is_unmatched():
    lines = ["1\t1\t1\t0\tb\t/b\tread\t>\t", "2\t1\t1\t0\tb\t/b\tread\t<\t0",
             "3\t1\t9\t0\tb\t/b\tpoll\t>\t"]
    batches = list(iter_merged_batches(lines, frozenset(), 10))
    assert [df.height for df, _ in batches] == [1, 1]
    assert batches[0][1].merged_pairs == 1
    tail_df, tail = batches[-1]
    assert tail_df["tid"][0] == 9 and tail_df["syscall"][0] == "poll" and tail_df["ret"][0] is None
    assert (tail.merged_pairs, tail.unmatched_entries, tail.unmatched_exits) == (0, 1, 0)


def test_local_ingest_writes_parts(tmp_path):
    p = Paths(tmp_path)
    p.ensure()
    write_session(p.raw / "local", "session_001")
    write_session(p.raw / "local", "session_002")
    s = ingest_source("local", p, load_config(ingest_batch_lines=50), to_text=fake_scap_text)
    assert (s.traces_ok, s.traces_failed) == (2, 0) and s.events == 2 * 300
    ev_dir = p.events / "local" / "local"
    parts = sorted(ev_dir.glob("session_001.part-*.parquet"))
    assert len(parts) > 1 and not (ev_dir / "session_001.parquet").exists()
    sid_events = pl.read_parquet([str(f) for f in parts])
    assert sid_events["event_idx"].to_list() == list(range(300))
    assert sid_events["trace_id"].n_unique() == 1
    traces = pl.read_parquet(p.traces_file).sort("session_id")
    assert traces["n_events"].to_list() == [300, 300]
    per_trace = (read_events(p, source="local").collect()
                 .group_by("trace_id")
                 .agg(pl.col("event_idx").min().alias("lo"), pl.col("event_idx").max().alias("hi"),
                      pl.col("event_idx").n_unique().alias("n_unique"), n=pl.len())
                 .sort("trace_id"))
    assert per_trace["lo"].to_list() == [0, 0] and per_trace["hi"].to_list() == [299, 299]
    assert per_trace["n"].to_list() == [300, 300]
    assert (per_trace["n"] == per_trace["n_unique"]).all()


def test_sysdig_text_mounts_absolute_dir(monkeypatch, tmp_path):
    """A relative capture path must not reach podman: `-v data/raw/...:/in` would be
    parsed as a named volume and fail."""
    calls = {}
    monkeypatch.setattr(subprocess, "Popen", fake_popen(calls=calls))
    (tmp_path / "sess").mkdir()
    monkeypatch.chdir(tmp_path)
    list(scap_to_text(Path("sess") / "capture-000.scap.gz", "img:1"))
    mount = calls["argv"][calls["argv"].index("-v") + 1]
    assert mount == f"{(tmp_path / 'sess').resolve()}:/in:ro,Z"


def test_sysdig_text_stops_process_when_consumer_stops(monkeypatch, tmp_path):
    """An abandoned reader (e.g. a write_part error) must not leave podman running."""
    calls = {}
    monkeypatch.setattr(subprocess, "Popen", fake_popen(["a\n", "b\n"], calls=calls))
    gen = scap_to_text(tmp_path / "c.scap", "img")
    assert next(gen) == "a"
    gen.close()
    assert calls["terminated"] and calls["stdout"].closed


def test_sysdig_text_survives_stderr_flood(monkeypatch, tmp_path):
    """1 MiB of stderr before any stdout: a piped, undrained stderr would deadlock."""
    real_popen(monkeypatch, 'head -c 1048576 /dev/zero | tr "\\0" x >&2; echo a; echo b')
    out = []
    t = threading.Thread(target=lambda: out.extend(scap_to_text(tmp_path / "c.scap", "img")),
                         daemon=True)
    t.start()
    t.join(30)
    assert not t.is_alive(), "sysdig_text deadlocked on a full stderr"
    assert out == ["a", "b"]


def test_sysdig_text_terminates_abandoned_reader(monkeypatch, tmp_path):
    calls, procs = real_popen(monkeypatch, "exec yes line")
    gen = scap_to_text(tmp_path / "c.scap", "img")
    assert [next(gen), next(gen)] == ["line", "line"]
    gen.close()
    assert procs[0].returncode < 0  # stopped by a signal
    assert not any(c[:2] == ["podman", "rm"] for c in calls)


def test_sysdig_text_force_removes_reader_ignoring_sigterm(monkeypatch, tmp_path):
    """SIGKILL on the podman client is not proxied: the named container is removed."""
    monkeypatch.setattr(local, "_STOP_TIMEOUT_S", 0.2)
    calls, procs = real_popen(monkeypatch, 'trap "" TERM; exec yes line')
    gen = scap_to_text(tmp_path / "c.scap", "img")
    next(gen)
    gen.close()
    name = calls[0][calls[0].index("--name") + 1]
    assert ["podman", "rm", "-f", name] in calls
    assert procs[0].returncode == -9


def test_sysdig_text_failure_with_non_utf8_stderr(monkeypatch, tmp_path):
    real_popen(monkeypatch, 'printf "bad \\377 name\\n" >&2; exit 3')
    with pytest.raises(RuntimeError, match="bad .* name"):
        list(scap_to_text(tmp_path / "c.scap", "img"))


def test_formats_print_events_with_missing_fields():
    """sysdig drops events lacking any -p field unless the format starts with '*';
    without it every enter event (no %evt.rawres) vanished from local captures."""
    from hids.collect.validate import VALIDATE_FORMAT
    assert SYSDIG_FORMAT.startswith("*") and VALIDATE_FORMAT.startswith("*")


def test_parse_enter_line_with_na_fields():
    p = parse_sysdig_line("1791302743798305791\t4837\t4870\t<NA>\tKMS thread\t<NA>"
                          "\twrite\t>\t<NA>")
    assert p["dir"] == ">" and p["ret"] is None and p["ppid"] is None and p["exe"] is None


def test_pidless_non_syscall_events_count_as_dropped_not_malformed():
    """sysdig `switch` events carry no pid; they are dropped by type, not miscounted
    as malformed lines."""
    lines = ["1791302743798424490\t<NA>\t0\t<NA>\t<NA>\t<NA>\tswitch\t>\t<NA>",
             "1700000000000000000\t10\t11\t1\tbash\t/usr/bin/bash\tread\t>\t<NA>",
             "1700000000000000100\t10\t11\t1\tbash\t/usr/bin/bash\tread\t<\t5",
             "garbage"]
    out = list(iter_merged_batches(lines, frozenset({"switch"}), 100))
    total = {k: sum(getattr(d, k) for _, d in out)
             for k in ("raw_events", "non_syscall_dropped", "malformed_lines", "merged_pairs")}
    assert total == {"raw_events": 3, "non_syscall_dropped": 1, "malformed_lines": 1,
                     "merged_pairs": 1}
    assert sum(m.height for m, _ in out) == 1


def test_misshaped_line_of_dropped_type_counts_as_malformed():
    """Only well-shaped (9-field) lines are dropped by type; a truncated line whose
    7th field happens to be a dropped type is still malformed."""
    lines = ["1\t2\t3\t4\t5\t6\tswitch\t>",
             "1\t2\t3\t4\tb\t/b\tswitch\t>\t<NA>\textra"]
    rows, n_malformed, n_dropped = parse_sysdig_batch(lines, frozenset({"switch"}))
    assert (rows.height, n_malformed, n_dropped) == (0, 2, 0)
