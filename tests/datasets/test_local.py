import json
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from hids.datasets import local
from hids.datasets.local import SYSDIG_FORMAT, iter_local, parse_sysdig_line, scap_to_text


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


def test_valid_session_ingested(tmp_path):
    write_session(tmp_path, "session_001", status="valid")
    td = next(iter_local(tmp_path, frozenset(), fake_to_text([
        "100\t1\t1\t0\tbash\t/usr/bin/bash\tread\t>\t", "105\t1\t1\t0\tbash\t/usr/bin/bash\tread\t<\t3"])))
    assert td.events.select("syscall", "ret", "label_source").rows() == [("read", 3, "assumed_normal_local")]
    assert td.trace["duration_s"] == 1800.0 and td.trace["start_ts"] == 100
    assert td.trace["n_events"] == 1 and td.trace["scenario"] == "local"
    assert td.trace["source_file"] == "local/session_001/"


def test_malformed_counted_and_empty_trace(tmp_path):
    write_session(tmp_path, "session_001")
    td = next(iter_local(tmp_path, frozenset(), fake_to_text(["garbage", ""])))
    assert td.events is None and td.stats.error == "empty_trace"
    assert td.stats.malformed_lines == 1


def test_drop_set_and_multiple_files(tmp_path):
    write_session(tmp_path, "session_001")
    (tmp_path / "session_001" / "capture-001.scap").write_bytes(b"")
    seen = []

    def to_text(p):
        seen.append(p.name)
        return iter(["1\t1\t1\t0\tb\t/b\tread\t>\t", "2\t1\t1\t0\tb\t/b\tread\t<\t0",
                     "3\t1\t1\t0\tb\t/b\tswitch\t>\t"])
    td = next(iter_local(tmp_path, frozenset({"switch"}), to_text))
    assert seen == ["capture-000.scap", "capture-001.scap"]
    assert td.events.height == 2 and td.stats.non_syscall_dropped == 2


@pytest.mark.parametrize("status", ["invalid", None])
def test_invalid_or_missing_manifest_skipped(tmp_path, status):
    write_session(tmp_path, "session_002", status=status)
    td = next(iter_local(tmp_path, frozenset(), fake_to_text([])))
    assert td.events is None and td.stats.error == "invalid_session"


def test_scap_to_text_command(monkeypatch, tmp_path):
    calls = {}

    class FakePopen:
        def __init__(self, argv, **kw):
            calls["argv"] = argv
            self.stdout = iter(["a\n", "b\n"])
            self.stderr = type("E", (), {"read": lambda s: ""})()

        def wait(self):
            return 0

        returncode = 0

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    out = list(scap_to_text(tmp_path / "capture-000.scap", "img:1"))
    assert out == ["a", "b"]
    assert calls["argv"] == ["podman", "run", "--rm", "--entrypoint", "sysdig",
                             "-v", f"{tmp_path}:/in:ro,Z", "img:1",
                             "-r", "/in/capture-000.scap", "-p", SYSDIG_FORMAT]


def test_scap_to_text_failure(monkeypatch, tmp_path):
    class FakePopen:
        returncode = 2

        def __init__(self, argv, **kw):
            self.stdout = iter([])
            self.stderr = type("E", (), {"read": lambda s: "boom"})()

        def wait(self):
            return 2

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    with pytest.raises(RuntimeError, match="boom"):
        list(scap_to_text(tmp_path / "c.scap", "img"))


def _ev(ts, sc, tid=1):
    return [f"{ts}\t1\t{tid}\t0\tb\t/b\t{sc}\t>\t", f"{ts + 1}\t1\t{tid}\t0\tb\t/b\t{sc}\t<\t0"]


def test_out_of_order_timestamps_sorted(tmp_path):
    write_session(tmp_path, "session_001")
    td = next(iter_local(tmp_path, frozenset(), fake_to_text(_ev(500, "write") + _ev(100, "read"))))
    assert td.events.select("event_idx", "syscall").rows() == [(0, "read"), (1, "write")]
    assert td.trace["start_ts"] == 100


def test_interleaved_capture_files(tmp_path):
    write_session(tmp_path, "session_001")
    (tmp_path / "session_001" / "capture-001.scap").write_bytes(b"")
    data = {"capture-000.scap": _ev(100, "a") + _ev(300, "c"),
            "capture-001.scap": _ev(200, "b") + _ev(400, "d")}
    td = next(iter_local(tmp_path, frozenset(), lambda p: iter(data[p.name])))
    assert td.events["syscall"].to_list() == ["a", "b", "c", "d"]
    assert td.events["event_idx"].to_list() == [0, 1, 2, 3]


def test_equal_timestamps_keep_original_order(tmp_path):
    write_session(tmp_path, "session_001")
    lines = [f"100\t1\t{t}\t0\tb\t/b\t{sc}\t>\t" for t, sc in [(1, "x"), (2, "y"), (3, "z")]]
    td = next(iter_local(tmp_path, frozenset(), fake_to_text(lines)))
    assert td.events["syscall"].to_list() == ["x", "y", "z"]
