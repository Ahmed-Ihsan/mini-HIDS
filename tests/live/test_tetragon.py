import json
from pathlib import Path

import pytest

from hids.live.events import ParseError
from hids.live.sources.tetragon import Cursor, parse_line, read_new

FIXTURE = Path(__file__).parent / "fixtures" / "tetragon.jsonl"
TIME = "2026-12-22T10:00:00.123456789Z"


def exec_line(binary="/usr/bin/curl", args="-s x", parent="/bin/sh", docker="abc123"):
    process = {"binary": binary, "arguments": args}
    if docker:
        process["docker"] = docker
    return json.dumps({"time": TIME, "process_exec": {"process": process,
                                                      "parent": {"binary": parent}}})


def kprobe_line(function, arg):
    return json.dumps({"time": TIME, "process_kprobe": {
        "process": {"binary": "/usr/bin/x", "docker": "abc123"},
        "function_name": function, "args": [arg]}})


def write_line(path, permission="-rw-r--r--"):
    file_arg = {"permission": permission}
    if path:
        file_arg["path"] = path
    return kprobe_line("security_file_permission", {"file_arg": file_arg})


def test_exec():
    e = parse_line(exec_line())
    assert (e.kind, e.container_id, e.binary, e.parent, e.args) == (
        "exec", "abc123", "/usr/bin/curl", "/bin/sh", "-s x")
    assert (e.time.year, e.time.hour, e.time.utcoffset().total_seconds()) == (2026, 10, 0)


def test_connect_and_listen():
    sock = {"sock_arg": {"protocol": "IPPROTO_TCP", "saddr": "172.22.0.2",
                         "daddr": "203.0.113.7", "sport": 57420, "dport": 443}}
    e = parse_line(kprobe_line("tcp_connect", sock))
    assert (e.kind, e.ip, e.port, e.proto) == ("connect", "203.0.113.7", 443, "tcp")
    listen = {"sock_arg": {"protocol": "IPPROTO_TCP", "saddr": "0.0.0.0", "sport": 80}}
    e = parse_line(kprobe_line("inet_csk_listen_start", listen))
    assert (e.kind, e.ip, e.port, e.proto) == ("listen", "0.0.0.0", 80, "tcp")


def test_write():
    e = parse_line(write_line("/tmp/probe"))
    assert (e.kind, e.path) == ("write", "/tmp/probe")


@pytest.mark.parametrize("line", [
    write_line(None, "prw-------"),                       # pipe
    write_line("/dev/null", "crw-rw-rw-"),                # character device
    write_line("/x/work/#991 (deleted)"),                 # overlayfs copy-up
    exec_line(docker=None),                               # host process
    exec_line(binary="/proc/self/fd/7", args="init", parent="/usr/bin/runc"),
    json.dumps({"time": TIME, "process_exit": {"process": {"docker": "abc123"}}}),
    kprobe_line("some_other_hook", {}),
])
def test_noise_ignored(line):
    assert parse_line(line) is None


def test_exec_from_proc_fd_by_others_is_kept():       # fileless execution
    assert parse_line(exec_line(binary="/proc/self/fd/3", args="init",
                                parent="/bin/sh")) is not None


@pytest.mark.parametrize("line", ["{not json", "[]", '{"time":"x","process_exec":{}}',
                                  kprobe_line("tcp_connect", {})])
def test_garbage_raises(line):
    with pytest.raises(ParseError):
        parse_line(line)


def test_long_argument_truncated():
    assert len(parse_line(exec_line(args="a" * 10_000)).args) == 4096


def test_partial_line_left_for_next_read(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_bytes(b"a\nb")
    lines, cur = read_new(log, Cursor())
    assert lines == ["a"]
    with log.open("ab") as f:
        f.write(b"\n\xff\n")
    lines, cur = read_new(log, cur)
    assert lines == ["b", "�"]
    assert read_new(log, cur)[0] == []


def test_missing_file(tmp_path):
    assert read_new(tmp_path / "tetragon.log", Cursor(1, 5)) == ([], Cursor(1, 5))


def test_rotation_drains_old_files(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("a\n")
    lines, cur = read_new(log, Cursor())
    assert lines == ["a"]
    with log.open("a") as f:
        f.write("b\n")
    log.rename(tmp_path / "tetragon-2026-12-22T10-00-00.000.log")
    (tmp_path / "tetragon-2026-12-22T10-00-01.000.log").write_text("c\n")   # second rotation
    log.write_text("d\n")
    assert read_new(log, cur)[0] == ["b", "c", "d"]


def test_truncated_file_restarts(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("aaaa\nbbbb\n")
    _, cur = read_new(log, Cursor())
    log.write_text("c\n")
    assert read_new(log, cur)[0] == ["c"]


def test_real_fixtures_parse():
    events = [parse_line(line) for line in FIXTURE.read_text().splitlines()]
    assert {e.kind for e in events if e} == {"exec", "connect", "listen", "write"}
    assert {e.path for e in events if e and e.kind == "write"} >= {"/tmp/probe", "/run/nginx.pid"}
    assert not any(e.binary.startswith("/proc/self/fd/") for e in events if e)


def fake_runtime_line(binary, args, parent):
    """An exec whose parent is a process *inside* the container."""
    return json.dumps({"time": TIME, "process_exec": {
        "process": {"binary": binary, "arguments": args, "docker": "abc123"},
        "parent": {"binary": parent, "docker": "abc123"}}})


def test_host_parent_is_the_runtime():
    assert parse_line(exec_line(parent="/usr/bin/runc")).runtime_parent
    assert not parse_line(exec_line(parent="/bin/sh")).runtime_parent


@pytest.mark.parametrize("parent", ["/tmp/runc", "/tmp/containerd-shim"])
def test_runtime_name_inside_a_container_fools_nothing(parent):
    event = parse_line(fake_runtime_line("/proc/self/fd/3", "init", parent))
    assert event is not None and not event.runtime_parent


def test_lost_rotated_file_is_flagged(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("a\n")
    _, cur = read_new(log, Cursor())
    assert not cur.lost
    log.rename(tmp_path / "elsewhere")        # rotated and already cleaned up
    log.write_text("z\n")
    lines, cur = read_new(log, cur)
    assert lines == ["z"] and cur.lost


def test_unreadable_rotated_file_is_skipped_and_flagged(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("a\n")
    _, cur = read_new(log, Cursor())
    old = tmp_path / "tetragon-2026-12-22T10-00-00.000.log"
    log.rename(old)
    old.chmod(0)
    log.write_text("z\n")
    lines, cur = read_new(log, cur)
    assert lines == ["z"] and cur.lost


def read_all(log, cursor, max_bytes):
    """Every batch until nothing moves."""
    batches, lost = [], False
    while True:
        lines, moved = read_new(log, cursor, max_bytes)
        lost = lost or moved.lost
        if not lines and moved == cursor:
            return batches, lost
        cursor = moved
        if lines:
            batches.append(lines)


def test_backlog_read_in_pieces(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("aaa\nbbb\nccc\n")
    assert read_all(log, Cursor(), max_bytes=9) == ([["aaa", "bbb"], ["ccc"]], False)


def test_backlog_across_rotation_in_pieces(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("a1\n")
    _, cur = read_new(log, Cursor())
    with log.open("a") as f:
        f.write("a2\na3\na4\n")
    log.rename(tmp_path / "tetragon-2026-12-22T10-00-00.000.log")
    (tmp_path / "tetragon-2026-12-22T10-00-01.000.log").write_text("b1\nb2\n")
    log.write_text("c1\n")
    batches, lost = read_all(log, cur, max_bytes=6)
    assert [line for batch in batches for line in batch] == ["a2", "a3", "a4", "b1", "b2", "c1"]
    assert not lost and max(len(batch) for batch in batches) <= 2


def test_endless_line_is_skipped_and_flagged(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("x" * 40 + "\nok\n")
    batches, lost = read_all(log, Cursor(), max_bytes=8)
    assert lost and batches[-1][-1] == "ok"
    assert all(len(line) < 8 for batch in batches for line in batch)


def test_remaining_rotated_files_are_read_when_ours_is_gone(tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("a\n")
    _, cur = read_new(log, Cursor())
    log.rename(tmp_path / "elsewhere")
    (tmp_path / "tetragon-2026-12-22T10-00-01.000.log").write_text("b\n")
    log.write_text("c\n")
    lines, cur = read_new(log, cur)
    assert lines == ["b", "c"] and cur.lost
