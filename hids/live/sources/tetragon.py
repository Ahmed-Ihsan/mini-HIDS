"""Tetragon's JSON export file: follow it, and turn lines into events."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from hids.live.events import Event, ParseError, clip, parse_time

_SOCKET_HOOKS = {"tcp_connect": ("connect", "daddr", "dport"),
                 "inet_csk_listen_start": ("listen", "saddr", "sport")}
_WRITE_HOOK = "security_file_permission"


@dataclass(frozen=True)
class Cursor:
    """How far the export file has been read."""
    inode: int = 0
    offset: int = 0
    lost: bool = field(default=False, compare=False)  # lines vanished before being read


def parse_line(line: str) -> Event | None:
    """One export line as an event; `None` for what is not about a container's behaviour."""
    try:
        message = json.loads(line)
        if "process_exec" in message:
            return _exec_event(message["process_exec"], message["time"])
        if "process_kprobe" in message:
            return _kprobe_event(message["process_kprobe"], message["time"])
        if not isinstance(message, dict):
            raise ParseError("not an object")
        return None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
        raise ParseError(f"bad Tetragon line: {e!r}") from e


def _exec_event(body: dict, time: str) -> Event | None:
    process = body["process"]
    if not process.get("docker"):
        return None
    parent = body.get("parent", {})
    parent_binary = parent.get("binary", "")
    # the runtime runs on the host; a file merely named like it, inside a container, is not it
    runtime = "" if parent.get("docker") else PurePosixPath(parent_binary).name
    binary = process["binary"]
    # `runc init`, which every `docker exec` runs inside the container first
    if (runtime == "runc" and binary.startswith("/proc/self/fd/")
            and process.get("arguments") == "init"):
        return None
    return Event("exec", process["docker"], clip(binary), parse_time(time),
                 parent=clip(parent_binary), args=clip(process.get("arguments")),
                 runtime_parent=runtime == "runc" or runtime.startswith("containerd-shim"))


def _kprobe_event(body: dict, time: str) -> Event | None:
    process = body["process"]
    function = body["function_name"]
    if not process.get("docker") or function not in (*_SOCKET_HOOKS, _WRITE_HOOK):
        return None
    common = {"container_id": process["docker"], "binary": clip(process["binary"]),
              "time": parse_time(time)}
    if function == _WRITE_HOOK:
        file = body["args"][0]["file_arg"]
        path = file.get("path", "")
        # only regular files that still exist: pipes, devices and copy-up files are noise
        if not path or not file.get("permission", "").startswith("-") \
                or path.endswith(" (deleted)"):
            return None
        return Event("write", path=clip(path), **common)
    kind, address, port = _SOCKET_HOOKS[function]
    sock = body["args"][0]["sock_arg"]
    return Event(kind, ip=clip(sock[address]), port=int(sock[port]),
                 proto=clip(sock.get("protocol")).removeprefix("IPPROTO_").lower(), **common)


def read_new(path: Path, cursor: Cursor) -> tuple[list[str], Cursor]:
    """Complete lines added since `cursor`, following Tetragon's rotation."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return [], cursor
    lines: list[str] = []
    offset, lost = cursor.offset, False
    if stat.st_ino != cursor.inode:
        if cursor.inode:
            lines, lost = _drain_rotated(path, cursor)
        offset = 0
    elif stat.st_size < offset:
        offset = 0
    new, offset = _complete_lines(path, offset)
    return lines + new, Cursor(stat.st_ino, offset, lost)


def _drain_rotated(path: Path, cursor: Cursor) -> tuple[list[str], bool]:
    """The rest of the file we were reading and of any rotated after it, and whether
    something could not be read: Tetragon deletes old files while we look."""
    lines: list[str] = []
    found = lost = False
    for old in sorted(path.parent.glob(f"{path.stem}-*{path.suffix}")):  # named by time
        try:
            if not found and old.stat().st_ino != cursor.inode:
                continue
            start = 0 if found else cursor.offset
            found = True
            lines += _complete_lines(old, start)[0]
        except OSError:
            lost = True
    return lines, lost or not found


def _complete_lines(path: Path, offset: int) -> tuple[list[str], int]:
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1
    return data[:end].decode(errors="replace").split("\n")[:-1], offset + end
