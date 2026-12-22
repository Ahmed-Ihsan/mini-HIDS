"""Tetragon's JSON export file: follow it, and turn lines into events."""
from __future__ import annotations

import json
import os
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


def read_new(path: Path, cursor: Cursor,
             max_bytes: int = 8 * 1024 * 1024) -> tuple[list[str], Cursor]:
    """Complete lines added since `cursor`, following Tetragon's rotation.

    At most `max_bytes` at a time: after downtime there can be hundreds of megabytes."""
    try:
        current = path.stat().st_ino
    except FileNotFoundError:
        return [], cursor
    files, lost = _unread_files(path, cursor, current)
    lines: list[str] = []
    budget = max_bytes
    for file, offset in files:
        try:
            handle = file.open("rb")
        except OSError:
            if file == path:
                raise
            lost = True  # Tetragon deletes old files while we look
            continue
        with handle:
            stat = os.fstat(handle.fileno())  # the file opened, not the name asked for
            if stat.st_size < offset:
                offset = 0
            handle.seek(offset)
            data = handle.read(budget)
        end = data.rfind(b"\n") + 1
        if not end and len(data) == max_bytes:  # no line can be this long
            return lines, Cursor(stat.st_ino, offset + len(data), True)
        lines += data[:end].decode(errors="replace").split("\n")[:-1]
        cursor = Cursor(stat.st_ino, offset + end, lost)
        if len(data) == budget:  # there may be more in this file
            break
        budget -= len(data)
    return lines, Cursor(cursor.inode, cursor.offset, lost)


def _unread_files(path: Path, cursor: Cursor, current: int) -> tuple[list, bool]:
    """(file, offset) for everything not yet read, oldest first, and whether some is gone."""
    if cursor.inode in (0, current):
        return [(path, cursor.offset if cursor.inode else 0)], False
    rotated = sorted(path.parent.glob(f"{path.stem}-*{path.suffix}"))  # named by time
    inodes = []
    for old in rotated:
        try:
            inodes.append(old.stat().st_ino)
        except OSError:
            inodes.append(None)
    if cursor.inode in inodes:
        first = inodes.index(cursor.inode)
        files = [(rotated[first], cursor.offset)] + [(f, 0) for f in rotated[first + 1:]]
        return files + [(path, 0)], False
    # ours was deleted; the oldest go first, so what is left came after it
    return [(f, 0) for f in rotated] + [(path, 0)], True
