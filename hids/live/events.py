"""What sensors report, independent of which sensor reported it."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

MAX_TEXT = 4096  # paths and arguments are attacker-controlled


class ParseError(ValueError):
    """A sensor message that cannot be understood."""


def clip(value: object) -> str:
    return str(value or "")[:MAX_TEXT]


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


@dataclass(frozen=True)
class Event:
    kind: str  # exec | connect | listen | write
    container_id: str
    binary: str
    time: datetime
    parent: str = ""
    args: str = ""
    path: str = ""
    ip: str = ""
    port: int = 0
    proto: str = ""
    runtime_parent: bool = False  # started by the container runtime, from the host


@dataclass(frozen=True)
class FalcoAlert:
    container_id: str | None  # None: the alert is about the host
    rule: str
    priority: str
    output: str
    time: datetime
    container_name: str = ""
