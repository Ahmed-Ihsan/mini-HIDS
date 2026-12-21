"""Which container an event came from."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Container:
    name: str
    image_id: str
