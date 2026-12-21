"""Alerts: repeats are merged, and a person decides what each one was."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from hids.live.identity import Container
from hids.live.normalize import ProfileKey
from hids.live.profile import Profiles
from hids.live.store import Store

STATUSES = ("open", "normal", "dangerous")


@dataclass(frozen=True)
class Alert:
    id: int
    source: str  # falco | profile
    severity: str
    container: Container
    reason: str
    evidence: str
    count: int
    first_seen: datetime
    last_seen: datetime
    status: str
    key: ProfileKey | None = None


class Alerts:
    def __init__(self, store: Store, profiles: Profiles) -> None:
        self._store = store
        self._profiles = profiles

    def add(self, source: str, severity: str, container: Container, reason: str,
            evidence: str, now: datetime, key: ProfileKey | None = None) -> tuple[Alert, bool]:
        """The alert, and whether this is its first occurrence."""
        row, is_new = self._store.add_alert(
            source, severity, container.name, container.image_id, reason, evidence, now,
            key.kind if key else None, key.parts if key else None)
        return _alert(row), is_new

    def standing(self, source: str, container: Container, reason: str) -> bool:
        """Whether a repeat would be counted on an existing alert."""
        return self._store.standing_alert(
            container.name, container.image_id, source, reason) is not None

    def mark(self, alert_id: int, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        row = self._store.alert(alert_id)
        if row is None:
            raise ValueError(f"no alert {alert_id}")
        alert = _alert(row)
        if status == "normal" and alert.source == "profile" and alert.key:
            self._profiles.accept(alert.container, alert.key)
        self._store.set_alert_status(alert_id, status)

    def list(self, status: str | None = None) -> list[Alert]:
        return [_alert(row) for row in self._store.alerts(status)]


def _alert(row) -> Alert:
    key = ProfileKey(row["kind"], tuple(json.loads(row["parts"]))) if row["kind"] else None
    return Alert(row["id"], row["source"], row["severity"],
                 Container(row["name"], row["image_id"]), row["reason"], row["evidence"],
                 row["count"], datetime.fromisoformat(row["first_seen"]),
                 datetime.fromisoformat(row["last_seen"]), row["status"], key)
