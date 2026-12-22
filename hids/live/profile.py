"""The life of a profile: learning, then review by a person, then watching."""
from __future__ import annotations

from datetime import datetime, timedelta

from hids.live.identity import Container
from hids.live.normalize import ProfileKey
from hids.live.store import Store


class Profiles:
    def __init__(self, store: Store, learn_for: timedelta = timedelta(hours=72),
                 max_keys: int = 5000) -> None:
        self._store = store
        self._learn_for = learn_for
        self.max_keys = max_keys  # unique names must not fill the disk during learning

    def observe(self, c: Container, key: ProfileKey, now: datetime) -> str:
        """`known`, or what happened to an unknown key: `learned`, `pending`, `new`, or
        `full` when the profile can take no more."""
        row = self._store.profile(c.name, c.image_id)
        if row is None:
            self._store.create_profile(c.name, c.image_id, now + self._learn_for)
            row = self._store.profile(c.name, c.image_id)
        current = self._store.key_status(row["id"], key.kind, key.parts)
        if current == "learned":
            return "known"
        state = _state(row, now)
        if state == "watching":
            return "new"
        if current is None and self._store.key_count(row["id"]) >= self.max_keys:
            return "full"
        status = "learned" if state == "learning" else "pending"
        self._store.put_key(row["id"], key.kind, key.parts, status)
        return status

    def state(self, c: Container, now: datetime) -> str:
        row = self._store.profile(c.name, c.image_id)
        return "learning" if row is None else _state(row, now)

    def exists(self, c: Container) -> bool:
        return self._store.profile(c.name, c.image_id) is not None

    def has_other_image(self, c: Container) -> bool:
        return self._store.has_other_image(c.name, c.image_id)

    def keys(self, c: Container, status: str = "learned") -> list[ProfileKey]:
        return [key for _, key in self.numbered(c, status)]

    def numbered(self, c: Container, status: str = "learned") -> list[tuple[int, ProfileKey]]:
        """Keys with a number that stays theirs when others are removed."""
        return [(number, ProfileKey(kind, tuple(parts)))
                for number, kind, parts in self._store.keys(self._row(c)["id"], status)]

    def approved_at(self, c: Container) -> datetime | None:
        when = self._row(c)["approved_at"]
        return datetime.fromisoformat(when) if when else None

    def approve(self, c: Container, now: datetime) -> list[ProfileKey]:
        """Start watching. Returns what appeared during review: it was not accepted."""
        row = self._row(c)
        if _state(row, now) == "learning":
            raise ValueError(f"{c.name} is still learning until {row['review_at']}")
        if row["approved_at"]:
            return []
        return [ProfileKey(kind, tuple(parts))
                for _, kind, parts in self._store.approve_profile(row["id"], now)]

    def accept(self, c: Container, key: ProfileKey) -> None:
        self._store.put_key(self._row(c)["id"], key.kind, key.parts, "learned")

    def remove(self, c: Container, key: ProfileKey) -> None:
        self._store.delete_key(self._row(c)["id"], key.kind, key.parts)

    def list(self, now: datetime) -> list[tuple[Container, str]]:
        return [(Container(r["name"], r["image_id"]), _state(r, now))
                for r in self._store.profiles()]

    def _row(self, c: Container):
        row = self._store.profile(c.name, c.image_id)
        if row is None:
            raise ValueError(f"no profile for {c.name}")
        return row


def _state(row, now: datetime) -> str:
    if row["approved_at"]:
        return "watching"
    return "review" if now >= datetime.fromisoformat(row["review_at"]) else "learning"
