"""The SQLite database. The only module that writes SQL.

Several processes use it at once (`run` watches while `approve` or `mark` change it), so
nothing is cached: every question goes to the database."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, image_id TEXT NOT NULL,
    review_at TEXT NOT NULL, approved_at TEXT, UNIQUE (name, image_id));
CREATE TABLE IF NOT EXISTS keys (
    profile_id INTEGER NOT NULL, kind TEXT NOT NULL, parts TEXT NOT NULL,
    status TEXT NOT NULL, UNIQUE (profile_id, kind, parts));
"""


class Store:
    def __init__(self, path: Path) -> None:
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)

    def _query(self, sql: str, *args) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _write(self, sql: str, *args) -> int:
        with self._lock, self._db:
            return self._db.execute(sql, args).lastrowid

    # profiles
    def profile(self, name: str, image_id: str) -> sqlite3.Row | None:
        rows = self._query("SELECT * FROM profiles WHERE name=? AND image_id=?", name, image_id)
        return rows[0] if rows else None

    def profiles(self) -> list[sqlite3.Row]:
        return self._query("SELECT * FROM profiles ORDER BY id")

    def create_profile(self, name: str, image_id: str, review_at: datetime) -> None:
        self._write("INSERT OR IGNORE INTO profiles (name, image_id, review_at) VALUES (?,?,?)",
                    name, image_id, review_at.isoformat())

    def approve_profile(self, profile_id: int, when: datetime) -> list[tuple[str, list[str]]]:
        """Mark approved, and drop and return what was still pending."""
        with self._lock, self._db:
            pending = self.keys(profile_id, "pending")
            self._db.execute("DELETE FROM keys WHERE profile_id=? AND status='pending'",
                             (profile_id,))
            self._db.execute("UPDATE profiles SET approved_at=? WHERE id=?",
                             (when.isoformat(), profile_id))
        return pending

    # profile keys
    def key_status(self, profile_id: int, kind: str, parts: tuple[str, ...]) -> str | None:
        rows = self._query("SELECT status FROM keys WHERE profile_id=? AND kind=? AND parts=?",
                           profile_id, kind, json.dumps(parts))
        return rows[0]["status"] if rows else None

    def put_key(self, profile_id: int, kind: str, parts: tuple[str, ...], status: str) -> None:
        self._write("INSERT INTO keys VALUES (?,?,?,?) ON CONFLICT (profile_id, kind, parts) "
                    "DO UPDATE SET status=excluded.status",
                    profile_id, kind, json.dumps(parts), status)

    def delete_key(self, profile_id: int, kind: str, parts: tuple[str, ...]) -> None:
        self._write("DELETE FROM keys WHERE profile_id=? AND kind=? AND parts=?",
                    profile_id, kind, json.dumps(parts))

    def keys(self, profile_id: int, status: str) -> list[tuple[str, list[str]]]:
        rows = self._query("SELECT kind, parts FROM keys WHERE profile_id=? AND status=? "
                           "ORDER BY rowid", profile_id, status)
        return [(r["kind"], json.loads(r["parts"])) for r in rows]
