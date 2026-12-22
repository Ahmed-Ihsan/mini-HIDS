"""The SQLite database. The only module that writes SQL.

Several processes use it at once (`run` watches while `approve` or `mark` change it), so
nothing is cached: every question goes to the database."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, image_id TEXT NOT NULL,
    review_at TEXT NOT NULL, approved_at TEXT, UNIQUE (name, image_id));
CREATE TABLE IF NOT EXISTS keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,   -- never reused: `forget` names keys by it
    profile_id INTEGER NOT NULL, kind TEXT NOT NULL, parts TEXT NOT NULL,
    status TEXT NOT NULL, UNIQUE (profile_id, kind, parts));
CREATE TABLE IF NOT EXISTS key_times (key_id INTEGER PRIMARY KEY, at TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS keys_born AFTER INSERT ON keys BEGIN   -- in SQL, so that a watcher
    INSERT OR IGNORE INTO key_times                                 -- started before this
    VALUES (new.id, strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'));    -- records it too
END;
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, severity TEXT NOT NULL,
    name TEXT NOT NULL, image_id TEXT NOT NULL, reason TEXT NOT NULL, evidence TEXT NOT NULL,
    kind TEXT, parts TEXT, count INTEGER NOT NULL, first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL, status TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS alerts_merge ON alerts (name, image_id, source, reason);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: Path) -> None:
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, timeout=10, check_same_thread=False,
                                   isolation_level=None)  # transactions are explicit
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)

    @contextmanager
    def transaction(self):
        """For reading and then writing what was read: takes the write lock at the start,
        so no other process can change it in between."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _query(self, sql: str, *args) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _write(self, sql: str, *args) -> int:
        with self._lock:
            return self._db.execute(sql, args).lastrowid

    # profiles
    def profile(self, name: str, image_id: str) -> sqlite3.Row | None:
        rows = self._query("SELECT * FROM profiles WHERE name=? AND image_id=?", name, image_id)
        return rows[0] if rows else None

    def has_other_image(self, name: str, image_id: str) -> bool:
        return bool(self._query("SELECT 1 FROM profiles WHERE name=? AND image_id != ? LIMIT 1",
                                name, image_id))

    def key_count(self, profile_id: int) -> int:
        return self._query("SELECT COUNT(*) FROM keys WHERE profile_id=?", profile_id)[0][0]

    def standing_alert(self, name: str, image_id: str, source: str, reason: str) -> int | None:
        rows = self._query("SELECT id FROM alerts WHERE name=? AND image_id=? AND source=? "
                           "AND reason=? AND status != 'normal'", name, image_id, source, reason)
        return rows[0]["id"] if rows else None

    def profiles(self) -> list[sqlite3.Row]:
        return self._query("SELECT * FROM profiles ORDER BY id")

    def create_profile(self, name: str, image_id: str, review_at: datetime) -> None:
        self._write("INSERT OR IGNORE INTO profiles (name, image_id, review_at) VALUES (?,?,?)",
                    name, image_id, review_at.isoformat())

    def approve_profile(self, profile_id: int,
                        when: datetime) -> list[tuple[int, str, list[str]]]:
        """Mark approved, and drop and return what was still pending."""
        with self.transaction():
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
        self._write("INSERT INTO keys (profile_id, kind, parts, status) VALUES (?,?,?,?) "
                    "ON CONFLICT (profile_id, kind, parts) DO UPDATE SET status=excluded.status",
                    profile_id, kind, json.dumps(parts), status)

    def delete_key(self, profile_id: int, kind: str, parts: tuple[str, ...]) -> None:
        self._write("DELETE FROM keys WHERE profile_id=? AND kind=? AND parts=?",
                    profile_id, kind, json.dumps(parts))

    def keys(self, profile_id: int, status: str) -> list[tuple[int, str, list[str]]]:
        rows = self._query("SELECT id, kind, parts FROM keys WHERE profile_id=? AND status=? "
                           "ORDER BY id", profile_id, status)
        return [(r["id"], r["kind"], json.loads(r["parts"])) for r in rows]

    def key_times(self, profile_id: int) -> dict[int, str]:
        return {r["id"]: r["at"] for r in self._query(
            "SELECT keys.id AS id, at FROM keys JOIN key_times ON key_id = keys.id "
            "WHERE profile_id=?", profile_id)}

    # alerts
    def add_alert(self, source: str, severity: str, name: str, image_id: str, reason: str,
                  evidence: str, when: datetime, kind: str | None,
                  parts: tuple[str, ...] | None) -> tuple[sqlite3.Row, bool]:
        """Count a repeat on the alert still standing, or start a new one."""
        with self.transaction():
            standing = self.standing_alert(name, image_id, source, reason)
            if standing:
                alert_id = standing
                self._db.execute("UPDATE alerts SET count=count+1, last_seen=? WHERE id=?",
                                 (when.isoformat(), alert_id))
            else:
                alert_id = self._db.execute(
                    "INSERT INTO alerts (source, severity, name, image_id, reason, evidence, "
                    "kind, parts, count, first_seen, last_seen, status) "
                    "VALUES (?,?,?,?,?,?,?,?,1,?,?,'open')",
                    (source, severity, name, image_id, reason, evidence, kind,
                     json.dumps(parts) if parts is not None else None,
                     when.isoformat(), when.isoformat())).lastrowid
        return self.alert(alert_id), not standing

    def alert(self, alert_id: int) -> sqlite3.Row | None:
        rows = self._query("SELECT * FROM alerts WHERE id=?", alert_id)
        return rows[0] if rows else None

    def alerts(self, status: str | None = None) -> list[sqlite3.Row]:
        where = " WHERE status=?" if status else ""
        return self._query(f"SELECT * FROM alerts{where} ORDER BY id", *([status] if status else []))

    def set_alert_status(self, alert_id: int, status: str) -> None:
        self._write("UPDATE alerts SET status=? WHERE id=?", status, alert_id)

    # small values shared between processes: read position, heartbeat, counters
    def get_meta(self, key: str, default=None):
        rows = self._query("SELECT value FROM meta WHERE key=?", key)
        return json.loads(rows[0]["value"]) if rows else default

    def set_meta(self, key: str, value) -> None:
        self._write("INSERT INTO meta VALUES (?,?) ON CONFLICT (key) "
                    "DO UPDATE SET value=excluded.value", key, json.dumps(value))
