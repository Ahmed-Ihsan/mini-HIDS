"""Sensor messages in, alerts out."""
from __future__ import annotations

import http.client
import sqlite3
import sys
import threading
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path

from hids.live.alerts import Alert, Alerts
from hids.live.events import Event, FalcoAlert, ParseError
from hids.live.health import Health
from hids.live.identity import Container
from hids.live.normalize import ProfileKey, mask_secrets, profile_key
from hids.live.profile import Profiles
from hids.live.sources.tetragon import Cursor, parse_line, read_new
from hids.live.store import Store

FALCO_DROP_RULE = "Falco internal: syscall event drop"
HOST = Container("host", "")
_WATCH_STEP_S = 60  # most a single health check may add: a gap means we were not watching
NEW_PER_MINUTE = 30  # per container; beyond it, unique names would fill disk and phones
_FLOOD = "too many new behaviours: further ones are only counted"


class Engine:
    """Used by the file follower and the Falco endpoint at once, hence the lock."""

    def __init__(self, store: Store, resolver, profiles: Profiles, alerts: Alerts,
                 notifier, health: Health) -> None:
        self.store = store
        self.resolver = resolver
        self.profiles = profiles
        self.alerts = alerts
        self.notifier = notifier
        self.health = health
        self._lock = threading.RLock()
        self._notified: set[str] = set(store.get_meta("notified", []))  # across restarts
        self._checks = 0
        self._falco_failures = 0
        self._expected: set[str] = set()
        self._ignored: set[str] = set()
        self._recent: defaultdict[Container, deque] = defaultdict(deque)
        self._full: set[str] = set()
        self._checked_at: datetime | None = None

    def count(self, name: str) -> None:
        with self._lock:
            self.health.count(name)

    def expect(self, kinds: set[str], now: datetime) -> None:
        """Event kinds that are never quiet in this install. Their absence means a tracing
        policy did not load, which exec events would hide."""
        self._expected = kinds
        for kind in kinds:
            self.health.seen(f"tetragon {kind} events", now)

    def handle_line(self, line: str, now: datetime) -> None:
        """One line of the Tetragon export file."""
        with self._lock:
            self.health.seen("tetragon", now)  # host lines count too: it is alive
            try:
                event = parse_line(line)
            except ParseError:
                self.health.count("unparsed")
                return
            if event:
                if event.kind in self._expected:
                    self.health.seen(f"tetragon {event.kind} events", now)
                self.handle_event(event, now)

    def handle_event(self, e: Event, now: datetime) -> None:
        with self._lock:
            container = self.resolver.resolve(e.container_id)
            if container is None:
                self.health.count("unresolved")
                return
            if container.ignored:  # our sensors: not profiled, but Falco still watches them
                self._ignored.add(container.name)
                return
            self._notice_new_image(container, now)
            key = profile_key(e)
            seen = self.profiles.observe(container, key, now)
            if seen == "new":
                self._raise_new(container, key, e, now)
            elif seen == "full":
                self.health.count("not_learned_profile_full")
                self._full.add(container.name)

    def handle_falco(self, a: FalcoAlert, now: datetime) -> None:
        with self._lock:
            if a.rule == FALCO_DROP_RULE:
                self.health.lost("falco", now)
                return
            if a.container_id is None:
                container = HOST
            else:  # a container already gone must not lose its alert
                container = (self.resolver.resolve(a.container_id)
                             or Container(a.container_name or a.container_id, ""))
            self._raise("falco", a.priority, container, a.rule, mask_secrets(a.output), now)

    def approve(self, name: str, now: datetime) -> list[Alert]:
        """Start watching `name`; what appeared during review becomes alerts."""
        with self._lock:
            return self._approve(self.latest(name, now), now)

    def approve_all(self, now: datetime) -> list[tuple[str, int]]:
        """Every profile that finished learning, with the alerts each one raised."""
        with self._lock:
            return [(c.name, len(self._approve(c, now)))
                    for c, state in self.profiles.list(now) if state == "review"]

    def rates(self, now: datetime) -> list[tuple[Container, float, int, int]]:
        """Per watched container: hours actually watched since approval, profile alerts
        raised in them that were not dangerous, and Falco alerts in the same period."""
        watched = self.store.get_meta("watched_s", 0)
        alerts = self.alerts.list()
        rates = []
        for container, state in self.profiles.list(now):
            if state != "watching":
                continue
            approved = self.profiles.approved_at(container)
            hours = (watched - self.store.get_meta(_approval_key(container), 0)) / 3600
            since = [a for a in alerts if a.first_seen > approved]
            profile = sum(a.source == "profile" and a.severity == "warning"
                          and a.status != "dangerous" and a.container == container
                          for a in since)
            falco = sum(a.source == "falco" and a.container.name == container.name
                        for a in since)
            rates.append((container, hours, profile, falco))
        return rates

    def _approve(self, container: Container, now: datetime) -> list[Alert]:
        if self.profiles.state(container, now) == "review":
            self.store.set_meta(_approval_key(container), self.store.get_meta("watched_s", 0))
        return [self._raise("profile", "warning", container, _reason(key),
                            "seen during review", now, key)
                for key in self.profiles.approve(container, now)]

    def forget(self, name: str, number: int) -> ProfileKey:
        """Remove the learned key with that number, as `show` lists it."""
        with self._lock:
            container = self.latest(name, None)
            key = dict(self.profiles.numbered(container)).get(number)
            if key is None:
                raise ValueError(f"{name} has no key number {number}")
            self.profiles.remove(container, key)
            return key

    def latest(self, name: str, now: datetime | None) -> Container:
        """The newest profile of a container name."""
        found = [c for c, _ in self.profiles.list(now or datetime.now().astimezone())
                 if c.name == name]
        if not found:
            raise ValueError(f"no profile for {name}")
        return found[-1]

    def check_health(self, now: datetime, falco_health_url: str | None = None) -> None:
        with self._lock:
            if falco_health_url:  # twice in a row: it starts after us
                self._falco_failures = (0 if _answers(falco_health_url)
                                        else self._falco_failures + 1)
                self.health.report("falco", "falco health check failed"
                                   if self._falco_failures >= 2 else None)
            self.health.report("docker", getattr(self.resolver, "problem", None))
            if self._full:
                self.health.report("profiles", "profile full, no longer learning: "
                                   + ", ".join(sorted(self._full)))
            if self._checked_at and not self.health.blind(now):
                step = min((now - self._checked_at).total_seconds(), _WATCH_STEP_S)
                self.store.set_meta("watched_s",
                                    self.store.get_meta("watched_s", 0) + max(step, 0))
            self._checked_at = now
            problems = self.health.problems(now)
            for problem in problems:
                if problem not in self._notified:
                    self.notifier.send(Alert(0, "profile", "warning", Container("minihids", ""),
                                             problem, "", 1, now, now, "open"))
            self._checks += 1  # just after a restart not everything has been checked twice
            self._notified = set(problems) | (self._notified if self._checks <= 2 else set())
            self.store.set_meta("notified", sorted(self._notified))
            self.store.set_meta("problems", problems)
            self.store.set_meta("ignored", sorted(self._ignored))
            self.store.set_meta("counters", {**self.health.counters,
                                             "notifications_dropped": self.notifier.dropped})
            self.store.set_meta("heartbeat", now.isoformat())

    def _raise_new(self, container: Container, key: ProfileKey, e: Event,
                   now: datetime) -> None:
        reason = _reason(key)
        if not self.alerts.standing("profile", container, reason):
            recent = self._recent[container]
            while recent and now - recent[0] >= timedelta(minutes=1):
                recent.popleft()
            if len(recent) >= NEW_PER_MINUTE:
                self._raise("profile", "warning", container, _FLOOD, _evidence(e), now)
                return
            recent.append(now)
        self._raise("profile", "warning", container, reason, _evidence(e), now, key)

    def _notice_new_image(self, container: Container, now: datetime) -> None:
        if not self.profiles.exists(container) and self.profiles.has_other_image(container):
            self._raise("profile", "info", container, "new image: learning again",
                        container.image_id, now)

    def _raise(self, source: str, severity: str, container: Container, reason: str,
               evidence: str, now: datetime, key: ProfileKey | None = None) -> Alert:
        alert, is_new = self.alerts.add(source, severity, container, reason, evidence, now, key)
        if is_new:
            self.notifier.send(alert)
        return alert


def follow(engine: Engine, log: Path, now: datetime) -> int:
    """Handle what was added to the export file. Returns the number of lines.

    The position is saved afterwards, so a crash or a database error repeats lines rather
    than losing them. A line that fails for any other reason would fail again: skip it."""
    cursor = Cursor(**engine.store.get_meta("cursor", {}))
    lines, moved = read_new(log, cursor)
    if moved.lost:
        engine.health.lost("tetragon", now)
    for line in lines:
        try:
            engine.handle_line(line, now)
        except sqlite3.Error:
            raise
        except Exception as e:
            _failed(engine, e, now)
    if moved != cursor:
        engine.store.set_meta("cursor", {"inode": moved.inode, "offset": moved.offset})
    return len(lines)


def tick(engine: Engine, log: Path, now: datetime) -> None:
    """`follow`, for the run loop: nothing may end the watcher."""
    try:
        follow(engine, log, now)
    except Exception as e:
        _failed(engine, e, now)


def _failed(engine: Engine, error: Exception, now: datetime) -> None:
    print(f"error: {type(error).__name__}: {str(error)!r}", file=sys.stderr, flush=True)
    engine.health.error(f"internal error: {type(error).__name__}", now)


def _approval_key(container: Container) -> str:
    return f"watched_at_approval:{container.name}|{container.image_id}"


def _reason(key: ProfileKey) -> str:
    return f"new {key.kind}: {' '.join(key.parts)}"


def _evidence(e: Event) -> str:
    text = {"exec": f"{e.binary} {e.args} (parent {e.parent})",
            "connect": f"{e.binary} {e.args} -> {e.ip}:{e.port}",
            "listen": f"{e.binary} listens on {e.proto} {e.ip}:{e.port}",
            "write": f"{e.binary} wrote {e.path}"}[e.kind]
    return mask_secrets(text)


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3):
            return True
    except (OSError, ValueError, http.client.HTTPException):
        return False
