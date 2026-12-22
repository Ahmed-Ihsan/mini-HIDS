"""Is the watcher still seeing things? A security tool must not go blind silently."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta

STALE = timedelta(seconds=90)  # three missed health checks: the watcher is not running


class Health:
    def __init__(self, silent_after: timedelta = timedelta(minutes=10)) -> None:
        self.counters: Counter = Counter()
        self._silent_after = silent_after
        self._seen: dict[str, datetime] = {}
        self._lost: dict[str, datetime] = {}
        self._reported: dict[str, str] = {}
        self._errors: dict[str, datetime] = {}

    def seen(self, source: str, now: datetime) -> None:
        """Data arrived. Only for sensors that are never quiet when healthy."""
        self._seen[source] = now

    def count(self, name: str) -> None:
        self.counters[name] += 1

    def lost(self, source: str, now: datetime) -> None:
        """A sensor said it dropped events."""
        self.count(f"{source}_drops")
        self._lost[source] = now

    def error(self, problem: str, now: datetime) -> None:
        """Something failed in the watcher itself; shown for a while after the last time."""
        self.count("errors")
        self._errors[problem] = now

    def report(self, source: str, problem: str | None) -> None:
        """Set, or with `None` clear, a problem found by checking."""
        if problem is None:
            self._reported.pop(source, None)
        else:
            self._reported[source] = problem

    def blind(self, now: datetime) -> bool:
        """Whether behaviour could be passing unseen right now."""
        limit = self._silent_after
        return (any(now - last > limit for last in self._seen.values())
                or ("tetragon" in self._lost and now - self._lost["tetragon"] <= limit)
                or any(now - when <= limit for when in self._errors.values())
                or "docker" in self._reported)

    def problems(self, now: datetime) -> list[str]:
        limit = self._silent_after
        minutes = int(limit.total_seconds() // 60)
        silent = [f"no data from {source} for over {minutes} minutes"
                  for source, last in self._seen.items() if now - last > limit]
        lost = [f"{source} dropped events" for source, when in self._lost.items()
                if now - when <= limit]
        errors = [problem for problem, when in self._errors.items() if now - when <= limit]
        return silent + lost + errors + list(self._reported.values())
