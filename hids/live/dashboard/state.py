"""What the dashboard shows, built from the database. Nothing here changes it."""
from __future__ import annotations

import ipaddress
from collections import Counter
from datetime import datetime, timedelta

from hids.live.alerts import Alert
from hids.live.engine import Engine
from hids.live.health import STALE
from hids.live.identity import Container
from hids.live.normalize import visible

KINDS = ("exec", "connect", "listen", "write")
MAX_ALERTS = 500  # a page cannot usefully hold more; open ones go first
_BUCKETS = 12


def overview(engine: Engine, now: datetime, learn_hours: float = 72) -> dict:
    beat = engine.store.get_meta("heartbeat")
    running = beat is not None and now - datetime.fromisoformat(beat) <= STALE
    alerts = sorted(engine.alerts.list(), key=lambda a: a.last_seen, reverse=True)
    open_alerts = Counter(a.container.name for a in alerts if a.status == "open")
    unsettled = [a for a in alerts if a.status == "open"]
    crit = sum(a.source == "falco" for a in unsettled)
    # what still needs a decision must never be pushed out by what is newer
    chosen = sorted(alerts, key=lambda a: (a.status != "open",
                                           a.status == "open" and a.source != "falco",
                                           -a.last_seen.timestamp()))[:MAX_ALERTS]
    chosen.sort(key=lambda a: a.last_seen, reverse=True)
    containers = [_row(engine, c, state, open_alerts[c.name], now)
                  for c, state in _latest(engine, now).values()]
    rates = engine.rates(now)
    return {
        "now": now.isoformat(), "last_seen": beat, "running": running,
        "learn_hours": learn_hours,
        "problems": [visible(p) for p in engine.store.get_meta("problems", [])],
        "counters": engine.store.get_meta("counters", {}),
        "ignored": engine.store.get_meta("ignored", []),
        "containers": containers,
        "alerts": [_alert(a) for a in chosen], "alerts_total": len(alerts),
        "open": {"crit": crit, "new": len(unsettled) - crit},
        "open_hidden": len(unsettled) - sum(a.status == "open" for a in chosen),
        "rate": {"alerts": sum(profile for _, _, profile, _ in rates),
                 "hours": max(hours for _, hours, _, _ in rates)} if rates else None,
    }


def container(engine: Engine, name: str, now: datetime) -> dict:
    found = engine.latest(name, now)
    keys = [{"number": number, "kind": key.kind, "parts": [visible(x) for x in key.parts],
             "pending": pending}
            for status, pending in (("learned", False), ("pending", True))
            for number, key in engine.profiles.numbered(found, status)]
    curve, since = _curve(engine, found, [k["number"] for k in keys if not k["pending"]], now)
    return {"name": found.name, "image": _short(found.image_id),
            "state": engine.profiles.state(found, now), "keys": keys,
            "curve": curve, "curve_from": since}


def _latest(engine: Engine, now: datetime) -> dict[str, tuple[Container, str]]:
    """One profile for each container name: its newest image."""
    return {c.name: (c, state) for c, state in engine.profiles.list(now)}


def _row(engine: Engine, c: Container, state: str, open_alerts: int, now: datetime) -> dict:
    profile = engine.store.profile(c.name, c.image_id)
    review_at = datetime.fromisoformat(profile["review_at"])
    keys = engine.profiles.keys(c)
    kinds = Counter(key.kind for key in keys)
    external = sorted({(key.parts[1], key.parts[2]) for key in keys
                       if key.kind == "connect" and _public(key.parts[1])})
    return {
        "name": c.name, "image": _short(c.image_id), "state": state,
        "review_at": profile["review_at"],
        "hours_left": max(0, round((review_at - now) / timedelta(hours=1))),
        "kinds": {kind: kinds[kind] for kind in KINDS}, "total": len(keys),
        "open_alerts": open_alerts,
        "external": [{"net": net, "port": port} for net, port in external],
    }


def _curve(engine: Engine, c: Container, ids: list[int],
           now: datetime) -> tuple[list[int] | None, str | None]:
    """How many keys were known at each of twelve moments since times were first recorded.
    Older keys have no time and count from the start."""
    times = engine.store.key_times(engine.store.profile(c.name, c.image_id)["id"])
    learned = sorted(datetime.fromisoformat(times[i]) for i in ids if i in times)
    if not learned:
        return None, None
    start, older = learned[0], len(ids) - len(learned)
    step = max(now - start, timedelta(0)) / (_BUCKETS - 1)
    return ([older + sum(t <= start + i * step for t in learned) for i in range(_BUCKETS)],
            start.isoformat())


def _public(network: str) -> bool:
    try:
        return ipaddress.ip_network(network, strict=False).is_global
    except ValueError:
        return False


def _short(image_id: str) -> str:
    return image_id.removeprefix("sha256:")[:12]


def _alert(a: Alert) -> dict:
    return {"id": a.id, "source": a.source, "severity": a.severity, "name": visible(a.container.name),
            "image": _short(a.container.image_id), "reason": visible(a.reason),
            "evidence": visible(a.evidence),
            "count": a.count, "first_seen": a.first_seen.isoformat(),
            "last_seen": a.last_seen.isoformat(), "status": a.status,
            "kind": a.key.kind if a.key else None,
            "external": bool(a.key and a.key.kind == "connect" and _public(a.key.parts[1])),
            "parts": [visible(x) for x in a.key.parts] if a.key else None}
