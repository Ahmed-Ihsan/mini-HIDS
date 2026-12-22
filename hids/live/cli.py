"""The `minihids` command."""
from __future__ import annotations

import argparse
import os
import secrets
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from hids.live.alerts import Alerts
from hids.live.dashboard.server import make_dashboard_server
from hids.live.engine import Engine, tick
from hids.live.health import STALE, Health
from hids.live.identity import DockerResolver
from hids.live.notify import Notifier
from hids.live.profile import Profiles
from hids.live.proxy import make_proxy
from hids.live.server import make_ingest_server
from hids.live.store import Store

_HEALTH_EVERY_S = 30


def data_dir(path: Path) -> Path:
    """It holds what was seen in your containers: owner only."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def load_token(data: Path, name: str = "token") -> str:
    file = data / name
    try:
        token = file.read_text().strip()
    except FileNotFoundError:
        token = ""
    if len(token) >= 32:  # anything shorter is damaged, and an empty one opens the door
        return token
    token = secrets.token_urlsafe(32)
    _write_private(file, token)
    return token


def write_falco_config(path: Path, base_url: str, token: str) -> None:
    """Tell Falco where to send alerts. A file, so the token is not on a command line."""
    text = ("json_output: true\n"
            "buffered_outputs: false\n"
            "http_output:\n"
            "  enabled: true\n"
            f'  url: "{base_url.rstrip("/")}/ingest/falco/{token}"\n'
            "webserver:\n"
            "  enabled: true\n"
            "  listen_address: 0.0.0.0\n")
    _write_private(path, text)


def _write_private(path: Path, text: str) -> None:
    """Replace `path` in one step, readable by its owner only."""
    draft = path.with_name(path.name + ".tmp")
    draft.unlink(missing_ok=True)
    with os.fdopen(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(text)
    draft.replace(path)


def safe(text: str) -> str:
    """Names and paths are attacker-controlled: nothing may drive the terminal."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def _engine(a, notify_url: str | None = None, learn_hours: float = 72) -> Engine:
    store = Store(data_dir(a.data) / "live.db")
    profiles = Profiles(store, timedelta(hours=learn_hours))
    return Engine(store, DockerResolver(a.docker_socket), profiles, Alerts(store, profiles),
                  Notifier(notify_url), Health())


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _cmd_run(a) -> int:
    engine = _engine(a, a.notify_url, a.learn_hours)
    token = load_token(a.data)
    server = make_ingest_server(engine, token, host=a.listen, port=a.port)
    if a.falco_config:
        write_falco_config(a.falco_config, a.falco_url or f"http://127.0.0.1:{a.port}", token)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    print(f"watching {a.tetragon_log}; Falco endpoint http://127.0.0.1:{a.port}"
          f"/ingest/falco/<token in {a.data / 'token'}>", flush=True)
    engine.health.seen("tetragon", _now())  # so a sensor that never writes is noticed
    engine.expect({kind for kind in a.expect_events.split(",") if kind}, _now())
    checked = 0.0
    try:
        while not stop.is_set():
            tick(engine, a.tetragon_log, _now())
            if time.monotonic() - checked >= _HEALTH_EVERY_S:
                try:
                    engine.check_health(_now(), a.falco_health)
                except Exception as e:  # a full disk must not stop the watching
                    print(f"error: health check: {safe(str(e))}", file=sys.stderr, flush=True)
                checked = time.monotonic()
            stop.wait(1)
    finally:
        server.shutdown()
        engine.notifier.close()
    return 0


def _cmd_status(a) -> int:
    engine = _engine(a)
    now = _now()
    beat = engine.store.get_meta("heartbeat")
    if beat is None or now - datetime.fromisoformat(beat) > STALE:
        print(f"watcher: not running (last seen {beat or 'never'})")
    else:
        print("watcher: running")
        for problem in engine.store.get_meta("problems", []):
            print(f"  problem: {safe(problem)}")
    for name, value in engine.store.get_meta("counters", {}).items():
        if value:
            print(f"  {name}: {value}")
    ignored = engine.store.get_meta("ignored", [])
    if ignored:
        print(f"  not profiled (our own): {', '.join(map(safe, ignored))}")
    for container, state in engine.profiles.list(now):
        print(f"{safe(container.name)}  {state}  {len(engine.profiles.keys(container))} keys")
    print(f"open alerts: {len(engine.alerts.list('open'))}")
    return 0


def _cmd_show(a) -> int:
    engine = _engine(a)
    now = _now()
    container = engine.latest(a.name, now)
    print(f"{safe(container.name)}  {engine.profiles.state(container, now)}")
    for number, key in engine.profiles.numbered(container):
        print(f"{number:4}  {key.kind}  {safe(' | '.join(key.parts))}")
    for key in engine.profiles.keys(container, "pending"):
        print(f"   ?  {key.kind}  {safe(' | '.join(key.parts))}  (seen during review)")
    return 0


def _cmd_approve(a) -> int:
    if bool(a.name) == a.all:
        raise ValueError("give a container name or --all, not both")
    engine = _engine(a, a.notify_url)
    if a.all:
        approved = engine.approve_all(_now())
    else:
        approved = [(a.name, len(engine.approve(a.name, _now())))]
    engine.notifier.close()
    for name, alerts in approved:
        print(f"watching {safe(name)}; {alerts} alert(s) for what appeared during review")
    if not approved:
        print("nothing is waiting for review")
    return 0


def _cmd_rate(a) -> int:
    rates = _engine(a).rates(_now())
    for container, hours, profile, falco in rates:
        print(f"{safe(container.name)}  {_rate(profile, hours)}  (falco: {falco})")
    if rates:
        total = sum(profile for _, _, profile, _ in rates)
        print(f"total  {_rate(total, max(hours for _, hours, _, _ in rates))}")
    else:
        print("no container is being watched yet")
    return 0


def _rate(alerts: int, hours: float) -> str:
    if hours < 1:
        return f"too soon: {alerts} alert(s) in {hours * 60:.0f} watched minutes"
    return f"{alerts} alert(s) in {hours:.1f} watched hours = {alerts / hours:.2f}/h"


def _cmd_forget(a) -> int:
    key = _engine(a).forget(a.name, a.number)
    print(f"forgot: {key.kind}  {safe(' | '.join(key.parts))}")
    return 0


def _cmd_alerts(a) -> int:
    for x in _engine(a).alerts.list():
        print(f"{x.id:4}  {x.status:9}  {safe(x.severity)}  {safe(x.container.name)}  "
              f"x{x.count}  {x.last_seen:%Y-%m-%d %H:%M}Z  {safe(x.reason)}")
        print(f"      {safe(x.evidence)}")
    return 0


def _cmd_mark(a) -> int:
    _engine(a).alerts.mark(a.id, a.status)
    print(f"alert {a.id}: {a.status}")
    return 0


def _web_token(a) -> str:
    return load_token(data_dir(a.data), "web-token")  # its own: Falco's must not approve


def _cmd_dashboard(a) -> int:
    server = make_dashboard_server(_engine(a, a.notify_url), _web_token(a), host=a.listen,
                                   port=a.port, public_port=a.public_port,
                                   learn_hours=a.learn_hours)
    print("dashboard ready; `minihids dashboard-url` prints the address", flush=True)
    with server:
        server.serve_forever()
    return 0


def _cmd_dashboard_url(a) -> int:
    print(f"http://127.0.0.1:{a.public_port}/#key={_web_token(a)}")
    return 0


def _cmd_docker_proxy(a) -> int:
    server = make_proxy(a.listen, a.docker_socket)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"answering container lookups on {a.listen}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    env = os.environ.get  # the packaged install is configured this way; flags win
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=Path(env("MINIHIDS_DATA", "data/live")),
                        help="where profiles, alerts and the token are kept")
    common.add_argument("--docker-socket",
                        default=env("MINIHIDS_DOCKER_SOCKET", "/var/run/docker.sock"))
    p = argparse.ArgumentParser(prog="minihids",
                                description="Alerts when a container does something new.")
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, fn, help_):
        c = sub.add_parser(name, parents=[common], help=help_)
        c.set_defaults(fn=fn)
        return c

    run = command("run", _cmd_run, "watch: follow Tetragon and receive Falco alerts")
    log = env("MINIHIDS_TETRAGON_LOG")
    run.add_argument("--tetragon-log", type=Path, default=log, required=not log)
    run.add_argument("--notify-url", default=env("MINIHIDS_NOTIFY_URL"), help="Falcosidekick URL")
    run.add_argument("--falco-health", default=env("MINIHIDS_FALCO_HEALTH"),
                     help="Falco /healthz URL")
    run.add_argument("--expect-events", default=env("MINIHIDS_EXPECT_EVENTS", ""),
                     help="event kinds whose absence is a problem, such as write,connect")
    run.add_argument("--learn-hours", type=float, default=env("MINIHIDS_LEARN_HOURS", "72"))
    run.add_argument("--listen", default=env("MINIHIDS_LISTEN", "127.0.0.1"),
                     help="address the Falco endpoint listens on")
    run.add_argument("--port", type=int, default=env("MINIHIDS_PORT", "8732"))
    run.add_argument("--falco-config", type=Path, default=env("MINIHIDS_FALCO_CONFIG"),
                     help="write Falco's settings, token included, to this file")
    run.add_argument("--falco-url", default=env("MINIHIDS_FALCO_URL"),
                     help="how Falco reaches this endpoint")
    command("status", _cmd_status, "is it watching, and what needs you")
    command("show", _cmd_show, "what was learned about a container").add_argument("name")
    approve = command("approve", _cmd_approve, "start alerting for a container")
    approve.add_argument("name", nargs="?")
    approve.add_argument("--all", action="store_true", help="every container in review")
    approve.add_argument("--notify-url", default=env("MINIHIDS_NOTIFY_URL"))
    command("rate", _cmd_rate, "alerts per watched hour since approval")
    forget = command("forget", _cmd_forget, "remove a learned key")
    forget.add_argument("name")
    forget.add_argument("number", type=int)
    command("alerts", _cmd_alerts, "list alerts")
    mark = command("mark", _cmd_mark, "say what an alert was")
    mark.add_argument("id", type=int)
    mark.add_argument("status", choices=["normal", "dangerous"])
    public = env("MINIHIDS_DASHBOARD_PORT", "8733")
    board = command("dashboard", _cmd_dashboard, "serve the web dashboard")
    board.add_argument("--listen", default=env("MINIHIDS_DASHBOARD_LISTEN", "127.0.0.1"))
    board.add_argument("--port", type=int, default=8733)
    board.add_argument("--public-port", type=int, default=public,
                       help="the port the browser uses, when it differs from --port")
    board.add_argument("--notify-url", default=env("MINIHIDS_NOTIFY_URL"))
    board.add_argument("--learn-hours", type=float, default=env("MINIHIDS_LEARN_HOURS", "72"))
    address = command("dashboard-url", _cmd_dashboard_url, "the address to open, with its key")
    address.add_argument("--public-port", type=int, default=public)
    proxy = command("docker-proxy", _cmd_docker_proxy,
                    "answer container lookups, and nothing else, on a unix socket")
    proxy.add_argument("--listen", required=True, help="path of the socket to create")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except Exception as e:
        print(f"error: {safe(str(e))}", file=sys.stderr)
        return 1
