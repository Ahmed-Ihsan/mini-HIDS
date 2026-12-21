import json
from datetime import timedelta
from pathlib import Path

import pytest

from hids.live.alerts import Alerts
from hids.live.engine import Engine, follow
from hids.live.events import Event, FalcoAlert
from hids.live.health import Health
from hids.live.identity import Container

from tests.live.conftest import H, T0

FIXTURES = Path(__file__).parent / "fixtures"
ID = "abc123abc123"
M = timedelta(minutes=1)


class Resolver:
    def __init__(self, *known):
        self.containers = dict(known or [(ID, Container("web", "sha256:1"))])

    def resolve(self, container_id):
        return self.containers.get(container_id)


class AnyResolver:
    def resolve(self, container_id):
        return Container("minihids-probe", "sha256:1")


class Sent:
    dropped = 0

    def __init__(self):
        self.alerts = []

    def send(self, alert):
        self.alerts.append(alert)


@pytest.fixture
def build(store, profiles):
    def build(resolver=None):
        sent = Sent()
        engine = Engine(store, resolver or Resolver(), profiles, Alerts(store, profiles),
                        sent, Health())
        return engine, sent
    return build


def exec_event(binary, args="", container=ID):
    return Event("exec", container, binary, T0, parent="/bin/sh", args=args)


def falco(rule="Terminal shell in container", container=ID, output="shell", name=""):
    return FalcoAlert(container, rule, "Notice", output, T0, name)


def test_learn_review_watch_flow(build, profiles):
    engine, sent = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.handle_event(exec_event("/bin/review"), T0 + 73 * H)
    pending, = engine.approve("web", T0 + 74 * H)       # seen during review: not accepted
    assert pending.reason == "new exec: /bin/review /bin/sh"
    engine.handle_event(exec_event("/bin/a"), T0 + 75 * H)
    engine.handle_event(exec_event("/bin/id", "--token hunter2"), T0 + 75 * H)
    engine.handle_event(exec_event("/bin/id", "--token hunter2"), T0 + 76 * H)
    alert = engine.alerts.list()[-1]
    assert (alert.source, alert.severity, alert.reason, alert.count) == (
        "profile", "warning", "new exec: /bin/id /bin/sh", 2)
    assert "hunter2" not in alert.evidence and "***" in alert.evidence
    assert [a.id for a in sent.alerts] == [pending.id, alert.id]     # once each


def test_approve_unknown_name_raises(build):
    engine, _ = build()
    with pytest.raises(ValueError, match="no profile"):
        engine.approve("nothing", T0)


def test_unresolved_counted(build):
    engine, sent = build()
    engine.handle_event(exec_event("/bin/a", container="ffffffffffff"), T0)
    assert engine.health.counters["unresolved"] == 1 and engine.alerts.list() == []


def test_falco_alert_for_container_and_host(build):
    engine, sent = build()
    engine.handle_falco(falco(output="cmd --password=hunter2"), T0)
    engine.handle_falco(falco(container=None, rule="Host rule"), T0)
    web, host = engine.alerts.list()
    assert (web.source, web.severity, web.container.name) == ("falco", "Notice", "web")
    assert "hunter2" not in web.evidence
    assert host.container == Container("host", "")
    assert len(sent.alerts) == 2


def test_falco_alert_survives_a_dead_container(build):
    engine, _ = build()
    engine.handle_falco(falco(container="ffffffffffff", name="gone"), T0)
    assert engine.alerts.list()[0].container == Container("gone", "")


def test_falco_drop_is_health(build):
    engine, _ = build()
    engine.handle_falco(falco(rule="Falco internal: syscall event drop", container=None), T0)
    assert engine.alerts.list() == []
    assert engine.health.counters["falco_drops"] == 1


def test_forget_key(build):
    engine, _ = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.approve("web", T0 + 73 * H)
    engine.forget("web", 1)
    engine.handle_event(exec_event("/bin/a"), T0 + 75 * H)
    assert [a.reason for a in engine.alerts.list()] == ["new exec: /bin/a /bin/sh"]
    with pytest.raises(ValueError):
        engine.forget("web", 9)


def test_new_image_notice(build):
    engine, sent = build(Resolver((ID, Container("web", "sha256:1")),
                                  ("bbbbbbbbbbbb", Container("web", "sha256:2"))))
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.handle_event(exec_event("/bin/a", container="bbbbbbbbbbbb"), T0 + H)
    engine.handle_event(exec_event("/bin/b", container="bbbbbbbbbbbb"), T0 + H)
    notice, = engine.alerts.list()
    assert (notice.severity, notice.reason) == ("info", "new image: learning again")


def test_bad_line_counted_not_fatal(build, profiles):
    engine, _ = build()
    engine.handle_line("{broken", T0)
    engine.handle_line(json.dumps({"time": T0.isoformat(), "process_exec": {
        "process": {"binary": "/bin/a", "docker": ID}}}), T0)
    assert engine.health.counters["unparsed"] == 1
    assert len(profiles.keys(Container("web", "sha256:1"))) == 1


def test_follow_resumes_after_restart(build, store, tmp_path):
    log = tmp_path / "tetragon.log"
    log.write_text("{broken\n")
    engine, _ = build()
    assert follow(engine, log, T0) == 1
    again, _ = build()
    assert follow(again, log, T0) == 0


def test_health_notified_once(build, store):
    engine, sent = build()
    engine.health.seen("tetragon", T0)
    engine.check_health(T0 + 11 * M)
    engine.check_health(T0 + 12 * M)
    problem, = sent.alerts
    assert "tetragon" in problem.reason
    assert store.get_meta("problems") == [problem.reason]
    assert store.get_meta("heartbeat") == (T0 + 12 * M).isoformat()


def test_replay_fixtures(build):
    """Learn from the probe's first container, watch the second: real data, real noise."""
    lines = (FIXTURES / "tetragon.jsonl").read_text().splitlines()
    first_id = json.loads(lines[0])["process_exec"]["process"]["docker"]
    first = [line for line in lines if first_id in line]
    second = [line for line in lines if first_id not in line]
    engine, _ = build(AnyResolver())
    for line in first:
        engine.handle_line(line, T0)
    engine.approve("minihids-probe", T0 + 73 * H)
    for line in second:
        engine.handle_line(line, T0 + 74 * H)
    # example.com answered from another network: the known limit of keying on addresses
    assert [a.reason for a in engine.alerts.list()] == [
        "new connect: /usr/bin/curl 172.66.147.0/24 443"]
    engine.handle_event(Event("exec", "abc123abc123", "/usr/bin/id", T0, parent="/usr/bin/runc"),
                        T0 + 75 * H)
    assert engine.alerts.list()[-1].reason == "new exec: /usr/bin/id <runtime>"
