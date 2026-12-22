import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest

from hids.live.alerts import Alerts
from hids.live.engine import Engine, follow, tick
from hids.live.events import Event, FalcoAlert
from hids.live.health import Health
from hids.live.identity import Container, DockerResolver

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
    engine.handle_event(Event("exec", "abc123abc123", "/usr/bin/id", T0, parent="/usr/bin/runc",
                              runtime_parent=True), T0 + 75 * H)
    assert engine.alerts.list()[-1].reason == "new exec: /usr/bin/id <runtime>"


def watching_web(build):
    engine, sent = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.approve("web", T0 + 73 * H)
    return engine, sent


def test_one_bad_line_does_not_stop_the_rest(build, tmp_path, monkeypatch):
    engine, _ = build()
    handled = []

    def handle(line, now):
        if line == "poison":
            raise RuntimeError("boom")
        handled.append(line)

    monkeypatch.setattr(engine, "handle_line", handle)
    log = tmp_path / "tetragon.log"
    log.write_text("poison\nnext\n")
    assert follow(engine, log, T0) == 2
    assert handled == ["next"]
    assert "internal error: RuntimeError" in engine.health.problems(T0)


def test_database_error_keeps_the_position(build, tmp_path, monkeypatch):
    engine, _ = build()

    def locked(line, now):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(engine, "handle_line", locked)
    log = tmp_path / "tetragon.log"
    log.write_text("a\n")
    with pytest.raises(sqlite3.OperationalError):
        follow(engine, log, T0)
    assert engine.store.get_meta("cursor") is None


def test_tick_survives_any_error(build, tmp_path):
    engine, _ = build()
    unreadable = tmp_path / "tetragon.log"
    unreadable.mkdir()                                   # reading it raises OSError
    tick(engine, unreadable, T0)
    assert engine.health.problems(T0) == ["internal error: IsADirectoryError"]


def test_lost_events_are_a_problem(build, tmp_path):
    engine, _ = build()
    log = tmp_path / "tetragon.log"
    log.write_text("{}\n")
    follow(engine, log, T0)
    log.rename(tmp_path / "gone")
    log.write_text("{}\n")
    follow(engine, log, T0)
    assert "tetragon dropped events" in engine.health.problems(T0)


def test_event_handling_does_not_scan_every_profile(build, monkeypatch):
    engine, _ = build()
    monkeypatch.setattr(engine.profiles, "list",
                        lambda now: pytest.fail("scanned all profiles for one event"))
    engine.handle_event(exec_event("/bin/a"), T0)


def test_flood_of_new_behaviour_is_rolled_up(build):
    engine, sent = watching_web(build)
    now = T0 + 80 * H
    for i in range(100):
        engine.handle_event(exec_event(f"/tmp/x{i}"), now)
    alerts = engine.alerts.list()
    assert len(alerts) == 31 and len(sent.alerts) == 31
    assert (alerts[-1].reason, alerts[-1].count) == (
        "too many new behaviours: further ones are only counted", 70)
    engine.handle_event(exec_event("/tmp/x0"), now)      # a standing alert still counts
    assert engine.alerts.list()[0].count == 2
    engine.handle_event(exec_event("/tmp/later"), now + 2 * M)
    assert engine.alerts.list()[-1].reason == "new exec: /tmp/later /bin/sh"


def test_full_profile_is_a_problem(build, store):
    engine, _ = build()
    engine.profiles.max_keys = 2
    for i in range(4):
        engine.handle_event(exec_event(f"/tmp/x{i}"), T0)
    assert len(engine.profiles.keys(Container("web", "sha256:1"))) == 2
    assert engine.health.counters["not_learned_profile_full"] == 2
    engine.check_health(T0)
    assert any("web" in p and "full" in p for p in store.get_meta("problems"))


def test_forget_numbers_do_not_shift(build):
    engine, _ = build()
    for name in "abcde":
        engine.handle_event(exec_event(f"/bin/{name}"), T0)
    numbers = {k.parts[0]: n for n, k in engine.profiles.numbered(Container("web", "sha256:1"))}
    engine.forget("web", numbers["/bin/b"])
    engine.forget("web", numbers["/bin/d"])
    left = [k.parts[0] for k in engine.profiles.keys(Container("web", "sha256:1"))]
    assert left == ["/bin/a", "/bin/c", "/bin/e"]


def test_unreachable_docker_is_a_problem(build):
    engine, sent = build(DockerResolver("/nonexistent/docker.sock"))
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.check_health(T0)
    assert [a.reason for a in sent.alerts] == ["cannot reach Docker: FileNotFoundError"]


OWN = Container("minihids-falco-1", "sha256:f", ignored=True)


def test_own_container_not_profiled(build, profiles):
    engine, sent = build(Resolver((ID, OWN)))
    engine.handle_event(exec_event("/bin/a"), T0)
    assert profiles.list(T0) == [] and engine.alerts.list() == []


def test_own_container_falco_alert_kept(build):
    engine, sent = build(Resolver((ID, OWN)))
    engine.handle_falco(falco(), T0)
    assert [a.container.name for a in engine.alerts.list()] == ["minihids-falco-1"]
    assert len(sent.alerts) == 1


S = timedelta(seconds=1)
API = "dddddddddddd"


def watch(engine, start, hours):
    """The run loop's health check, every 30 s for `hours`."""
    for i in range(int(hours * 120) + 1):
        engine.check_health(start + i * 30 * S)
    return start + timedelta(hours=hours)


def two_containers(build):
    return build(Resolver((ID, Container("web", "sha256:1")),
                          (API, Container("api", "sha256:9"))))


def test_approve_all_only_review(build):
    engine, _ = two_containers(build)
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.handle_event(exec_event("/bin/pending"), T0 + 73 * H)
    engine.handle_event(exec_event("/bin/b", container=API), T0 + 70 * H)
    assert engine.approve_all(T0 + 74 * H) == [("web", 1)]
    assert dict((c.name, s) for c, s in engine.profiles.list(T0 + 74 * H)) == {
        "web": "watching", "api": "learning"}
    assert engine.approve_all(T0 + 74 * H) == []


def test_rate_counts_watched_time_only(build):
    engine, _ = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    start = watch(engine, T0 + 73 * H, 1)          # watched before approval: not counted
    engine.approve("web", start)
    start = watch(engine, start, 1)
    watch(engine, start + 10 * H, 1)               # stopped for 10 hours in between
    (container, hours, profile, falco_count), = engine.rates(start + 11 * H)
    assert (container.name, profile, falco_count) == ("web", 0, 0)
    assert hours == pytest.approx(2.0, abs=0.02)


def test_rate_excludes_review_and_dangerous_alerts(build):
    engine, _ = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.handle_event(exec_event("/bin/review"), T0 + 73 * H)
    engine.approve("web", T0 + 74 * H)             # raises the review alert at this time
    later = T0 + 75 * H
    engine.handle_event(exec_event("/bin/noise"), later)
    engine.handle_event(exec_event("/bin/noise"), later + M)    # merged: still one
    engine.handle_event(exec_event("/bin/evil"), later)
    engine.alerts.mark(engine.alerts.list()[-1].id, "dangerous")
    engine.handle_falco(falco(), later)
    (_, _, profile, falco_count), = engine.rates(later + M)
    assert (profile, falco_count) == (1, 1)


def test_rate_lists_only_watching(build):
    engine, _ = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    assert engine.rates(T0 + H) == []


def restarted(build):
    engine, sent = build()
    return engine, sent


DOWN = "http://127.0.0.1:1/healthz"


def test_falco_still_starting_is_not_a_problem(build):
    engine, sent = build()
    engine.check_health(T0, DOWN)
    assert sent.alerts == []
    engine.check_health(T0 + 30 * S, DOWN)
    assert [a.reason for a in sent.alerts] == ["falco health check failed"]


def test_standing_problem_is_not_resent_after_restart(build):
    engine, _ = build()
    for i in range(2):
        engine.check_health(T0 + i * 30 * S, DOWN)
    again, sent = restarted(build)
    for i in range(2, 8):
        again.check_health(T0 + i * 30 * S, DOWN)
    assert sent.alerts == []


def test_problem_that_returns_later_is_sent_again(build, store):
    engine, sent = build()
    engine.health.report("x", "broken")
    engine.check_health(T0)
    engine.health.report("x", None)
    for i in range(1, 5):
        engine.check_health(T0 + i * 30 * S)
    engine.health.report("x", "broken")
    engine.check_health(T0 + 5 * 30 * S)
    assert [a.reason for a in sent.alerts] == ["broken", "broken"]


def line(kind_json):
    return json.dumps({"time": T0.isoformat(), **kind_json})


EXEC = line({"process_exec": {"process": {"binary": "/a", "docker": ID}}})
WRITE = line({"process_kprobe": {
    "process": {"binary": "/a", "docker": ID}, "function_name": "security_file_permission",
    "args": [{"file_arg": {"path": "/tmp/x", "permission": "-rw-r--r--"}}]}})


def test_missing_event_kind_is_a_problem(build):
    engine, sent = build()
    engine.expect({"write"}, T0)
    for minute in range(12):
        engine.handle_line(EXEC, T0 + minute * M)          # alive, but no write policy
    engine.check_health(T0 + 11 * M)
    assert ["write events" in a.reason for a in sent.alerts] == [True]


def test_expected_event_kind_arriving_is_fine(build):
    engine, sent = build(Resolver((ID, OWN)))              # our own containers count too
    engine.expect({"write"}, T0)
    engine.handle_line(WRITE, T0 + 10 * M)
    engine.check_health(T0 + 11 * M)
    assert sent.alerts == []


def test_blind_time_is_not_watched_time(build):
    engine, _ = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    start = watch(engine, T0 + 73 * H, 0)
    engine.approve("web", start)
    start = watch(engine, start, 1)
    engine.health.report("docker", "cannot reach Docker: x")
    engine.resolver.problem = "cannot reach Docker: x"
    start = watch(engine, start, 1)
    (_, hours, _, _), = engine.rates(start)
    assert hours == pytest.approx(1.0, abs=0.02)


def test_full_profile_or_falco_down_still_counts_as_watching(build):
    engine, _ = build()
    engine.handle_event(exec_event("/bin/a"), T0)
    start = watch(engine, T0 + 73 * H, 0)
    engine.approve("web", start)
    engine.health.report("profiles", "profile full, no longer learning: web")
    start = watch(engine, start, 1)
    (_, hours, _, _), = engine.rates(start)
    assert hours == pytest.approx(1.0, abs=0.02)


def test_ignored_containers_are_listed(build, store):
    engine, _ = build(Resolver((ID, OWN)))
    engine.handle_event(exec_event("/bin/a"), T0)
    engine.check_health(T0)
    assert store.get_meta("ignored") == ["minihids-falco-1"]
