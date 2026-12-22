import http.client
import json
import re
import stat
import threading
from datetime import timedelta
from pathlib import Path

import pytest

from hids.live import cli
from hids.live.dashboard import state
from hids.live.alerts import Alerts
from hids.live.dashboard.server import make_dashboard_server
from hids.live.dashboard.state import container, overview
from hids.live.engine import Engine
from hids.live.health import Health
from hids.live.identity import Container
from hids.live.normalize import ProfileKey
from hids.live.notify import Notifier

from tests.live.conftest import A, B, H, T0, WEB

OLD_WEB = Container("web", "sha256:0ld")
API = Container("api", "sha256:abcdef0123456789")
LATER = T0 + 73 * H


def net(address, port="443"):
    return ProfileKey("connect", ("/bin/c", address, port))


@pytest.fixture
def engine(store, profiles):
    return Engine(store, None, profiles, Alerts(store, profiles), Notifier(None), Health())


def named(state, name):
    (found,) = [c for c in state["containers"] if c["name"] == name]
    return found


def test_one_row_per_name_and_states(engine, profiles):
    profiles.observe(OLD_WEB, A, T0 - 100 * H)
    profiles.observe(WEB, A, T0)
    profiles.observe(API, A, LATER)
    state = overview(engine, LATER)
    assert [c["name"] for c in state["containers"]] == ["web", "api"]
    assert named(state, "web")["state"] == "review"
    assert named(state, "web")["image"] == "1"
    api = named(state, "api")
    assert (api["state"], api["image"], api["hours_left"]) == ("learning", "abcdef012345", 72)


def test_kinds_alerts_and_public_destinations(engine, profiles):
    for key in (A, B, net("10.0.0.0/24"), net("93.184.216.0/24")):
        profiles.observe(WEB, key, T0)
    engine.approve("web", LATER)
    engine._raise("profile", "warning", WEB, "new exec: /x y", "/x", LATER, A)
    state = overview(engine, LATER)
    web = named(state, "web")
    assert web["kinds"] == {"exec": 1, "connect": 2, "listen": 0, "write": 1}
    assert (web["total"], web["open_alerts"]) == (4, 1)
    assert web["external"] == [{"net": "93.184.216.0/24", "port": "443"}]
    (alert,) = state["alerts"]
    assert (alert["name"], alert["reason"], alert["status"], alert["kind"]) == (
        "web", "new exec: /x y", "open", "exec")
    assert state["alerts_total"] == 1 and alert["external"] is False
    engine._raise("profile", "warning", WEB, "new connect: far", "/c", LATER,
                  net("93.184.216.0/24", "4444"))
    assert [a["external"] for a in overview(engine, LATER)["alerts"] if a["kind"] == "connect"] == [
        True]


def test_rate_and_watcher_state(engine, profiles, store):
    state = overview(engine, T0)
    assert (state["running"], state["rate"], state["containers"]) == (False, None, [])
    profiles.observe(WEB, A, T0)
    engine.approve("web", LATER)
    store.set_meta("watched_s", 7200)
    store.set_meta("heartbeat", LATER.isoformat())
    store.set_meta("problems", ["falco health check failed"])
    state = overview(engine, LATER + timedelta(seconds=30))
    assert state["running"] is True
    assert state["problems"] == ["falco health check failed"]
    assert state["rate"] == {"alerts": 0, "hours": 2.0}


def test_container_keys_and_curve(engine, profiles, store):
    profiles.observe(WEB, A, T0)
    profiles.observe(WEB, B, T0)
    profile_id = store.profile("web", "sha256:1")["id"]
    ids = [number for number, _ in profiles.numbered(WEB)]
    # the first key predates the record, the second was learned two hours ago
    store._write("DELETE FROM key_times WHERE key_id=?", ids[0])
    store._write("UPDATE key_times SET at=? WHERE key_id=?", (T0 + 10 * H).isoformat(), ids[1])
    found = container(engine, "web", T0 + 12 * H)
    assert profile_id and [k["number"] for k in found["keys"]] == ids
    assert found["keys"][0] == {"number": ids[0], "kind": "exec",
                                "parts": ["/bin/a", "<runtime>"], "pending": False}
    assert found["curve"] == [2] * 12   # one known before the record, one at its start
    with pytest.raises(ValueError, match="no profile"):
        container(engine, "nope", T0)


def test_new_keys_get_a_time(profiles, store):
    profiles.observe(WEB, A, T0)
    profiles.observe(WEB, A, T0 + H)
    assert len(store._query("SELECT at FROM key_times")) == 1


@pytest.fixture
def server(engine):
    server = make_dashboard_server(engine, "secret-token", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, method, path, body=None, token="secret-token", headers=None):
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    send = {"Host": f"127.0.0.1:{port}"}
    if token:
        send["Authorization"] = f"Bearer {token}"
    if body is not None:
        send["Content-Type"] = "application/json"
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
    send.update(headers or {})
    connection.request(method, path, body=body, headers=send)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, response, data


def test_api_needs_the_token(server):
    assert call(server, "GET", "/api/state", token=None)[0] == 401
    assert call(server, "GET", "/api/state", token="wrong")[0] == 401
    assert call(server, "POST", "/api/approve", {"all": True}, token=None)[0] == 401
    status, _, data = call(server, "GET", "/api/state")
    assert status == 200 and json.loads(data)["containers"] == []


def test_foreign_host_and_origin_are_refused(server):
    port = server.server_address[1]
    assert call(server, "GET", "/api/state", headers={"Host": "evil.example"})[0] == 403
    assert call(server, "GET", "/", headers={"Host": f"evil.example:{port}"})[0] == 403
    for headers in ({"Origin": "http://evil.example"}, {"Origin": "null"},
                    {"Content-Type": "text/plain"}):
        assert call(server, "POST", "/api/approve", {"all": True}, headers=headers)[0] == 403
    same = {"Origin": f"http://localhost:{port}", "Host": f"localhost:{port}"}
    assert call(server, "POST", "/api/approve", {"all": True}, headers=same)[0] == 200


def test_static_files_and_headers(server):
    for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"),
                       ("/app.css", "text/css")):
        status, response, data = call(server, "GET", path, token=None)
        assert status == 200 and data and response.headers["Content-Type"].startswith(kind)
        policy = response.headers["Content-Security-Policy"]
        assert "default-src 'none'" in policy and "unsafe" not in policy
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Referrer-Policy"] == "no-referrer"
    for path in ("/../cli.py", "/static/app.js", "/state.py", "/%2e%2e/cli.py"):
        assert call(server, "GET", path, token=None)[0] == 404


def test_actions_change_the_database(server, engine, profiles):
    profiles.observe(WEB, A, T0)
    profiles.observe(WEB, B, T0)
    (first, _), _ = profiles.numbered(WEB)
    assert call(server, "POST", "/api/forget", {"name": "web", "number": first})[0] == 200
    assert profiles.keys(WEB) == [B]
    assert call(server, "POST", "/api/approve", {"name": "web"})[0] == 400  # still learning
    profiles._store._write("UPDATE profiles SET review_at=?", T0.isoformat())
    assert call(server, "POST", "/api/approve", {"name": "web"})[0] == 200
    assert profiles.approved_at(WEB) is not None
    engine._raise("profile", "warning", WEB, "new exec: /bin/a", "/bin/a", LATER, A)
    (alert,) = engine.alerts.list()
    assert call(server, "POST", "/api/mark", {"ids": [alert.id], "status": "normal"})[0] == 200
    assert engine.alerts.list()[0].status == "normal" and A in profiles.keys(WEB)
    status, _, data = call(server, "GET", "/api/container?name=web")
    assert status == 200 and len(json.loads(data)["keys"]) == 2


@pytest.mark.parametrize("path,body", [
    ("/api/mark", {"ids": [999], "status": "normal"}),
    ("/api/mark", {"ids": "1", "status": "normal"}),
    ("/api/mark", {"ids": [1], "status": "gone"}),
    ("/api/forget", {"name": "web"}),
    ("/api/forget", {"name": "web", "number": "1"}),
    ("/api/approve", {}),
    ("/api/approve", [1]),
    ("/api/approve", b"{"),
])
def test_bad_requests(server, path, body):
    status, _, data = call(server, "POST", path, body)
    assert status == 400 and "error" in json.loads(data)


def test_large_body_is_refused(server):
    assert call(server, "POST", "/api/mark", b"x" * 100_000)[0] == 413


def test_unknown_container_is_404(server):
    assert call(server, "GET", "/api/container?name=nope")[0] == 404


def test_dashboard_url(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("MINIHIDS_DASHBOARD_PORT", "9999")
    assert cli.main(["dashboard-url", "--data", str(tmp_path)]) == 0
    url = capsys.readouterr().out.strip()
    token_file = tmp_path / "web-token"
    assert url == f"http://127.0.0.1:9999/#key={token_file.read_text()}"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    assert cli.main(["dashboard-url", "--data", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == url
    assert not (tmp_path / "token").exists()   # not the Falco one


def raise_alert(engine, reason, at, source="profile", status=None):
    alert = engine._raise(source, "warning", WEB, reason, "x", at, A)
    if status:
        engine.store.set_alert_status(alert.id, status)


def test_an_old_open_alert_is_never_pushed_out(engine, monkeypatch):
    monkeypatch.setattr(state, "MAX_ALERTS", 3)
    raise_alert(engine, "Terminal shell in container", T0, source="falco")
    for i in range(10):
        raise_alert(engine, f"noise {i}", T0 + (i + 1) * H, status="normal")
    shown = overview(engine, LATER)
    assert len(shown["alerts"]) == 3 and shown["alerts_total"] == 11
    assert "Terminal shell in container" in [a["reason"] for a in shown["alerts"]]
    assert (shown["open"], shown["open_hidden"]) == ({"crit": 1, "new": 0}, 0)
    assert [a["last_seen"] for a in shown["alerts"]] == sorted(
        (a["last_seen"] for a in shown["alerts"]), reverse=True)


def test_open_alerts_beyond_the_cap_are_counted(engine, monkeypatch):
    monkeypatch.setattr(state, "MAX_ALERTS", 2)
    raise_alert(engine, "shell", T0, source="falco")
    for i in range(3):
        raise_alert(engine, f"new {i}", T0 + (i + 1) * H)
    shown = overview(engine, LATER)
    assert shown["open"] == {"crit": 1, "new": 3} and shown["open_hidden"] == 2
    assert "shell" in [a["reason"] for a in shown["alerts"]]


def test_control_characters_are_shown_not_obeyed(engine, profiles, store):
    nasty = ProfileKey("write", ("/tmp/‮gnp.sh", "/tmp/a\nparent /usr/sbin/nginx"))
    profiles.observe(WEB, nasty, T0)
    engine._raise("profile", "warning", WEB, "new write: ‮x", "a\x1b[2Jb⁦c", LATER, nasty)
    store.set_meta("problems", ["bad ‮ thing"])
    text = json.dumps([overview(engine, LATER), container(engine, "web", LATER)],
                      ensure_ascii=False)
    assert not any(c in text for c in "‮⁦\x1b") and "\\\\u202e" in text
    (key,) = container(engine, "web", LATER)["keys"]
    assert "\n" not in key["parts"][1]


def test_any_loopback_port_is_accepted_but_origin_must_match(server):
    forwarded = {"Host": "localhost:9999"}
    assert call(server, "GET", "/api/state", headers=forwarded)[0] == 200
    ok = dict(forwarded, Origin="http://localhost:9999")
    assert call(server, "POST", "/api/approve", {"all": True}, headers=ok)[0] == 200
    other = dict(forwarded, Origin="http://localhost:3000")
    assert call(server, "POST", "/api/approve", {"all": True}, headers=other)[0] == 403
    assert call(server, "GET", "/api/state", headers={"Host": "localhost.evil.example:833"})[0] == 403


def test_new_key(tmp_path, capsys):
    assert cli.main(["dashboard-url", "--data", str(tmp_path)]) == 0
    old = capsys.readouterr().out
    assert cli.main(["dashboard-url", "--data", str(tmp_path), "--new-key"]) == 0
    new = capsys.readouterr().out
    assert new != old and new.strip().endswith((tmp_path / "web-token").read_text())


def test_published_port_cannot_be_taken_by_another_user():
    """While the dashboard is down, a port under 1024 cannot be taken over to collect keys."""
    compose = (Path(__file__).parents[2] / "deploy" / "compose.yaml").read_text()
    (port,) = re.findall(r"127\.0\.0\.1:\$\{MINIHIDS_DASHBOARD_PORT:-(\d+)\}:8733", compose)
    assert int(port) < 1024
