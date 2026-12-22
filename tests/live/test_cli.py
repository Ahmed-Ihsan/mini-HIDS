import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hids.live import cli
from hids.live.alerts import Alerts
from hids.live.identity import Container
from hids.live.normalize import ProfileKey
from hids.live.profile import Profiles
from hids.live.store import Store

from tests.live.fakes import Receiver

ROOT = Path(__file__).parents[2]
WEB = Container("web", "sha256:1")


def seeded(tmp_path):
    """A data directory with a web profile that finished learning an hour ago."""
    store = Store(tmp_path / "live.db")
    profiles = Profiles(store, timedelta(hours=1))
    past = datetime.now(timezone.utc) - timedelta(hours=2)
    nasty = ProfileKey("write", ("/bin/a", "/tmp/\x1b[2J\nfake: ok"))
    profiles.observe(WEB, nasty, past)
    return profiles, Alerts(store, profiles)


def run(tmp_path, *args):
    return cli.main([*args, "--data", str(tmp_path)])


def test_show_approve_forget_mark(tmp_path, capsys):
    profiles, alerts = seeded(tmp_path)
    assert run(tmp_path, "status") == 0
    assert "web" in capsys.readouterr().out
    assert run(tmp_path, "show", "web") == 0
    shown = capsys.readouterr().out
    assert "review" in shown and "1  write" in shown
    assert "\x1b" not in shown and "\nfake: ok" not in shown
    assert run(tmp_path, "approve", "web") == 0
    assert profiles.state(WEB, datetime.now(timezone.utc)) == "watching"
    alert, _ = alerts.add("falco", "Notice", WEB, "shell\x07", "e",
                          datetime.now(timezone.utc))
    assert run(tmp_path, "mark", str(alert.id), "dangerous") == 0
    assert run(tmp_path, "alerts") == 0
    listed = capsys.readouterr().out
    assert "dangerous" in listed and "\x07" not in listed
    assert run(tmp_path, "forget", "web", "1") == 0
    assert profiles.keys(WEB) == []


def test_errors_are_one_line(tmp_path, capsys):
    assert run(tmp_path, "approve", "nothing") == 1
    assert capsys.readouterr().err == "error: no profile for nothing\n"


def test_status_says_when_nothing_is_watching(tmp_path, capsys):
    assert run(tmp_path, "status") == 0
    assert "not running" in capsys.readouterr().out


def test_token_is_private_and_stable(tmp_path):
    data = tmp_path / "live"
    token = cli.load_token(cli.data_dir(data))
    assert len(token) >= 32 and cli.load_token(data) == token
    assert stat.S_IMODE((data / "token").stat().st_mode) == 0o600
    assert stat.S_IMODE(data.stat().st_mode) == 0o700


def test_live_imports_stdlib_only():
    code = ("import sys, hids.live.cli; "
            "bad = [m for m in ('polars', 'numpy', 'yaml', 'torch', 'hids.bench') "
            "if m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize("broken", ["", "short"])
def test_unusable_token_is_replaced(tmp_path, broken):
    (tmp_path / "token").write_text(broken)
    token = cli.load_token(tmp_path)
    assert len(token) >= 32 and (tmp_path / "token").read_text() == token
    assert stat.S_IMODE((tmp_path / "token").stat().st_mode) == 0o600


def test_approve_all_and_rate(tmp_path, capsys):
    profiles, alerts = seeded(tmp_path)
    assert run(tmp_path, "approve", "--all") == 0
    assert "web" in capsys.readouterr().out
    assert run(tmp_path, "rate") == 0
    assert "too soon" in capsys.readouterr().out
    store = Store(tmp_path / "live.db")
    store.set_meta("watched_s", 4 * 3600)
    alerts.add("profile", "warning", WEB, "new exec: x", "e",
               datetime.now(timezone.utc) + timedelta(seconds=1))
    assert run(tmp_path, "rate") == 0
    out = capsys.readouterr().out
    assert "0.25/h" in out and "total" in out


@pytest.mark.parametrize("args", [["approve"], ["approve", "web", "--all"]])
def test_approve_needs_a_name_or_all(tmp_path, capsys, args):
    seeded(tmp_path)
    assert run(tmp_path, *args) == 1
    assert "name or --all" in capsys.readouterr().err


def test_approve_notifies(tmp_path, monkeypatch):
    profiles, _ = seeded(tmp_path)
    profiles.observe(WEB, ProfileKey("exec", ("/bin/x", "/bin/sh")), datetime.now(timezone.utc))
    receiver = Receiver()
    monkeypatch.setenv("MINIHIDS_NOTIFY_URL", receiver.url)
    assert run(tmp_path, "approve", "web") == 0
    receiver.close()
    assert [b["rule"] for b in receiver.bodies] == ["new exec: /bin/x /bin/sh"]


ENV = {"MINIHIDS_DATA": "/d", "MINIHIDS_DOCKER_SOCKET": "/s", "MINIHIDS_TETRAGON_LOG": "/t.log",
       "MINIHIDS_NOTIFY_URL": "http://n/", "MINIHIDS_FALCO_HEALTH": "http://f/healthz",
       "MINIHIDS_LEARN_HOURS": "24", "MINIHIDS_LISTEN": "0.0.0.0", "MINIHIDS_PORT": "9000",
       "MINIHIDS_FALCO_CONFIG": "/c.yaml", "MINIHIDS_FALCO_URL": "http://core:9000"}


def test_environment_sets_defaults(monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    a = cli.build_parser().parse_args(["run"])
    assert (str(a.data), a.docker_socket, str(a.tetragon_log), a.notify_url, a.falco_health,
            a.learn_hours, a.listen, a.port, str(a.falco_config), a.falco_url) == (
        "/d", "/s", "/t.log", "http://n/", "http://f/healthz", 24.0, "0.0.0.0", 9000,
        "/c.yaml", "http://core:9000")


def test_flag_wins(monkeypatch):
    monkeypatch.setenv("MINIHIDS_PORT", "9000")
    a = cli.build_parser().parse_args(["run", "--tetragon-log", "x", "--port", "9100"])
    assert a.port == 9100


def test_defaults_without_environment(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    a = cli.build_parser().parse_args(["run", "--tetragon-log", "x"])
    assert (a.listen, a.port, a.learn_hours, a.falco_config) == ("127.0.0.1", 8732, 72.0, None)
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run"])


def test_falco_config_written_private(tmp_path):
    path = tmp_path / "falco.yaml"
    path.write_text("old")
    cli.write_falco_config(path, "http://core:8732/", "tok-_123")
    text = path.read_text()
    assert 'url: "http://core:8732/ingest/falco/tok-_123"' in text
    assert "json_output: true" in text and "webserver:" in text
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_module_runs():
    done = subprocess.run([sys.executable, "-m", "hids.live", "--help"], cwd=ROOT,
                          capture_output=True, text=True)
    assert done.returncode == 0 and "docker-proxy" in done.stdout


def test_status_names_what_it_does_not_profile(tmp_path, capsys):
    Store(tmp_path / "live.db").set_meta("ignored", ["minihids-falco-1"])
    assert run(tmp_path, "status") == 0
    assert "not profiled (our own): minihids-falco-1" in capsys.readouterr().out


def test_expected_events_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("MINIHIDS_EXPECT_EVENTS", "write,connect")
    assert cli.build_parser().parse_args(["run", "--tetragon-log", "x"]).expect_events == (
        "write,connect")
