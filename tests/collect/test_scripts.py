"""Tests for the collector shell scripts and `hids collect probe|record` (SPEC §4.1–4.2)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from hids.cli import main, record_argv
from hids.config import load_config

REPO = Path(__file__).resolve().parents[2]
RECORD = REPO / "collect" / "record.sh"


def run_record(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(RECORD), *args], capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_shellcheck_clean():
    r = subprocess.run(
        ["shellcheck", str(REPO / "collect" / "probe_test.sh"), str(RECORD)],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_record_usage_errors():
    assert run_record().returncode == 64
    assert run_record("bad_name", "--activities", "x").returncode == 64
    assert run_record("session_001").returncode == 64


@pytest.mark.skipif(os.geteuid() == 0, reason="the root check needs a non-root user")
def test_record_requires_root():
    local = REPO / "data" / "raw" / "local"
    session = local / "session_999"
    if session.exists():
        pytest.skip(f"{session} is a real recording")
    existed = local.exists()  # real recordings may have created it already
    r = run_record(session.name, "--activities", "smoke")
    assert r.returncode == 2
    # the root check comes before any mkdir
    assert not session.exists() and local.exists() == existed


def test_record_argv_from_config():
    cfg = load_config()
    assert record_argv(cfg, REPO, "session_004", "browsing,coding") == [
        "sudo", str(REPO / "collect" / "record.sh"), "session_004",
        "--activities", "browsing,coding",
        "--minutes", str(cfg.session_minutes),
        "--file-mb", str(cfg.capture_file_mb),
        "--snaplen", str(cfg.sysdig_snaplen),
        "--image", cfg.sysdig_image,
        "--profile", cfg.profile,
    ]


def test_cli_collect_probe_runs_probe_script_as_root(tmp_path, monkeypatch):
    seen = []

    def fake_run(argv, **kw):
        seen.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr("hids.cli.subprocess.run", fake_run)
    assert main(["--root", str(tmp_path), "collect", "probe"]) == 0
    assert seen == [(["sudo", str(REPO / "collect" / "probe_test.sh"),
                      load_config().sysdig_image], {})]


def test_cli_collect_record_runs_record_argv(tmp_path, monkeypatch):
    seen = []

    def fake_run(argv, **kw):
        seen.append((argv, kw))
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr("hids.cli.subprocess.run", fake_run)
    code = main(["--root", str(tmp_path), "collect", "record", "session_002",
                 "--activities", "browsing"])
    assert code == 7
    argv, kw = seen[0]
    assert argv == record_argv(load_config(), REPO, "session_002", "browsing")
    assert kw == {}  # inherited stdio
