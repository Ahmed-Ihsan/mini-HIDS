"""Tests for post-capture validation (SPEC §4.3, §12.8 Collection row)."""
import json
from datetime import datetime, timedelta, timezone

from hids.cli import main
from hids.collect.manifest import build_manifest, write_manifest
from hids.collect.validate import (
    EXCLUDED_PROCS,
    VALIDATE_FORMAT,
    count_excluded,
    validate_session,
)
from hids.config import load_config

CID = "0123456789abcdef" * 4


def line(name, cid, exe):
    return f"{name}\t{cid}\t{exe}"


def test_count_excluded():
    clean = [line("bash", "f" * 12, "/usr/bin/bash"),
             line("firefox", "f" * 12, "/usr/lib/firefox/firefox")]
    assert count_excluded(clean, CID, "/p/.venv/") == 0
    excluded = [line("conmon", "f" * 12, "/usr/bin/conmon"),
                line("bash", CID[:12], "/usr/bin/bash"),
                line("bash", "f" * 12, "/p/.venv/bin/python")]
    assert count_excluded(excluded, CID, "/p/.venv/") == 3
    assert count_excluded([line("sysdig", CID[:12], "/p/.venv/bin/sysdig")],
                          CID, "/p/.venv/") == 1
    assert EXCLUDED_PROCS >= {"sysdig", "conmon", "podman", "crun"}
    assert VALIDATE_FORMAT == "*%proc.name\t%container.id\t%proc.exepath"


def write_session(root, drops):
    d = root / "session_001"
    d.mkdir(parents=True)
    (d / "capture-000.scap.gz").write_bytes(b"")
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=2)))
    m = build_manifest(
        session_id="session_001", start_time=t0.isoformat(),
        end_time=(t0 + timedelta(minutes=30)).isoformat(),
        activities=["browsing"], profile="workstation-default", hostname="host-1",
        kernel_version="k", sysdig_version="0.41.4",
        container_image="docker.io/sysdig/sysdig@sha256:abc", driver="modern_bpf",
        snaplen=1, exclusion_filter="F", recorder_container_id=CID,
        files=["capture-000.scap.gz"], drops=drops,
    )
    write_manifest(d, m)
    return d


def fake_read(lines):
    def read(path, image, fmt):
        assert image == load_config().sysdig_image
        assert fmt == VALIDATE_FORMAT
        return iter(lines)
    return read


def test_synthetic_capture_with_excluded_process_is_invalid(tmp_path):
    d = write_session(tmp_path, {"total_events": 10, "dropped": 0, "drop_pct": 0.0})
    m = validate_session(d, load_config(), "/p/.venv/",
                         read=fake_read([line("sysdig", "f" * 12, "/usr/bin/sysdig")]))
    v = m["validation"]
    assert v["status"] == "invalid" and v["excluded_events_found"] == 1
    on_disk = json.loads((d / "manifest.json").read_text())["validation"]
    assert on_disk["status"] == "invalid" and on_disk["checked_at"] is not None


def test_no_capture_files_is_invalid_with_no_captures_warning(tmp_path):
    d = write_session(tmp_path, {"total_events": 10, "dropped": 0, "drop_pct": 0.0})
    (d / "capture-000.scap.gz").unlink()
    m = validate_session(d, load_config(), "/p/.venv/", read=fake_read([]))
    v = m["validation"]
    assert v["status"] == "invalid" and v["excluded_events_found"] == 0
    assert "no_captures" in v["warnings"]


def test_clean_capture_valid_with_high_drops_warning(tmp_path):
    d = write_session(tmp_path, {"total_events": 2000, "dropped": 30, "drop_pct": 1.5})
    m = validate_session(d, load_config(), "/p/.venv/",
                         read=fake_read([line("bash", "f" * 12, "/usr/bin/bash")]))
    v = m["validation"]
    assert v["status"] == "valid" and v["excluded_events_found"] == 0
    assert "high_drops" in v["warnings"]


def test_unknown_drops_warns(tmp_path):
    d = write_session(tmp_path, {"total_events": None, "dropped": None, "drop_pct": None})
    m = validate_session(d, load_config(), "/p/.venv/", read=fake_read([]))
    v = m["validation"]
    assert v["status"] == "valid" and "drops_unknown" in v["warnings"]


def test_cli_collect_validate_exit_codes(tmp_path, monkeypatch, capsys):
    local = tmp_path / "data" / "raw" / "local"
    write_session(local, {"total_events": 10, "dropped": 0, "drop_pct": 0.0})
    monkeypatch.setattr("hids.collect.validate.sysdig_text",
                        fake_read([line("bash", "f" * 12, "/usr/bin/bash")]))
    assert main(["--root", str(tmp_path), "collect", "validate", "session_001"]) == 0
    assert "valid" in capsys.readouterr().out

    monkeypatch.setattr("hids.collect.validate.sysdig_text",
                        fake_read([line("podman", "f" * 12, "/usr/bin/podman")]))
    assert main(["--root", str(tmp_path), "collect", "validate", "session_001"]) == 1
    out = capsys.readouterr().out
    assert "invalid" in out and "excluded=1" in out
