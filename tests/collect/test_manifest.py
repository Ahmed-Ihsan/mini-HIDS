"""Tests for session manifest build/write and drop-stat parsing (SPEC §3.4)."""
import json
import os
import stat

from hids.collect.manifest import (
    build_manifest,
    hostname_hash,
    parse_drop_stats,
    write_manifest,
)

SPEC_KEYS = {
    "session_id", "start_time", "end_time", "activities", "profile",
    "hostname_hash", "kernel_version", "sysdig_version", "container_image",
    "driver", "snaplen", "exclusion_filter", "recorder_container_id",
    "files", "drops", "validation",
}


def manifest_kwargs(**over):
    kw = dict(
        session_id="session_001",
        start_time="2026-10-04T09:00:00+03:00",
        end_time="2026-10-04T09:30:00+03:00",
        activities=["browsing", "coding"],
        profile="workstation-default",
        hostname="host-1",
        kernel_version="7.2.6-200.fc44.x86_64",
        sysdig_version="0.41.4",
        container_image="docker.io/sysdig/sysdig@sha256:abc",
        driver="modern_bpf",
        snaplen=1,
        exclusion_filter="not proc.name in (sysdig)",
        recorder_container_id="a" * 64,
        files=["capture-000.scap.gz"],
        drops={"total_events": 0, "dropped": 0, "drop_pct": 0.0},
    )
    kw.update(over)
    return kw


def test_build_manifest_has_spec_keys():
    m = build_manifest(**manifest_kwargs())
    assert set(m) == SPEC_KEYS
    assert m["validation"] == {"status": "pending", "excluded_events_found": None,
                               "checked_at": None}
    h = m["hostname_hash"]
    assert h.startswith("sha256:")
    assert "host-1" not in h
    assert hostname_hash("host-1") == h
    assert hostname_hash("host-2") != h


def test_parse_drop_stats():
    assert parse_drop_stats("Driver Events:2000\nDriver Drops:30\n") == {
        "total_events": 2000, "dropped": 30, "drop_pct": 1.5}
    assert parse_drop_stats("") == {"total_events": None, "dropped": None,
                                    "drop_pct": None}
    assert parse_drop_stats("Driver Events:0\nDriver Drops:0") == {
        "total_events": 0, "dropped": 0, "drop_pct": 0.0}
    assert parse_drop_stats("noise before\nsome text Driver Drops:7 more\n"
                            "Driver Events:700\nnoise after") == {
        "total_events": 700, "dropped": 7, "drop_pct": 1.0}


def test_write_manifest_mode_0600(tmp_path):
    m = build_manifest(**manifest_kwargs())
    p = write_manifest(tmp_path, m)
    assert p == tmp_path / "manifest.json"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert json.loads(p.read_text()) == m
