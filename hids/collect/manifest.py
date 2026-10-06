"""Session manifest building and sysdig drop-stat parsing (SPEC §3.4)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import tempfile
from pathlib import Path

MANIFEST_NAME = "manifest.json"
DRIVER = "modern_bpf"

_DRIVER_EVENTS_RE = re.compile(r"Driver Events:\s*(\d+)")
_DRIVER_DROPS_RE = re.compile(r"Driver Drops:\s*(\d+)")


def hostname_hash(name: str) -> str:
    return "sha256:" + hashlib.sha256(name.encode()).hexdigest()


def parse_drop_stats(stderr: str) -> dict:
    events = _DRIVER_EVENTS_RE.search(stderr)
    drops = _DRIVER_DROPS_RE.search(stderr)
    total = int(events.group(1)) if events else None
    dropped = int(drops.group(1)) if drops else None
    pct = None
    if total is not None and dropped is not None:
        pct = 100.0 * dropped / total if total else 0.0
    return {"total_events": total, "dropped": dropped, "drop_pct": pct}


def build_manifest(*, session_id, start_time, end_time, activities: list[str],
                   profile, hostname, kernel_version, sysdig_version,
                   container_image, driver, snaplen: int, exclusion_filter,
                   recorder_container_id, files: list[str], drops: dict) -> dict:
    return {
        "session_id": session_id,
        "start_time": start_time,
        "end_time": end_time,
        "activities": list(activities),
        "profile": profile,
        "hostname_hash": hostname_hash(hostname),
        "kernel_version": kernel_version,
        "sysdig_version": sysdig_version,
        "container_image": container_image,
        "driver": driver,
        "snaplen": snaplen,
        "exclusion_filter": exclusion_filter,
        "recorder_container_id": recorder_container_id,
        "files": list(files),
        "drops": dict(drops),
        "validation": {"status": "pending", "excluded_events_found": None,
                       "checked_at": None},
    }


def write_manifest(session_dir: Path, manifest: dict) -> Path:
    session_dir = Path(session_dir)
    fd, tmp = tempfile.mkstemp(dir=session_dir, prefix=".manifest-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump(manifest, f, indent=2)
            f.write("\n")
        os.replace(tmp, session_dir / MANIFEST_NAME)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return session_dir / MANIFEST_NAME


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="hids.collect.manifest",
        description="Write a session manifest from recorder metadata (SPEC §3.4).")
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--session-dir", type=Path, required=True)
    w.add_argument("--start", required=True, help="session start time, ISO 8601")
    w.add_argument("--end", required=True, help="session end time, ISO 8601")
    w.add_argument("--activities", required=True, help="comma-separated activity list")
    w.add_argument("--profile", required=True)
    w.add_argument("--image", required=True, help="sysdig container image")
    w.add_argument("--image-digest", required=True)
    w.add_argument("--kernel", required=True, help="host kernel version")
    w.add_argument("--sysdig-version", required=True)
    w.add_argument("--snaplen", type=int, required=True)
    w.add_argument("--filter", required=True, help="exclusion filter string")
    w.add_argument("--container-id", required=True, help="recorder container id")
    w.add_argument("--stderr-file", type=Path, required=True,
                   help="sysdig stderr file with drop statistics")
    a = p.parse_args(argv)
    stderr = a.stderr_file.read_text() if a.stderr_file.exists() else ""
    ref = a.image.split("@", 1)[0]
    repo, _, tag = ref.rpartition(":")
    image_repo = repo if tag and "/" not in tag else ref
    manifest = build_manifest(
        session_id=a.session_dir.name, start_time=a.start, end_time=a.end,
        activities=[x for x in a.activities.split(",") if x], profile=a.profile,
        hostname=socket.gethostname(), kernel_version=a.kernel,
        sysdig_version=a.sysdig_version,
        container_image=f"{image_repo}@{a.image_digest}", driver=DRIVER,
        snaplen=a.snaplen, exclusion_filter=a.filter,
        recorder_container_id=a.container_id,
        files=sorted(f.name for f in a.session_dir.glob("capture-*.scap.gz")),
        drops=parse_drop_stats(stderr),
    )
    print(write_manifest(a.session_dir, manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
