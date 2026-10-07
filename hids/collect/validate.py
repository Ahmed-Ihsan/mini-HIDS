"""Post-capture validation: excluded-event counting and manifest update (SPEC §4.3)."""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from hids.collect.manifest import MANIFEST_NAME, write_manifest
from hids.config import Config, load_config
from hids.datasets.local import sysdig_text

# "*": count every event, even those lacking a field (see SYSDIG_FORMAT)
VALIDATE_FORMAT = "*%proc.name\t%container.id\t%proc.exepath"
EXCLUDED_PROCS = frozenset({"sysdig", "conmon", "podman", "crun"})


def count_excluded(lines: Iterable[str], recorder_cid: str, venv_prefix: str) -> int:
    n = 0
    for line in lines:
        if not line.strip():
            continue
        name, cid, exe = (line.rstrip("\r\n").split("\t") + ["", ""])[:3]
        if (name in EXCLUDED_PROCS
                or (recorder_cid and cid == recorder_cid[:12])
                or (venv_prefix and exe.startswith(venv_prefix))):
            n += 1
    return n


def validate_session(session_dir: Path, cfg: Config, venv_prefix: str,
                     read=sysdig_text) -> dict:
    session_dir = Path(session_dir)
    manifest = json.loads((session_dir / MANIFEST_NAME).read_text())
    caps = sorted(session_dir.glob("capture-*.scap*"))
    excluded = 0
    for cap in caps:
        lines = read(cap, cfg.sysdig_image, VALIDATE_FORMAT)
        excluded += count_excluded(lines, manifest.get("recorder_container_id") or "",
                                   venv_prefix)
    drop_pct = (manifest.get("drops") or {}).get("drop_pct")
    warnings = []
    if not caps:
        # A session without capture files has nothing to validate (e.g. sysdig
        # never wrote a capture) and must not pass as valid with 0 excluded.
        warnings.append("no_captures")
    if drop_pct is None:
        warnings.append("drops_unknown")
    elif drop_pct > cfg.drop_warn_pct:
        warnings.append("high_drops")
    manifest["validation"] = {
        "status": "invalid" if (excluded or not caps) else "valid",
        "excluded_events_found": excluded,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "warnings": warnings,
    }
    write_manifest(session_dir, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="hids.collect.validate",
        description="Validate a recorded session directory (SPEC §4.3).")
    p.add_argument("session_dir", type=Path)
    a = p.parse_args(argv)
    cfg = load_config()
    repo = Path(__file__).resolve().parents[2]
    manifest = validate_session(a.session_dir, cfg, str(repo / ".venv") + "/",
                                read=sysdig_text)
    v = manifest["validation"]
    msg = (f"{manifest['session_id']}: {v['status']} "
           f"excluded={v['excluded_events_found']}")
    if v["warnings"]:
        msg += f" warnings={','.join(v['warnings'])}"
    print(msg)
    return 0 if v["status"] == "valid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
