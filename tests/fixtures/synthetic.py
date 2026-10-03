"""Tiny deterministic synthetic raw data for all three sources (e2e smoke test)."""
from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from tests.fixtures.lidds import make_recording

N_CALLS = 300
BASE_TS = 1_631_209_047_000_000_000
STEP_NS = 1_000_000
ADFA_CYCLE = [3, 4, 5, 6, 91, 45]
LIDDS_VOCAB = ["read", "write", "open", "close", "mmap", "brk"]
LOCAL_VOCAB = ["read", "write", "openat", "close", "mmap", "brk"]


def _adfa_normal(rng: np.random.Generator) -> str:
    off = int(rng.integers(0, len(ADFA_CYCLE)))
    return " ".join(str(ADFA_CYCLE[(i + off) % len(ADFA_CYCLE)]) for i in range(N_CALLS)) + " "


def _adfa_attack() -> str:
    calls = [(11 if (i // 5) % 2 == 0 else 213) if i % 5 == 4 else ADFA_CYCLE[i % 6]
             for i in range(N_CALLS)]
    return " ".join(map(str, calls)) + " "


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _make_adfa(root: Path, rng: np.random.Generator) -> None:
    for i in range(1, 7):
        _write(root / f"Training_Data_Master/UTD-{i:04d}.txt", _adfa_normal(rng))
        _write(root / f"Validation_Data_Master/UVD-{i:04d}.txt", _adfa_normal(rng))
    for fam in ("Adduser", "Hydra"):
        for run in (1, 2, 3):
            _write(root / f"Attack_Data_Master/{fam}_{run}/UAD-{fam}-{run}-1.txt", _adfa_attack())


def _sc_lines(rng: np.random.Generator, attack: bool) -> list[str]:
    lines = []
    mid = N_CALLS // 2
    for i in range(N_CALLS):
        tid = 1000 + (i % 2)
        if attack and i >= mid:
            name = "execve" if (i - mid) % 2 == 0 else "setuid"
        else:
            name = LIDDS_VOCAB[int(rng.integers(0, len(LIDDS_VOCAB)))]
        ts = BASE_TS + i * STEP_NS
        lines.append(f"{ts} 0 999 syn {tid} {name} > ")
        lines.append(f"{ts + 1000} 0 999 syn {tid} {name} < res=0")
    return lines


def _make_lidds(root: Path, rng: np.random.Generator) -> None:
    scen = root / "SYN-1"
    normal_meta = {"exploit": False}
    layout = [("training", 4, "t"), ("validation", 2, "v"), ("test/normal", 4, "n")]
    for sub, n, tag in layout:
        for i in range(n):
            make_recording(scen / sub, f"{tag}{i + 1:02d}", _sc_lines(rng, False), normal_meta)
    exploit_ts = BASE_TS + (N_CALLS // 2) * STEP_NS
    attack_meta = {"exploit": True, "time": {"exploit": [{"absolute": exploit_ts}]}}
    for i in range(3):
        make_recording(scen / "test/normal_and_attack", f"a{i + 1:02d}",
                       _sc_lines(rng, True), attack_meta)


def _make_local(root: Path) -> None:
    day0 = datetime(2026, 1, 1, 10, 0, 0)
    for i in range(1, 6):
        sess = root / f"session_{i:03d}"
        sess.mkdir(parents=True, exist_ok=True)
        start = day0 + timedelta(days=i - 1)
        manifest = {
            "validation": {"status": "valid"},
            "start_time": start.isoformat(),
            "end_time": (start + timedelta(minutes=30)).isoformat(),
        }
        (sess / "manifest.json").write_text(json.dumps(manifest))
        (sess / "capture-0001.scap").write_bytes(b"")


def make_synthetic_raw(raw_root: Path, seed: int = 0) -> None:
    raw_root = Path(raw_root)
    rng = np.random.default_rng(seed)
    _make_adfa(raw_root / "adfa", rng)
    _make_lidds(raw_root / "lidds", rng)
    _make_local(raw_root / "local")


def fake_scap_text(session: Path, image: str | None = None) -> Iterator[str]:
    """Stand-in for `scap_to_text`: 300 normal sysdig lines (entry+exit) per session."""
    path = Path(session)
    sid = path.parent.name if path.suffix or path.name.startswith("capture") else path.name
    seed = int(sid.rsplit("_", 1)[1])
    rng = np.random.default_rng(seed)
    base = 1_760_000_000_000_000_000 + seed * 86_400 * 1_000_000_000
    for i in range(N_CALLS):
        name = LOCAL_VOCAB[int(rng.integers(0, len(LOCAL_VOCAB)))]
        ts = base + i * STEP_NS
        pre = f"{ts}\t500\t500\t1\tsyn\t/usr/bin/syn\t{name}"
        yield f"{pre}\t>\t"
        yield f"{ts + 1000}\t500\t500\t1\tsyn\t/usr/bin/syn\t{name}\t<\t0"
