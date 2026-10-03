"""Run identity: code version, data fingerprint, run ids, RunSpec and the run plan."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    dataset: str
    model: str
    feature_set: str
    window_size: int
    seed: int
    paradigm: str
    modality: str


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                          text=True).stdout


def _lp(h, data: bytes) -> None:
    h.update(len(data).to_bytes(8, "big"))
    h.update(data)


def code_version(repo: Path) -> tuple[str, bool]:
    """`repo` is the source repo of the hids package (never the data root)."""
    head = _git(repo, "rev-parse", "HEAD").strip()
    diff = subprocess.run(["git", "diff", "HEAD"], cwd=repo, check=True,
                          capture_output=True).stdout
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "-z"],
                               cwd=repo, check=True, capture_output=True).stdout
    paths = sorted(p for p in untracked.split(b"\0") if p)
    if not diff and not paths:
        return head, False
    h = hashlib.sha256()
    _lp(h, diff)
    for p in paths:
        _lp(h, p)
        _lp(h, (Path(repo) / os.fsdecode(p)).read_bytes())
    return f"{head}+{h.hexdigest()[:12]}", True


def data_fingerprint(files: Sequence[Path]) -> str:
    files = [Path(p) for p in files]
    if not files:
        return hashlib.sha256().hexdigest()
    base = Path(os.path.commonpath(files)) if len(files) > 1 else files[0].parent
    if len(files) > 1 and base in files:
        base = base.parent
    h = hashlib.sha256()
    for rel, f in sorted((f.relative_to(base).as_posix(), f) for f in files):
        _lp(h, rel.encode())
        _lp(h, f.read_bytes())
    return h.hexdigest()


def run_id(spec: RunSpec, code_version: str, fingerprint: str) -> str:
    payload = json.dumps({"spec": asdict(spec), "code_version": code_version,
                          "data_fingerprint": fingerprint}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def lib_versions() -> dict[str, str]:
    out = {}
    for name in ("polars", "numpy", "scikit-learn", "pyod", "scipy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def plan_runs(experiment: str, datasets: list[str], registry: dict, feature_sets: list[str],
              window_sizes: list[int], seed: int) -> list[RunSpec]:
    return [RunSpec(experiment, ds, m.name, fs, w, seed, m.paradigm, m.modality)
            for ds in datasets for m in registry.values() for fs in feature_sets
            if fs in m.inputs for w in window_sizes]
