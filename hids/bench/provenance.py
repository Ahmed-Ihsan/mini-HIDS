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

import polars as pl

from hids.paths import Paths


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


_COST_ORDER = {"fast": 0, "medium": 1, "slow": 2}


def order_by_cost(runs: list[RunSpec], registry: dict) -> list[RunSpec]:
    """Runs in cost order (fast < medium < slow), then experiment, then window size,
    stable otherwise."""
    return sorted(runs, key=lambda r: (_COST_ORDER[registry[r.model].cost],
                                       r.experiment, r.window_size))


def plan_runs(experiment: str, datasets: list[str], registry: dict, feature_sets: list[str],
              window_sizes: list[int], seed: int, *, timestamps_ok: bool = True) -> list[RunSpec]:
    """F5 is planned only when every source has usable timestamps; runs come in cost
    order (see order_by_cost)."""
    runs = [RunSpec(experiment, ds, m.name, fs, w, seed, m.paradigm, m.modality)
            for ds in datasets for m in registry.values() for fs in feature_sets
            if fs in m.inputs and (timestamps_ok or fs != "F5") for w in window_sizes]
    return order_by_cost(runs, registry)


def save_plan(paths: Paths, experiment: str, runs: list[RunSpec], registry: dict,
              code_version: str, fingerprint: dict[int, str]) -> Path:
    rows = [{"run_id": run_id(r, code_version, fingerprint[r.window_size]), **asdict(r),
             "cost": registry[r.model].cost, "device": registry[r.model].device}
            for r in runs]
    out = paths.results / "plan" / f"{experiment}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    pl.DataFrame(rows).write_parquet(tmp)
    os.replace(tmp, out)
    return out
