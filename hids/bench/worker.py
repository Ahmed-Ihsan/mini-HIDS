"""Worker-process side of a run: seeding, context loading, execution, persistence.

The scheduler spawns one fresh process per run; this module holds that process's
entry point, so each run is isolated and its output goes to a per-run log file.
"""
from __future__ import annotations

import importlib
import os
import random
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from hids.bench.provenance import RunSpec, run_id
from hids.bench.runner import RESULT_SCHEMA, RunContext, atomic_write_parquet
from hids.bench.splits import load_splits
from hids.config import load_config
from hids.features.cache import FeatureCache
from hids.features.store import load_store
from hids.features.windows import load_windows
from hids.lineage import caps_file, sha256_file, splits_file, store_dir, windows_file
from hids.models.registry import REGISTRY
from hids.paths import Paths


@dataclass(frozen=True)
class JobContext:
    """Batch identity the parent process passes to every worker (picklable)."""

    root: str
    experiment: str
    code_version: str
    is_dirty: bool
    fingerprint: dict[int, str]


def seed_everything(seed: int) -> None:
    """Seed python/numpy/torch RNGs; pin torch to deterministic, single-threaded."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def load_worker_context(job: JobContext, dataset: str, window_size: int) -> RunContext:
    """A RunContext holding only this dataset's store and this window size's file."""
    paths = Paths(Path(job.root))
    splits = load_splits(paths, job.experiment)
    caps_p = caps_file(paths, job.experiment, window_size)
    return RunContext(
        paths=paths, cfg=load_config(),
        stores={dataset: load_store(store_dir(paths, job.experiment, dataset))},
        windows={window_size: load_windows(paths, job.experiment, window_size, dataset)},
        traces=pl.read_parquet(paths.traces_file),
        registry=REGISTRY, code_version=job.code_version, is_dirty=job.is_dirty,
        fingerprint=dict(job.fingerprint), splits=splits,
        caps=pl.read_parquet(caps_p) if caps_p.exists() else None,
        cache=FeatureCache(paths.cache / "features"),
        file_hashes={"splits": sha256_file(splits_file(paths, job.experiment)),
                     f"w{window_size}": sha256_file(
                         windows_file(paths, job.experiment, window_size))})


def worker_main(spec: RunSpec, job: JobContext, execute: str, attempt: int) -> None:
    """Run one spec to completion: fds 1/2 -> results/logs/<run_id>.log, seed, execute,
    then write the scores and run row atomically (run_batch's write order)."""
    paths = Paths(Path(job.root))
    rid = run_id(spec, job.code_version, job.fingerprint[spec.window_size])
    log = paths.results / "logs" / f"{rid}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    seed_everything(spec.seed)
    module, name = execute.split(":", 1)
    fn = getattr(importlib.import_module(module), name)
    if getattr(fn, "needs_context", True):
        ctx = load_worker_context(job, spec.dataset, spec.window_size)
    else:  # fake executors only need identity, registry and paths
        ctx = SimpleNamespace(registry=REGISTRY, code_version=job.code_version,
                              is_dirty=job.is_dirty, fingerprint=dict(job.fingerprint),
                              cfg=load_config(), paths=paths)
    row, scores = fn(spec, ctx)
    row["attempt"] = attempt
    if row["status"] == "ok" and scores is not None:
        atomic_write_parquet(scores, paths.results / "scores" / f"{rid}.parquet")
    atomic_write_parquet(pl.DataFrame([row], schema=RESULT_SCHEMA),
                         paths.results / "runs" / f"{rid}.parquet")
