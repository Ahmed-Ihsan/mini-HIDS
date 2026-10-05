"""Process-per-run scheduler: slot limits, per-run timeouts, a memory watchdog,
one solo oom retry, and clean shutdown on SIGINT/SIGTERM (SPEC 12.2, 12.4, 12.5)."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import psutil

from hids.bench.provenance import RunSpec, run_id
from hids.bench.runner import RESULT_SCHEMA, BatchSummary, atomic_write_parquet
from hids.bench.runner import _row as make_row
from hids.bench.worker import JobContext, worker_main
from hids.config import Config
from hids.features.cache import FeatureCache
from hids.models.registry import REGISTRY
from hids.paths import Paths

_FAILED = {"timeout", "oom", "failed"}
_POLL_S = 0.2  # reap/launch cadence; the memory watchdog runs every cfg.watchdog_interval_s


@dataclass
class _Active:
    spec: RunSpec
    attempt: int
    proc: mp.Process
    cost: str
    device: str
    started_at: str
    started_mono: float
    killed: str | None = None  # "timeout" | "oom" once we killed this worker


@dataclass
class _ParentCtx:
    """Just what runner._row reads when the parent writes the row itself."""

    registry: dict
    code_version: str
    is_dirty: bool
    fingerprint: dict[int, str]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _result_path(res: Path, spec: RunSpec, job: JobContext) -> Path:
    rid = run_id(spec, job.code_version, job.fingerprint[spec.window_size])
    return res / "runs" / f"{rid}.parquet"


def _existing_status_attempt(f: Path) -> tuple[str, int]:
    row = pl.read_parquet(f).row(0, named=True)
    return row["status"], int(row["attempt"] or 1)


def _log_event(res: Path, rid: str, model: str, event: str, status: str) -> None:
    d = res / "logs"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "bench.jsonl").open("a") as f:
        f.write(json.dumps({"ts": _now(), "run_id": rid, "model": model, "event": event,
                            "status": status}) + "\n")


def _rss(pid: int) -> int:
    try:
        return psutil.Process(pid).memory_info().rss
    except psutil.Error:
        return 0


def _kill(pid: int, proc: mp.Process) -> None:
    try:
        psutil.Process(pid).kill()
    except psutil.Error:
        pass
    proc.join(timeout=10)


def _shutdown(active: list[_Active]) -> None:
    """Interrupt path: terminate, give workers ~5 s, then SIGKILL the rest."""
    for a in active:
        if a.proc.exitcode is None:
            a.proc.terminate()
    deadline = time.monotonic() + 5
    for a in active:
        a.proc.join(timeout=max(0.0, deadline - time.monotonic()))
    for a in active:
        if a.proc.exitcode is None:
            a.proc.kill()
        a.proc.join(timeout=10)


def run_parallel(runs: list[RunSpec], job: JobContext, cfg: Config, *, workers: int,
                 slow_workers: int, execute: str = "hids.bench.runner:execute_run",
                 retry_failed: bool = False,
                 available_bytes: Callable[[], int] | None = None) -> BatchSummary:
    if available_bytes is None:
        def available_bytes() -> int:
            return psutil.virtual_memory().available
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    paths = Paths(Path(job.root))
    res = paths.results
    res.mkdir(parents=True, exist_ok=True)
    for p in res.rglob("*.tmp"):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
    cache = FeatureCache(paths.cache / "features")
    cache.root.mkdir(parents=True, exist_ok=True)
    cache.clean_tmp()
    cache.prune(job.code_version)

    pending: list[tuple[RunSpec, int]] = []
    skipped = 0
    for spec in runs:
        f = _result_path(res, spec, job)
        if f.exists():
            status, attempt = _existing_status_attempt(f)
            if retry_failed and status in _FAILED:
                pending.append((spec, attempt + 1))
            else:
                skipped += 1
        else:
            pending.append((spec, 1))

    pctx = _ParentCtx(registry=REGISTRY, code_version=job.code_version,
                      is_dirty=job.is_dirty, fingerprint=dict(job.fingerprint))
    spawn = mp.get_context("spawn")
    active: list[_Active] = []
    oom_queue: list[tuple[RunSpec, int]] = []
    oom_retried: set[str] = set()
    executed = failed = 0

    def rid_of(spec: RunSpec) -> str:
        return run_id(spec, job.code_version, job.fingerprint[spec.window_size])

    def write_parent_row(a: _Active, status: str, error: str | None = None) -> None:
        row = make_row(a.spec, pctx, status, a.started_at, error=error, attempt=a.attempt)
        atomic_write_parquet(pl.DataFrame([row], schema=RESULT_SCHEMA),
                             res / "runs" / f"{rid_of(a.spec)}.parquet")

    def queue_oom(a: _Active) -> bool:
        rid = rid_of(a.spec)
        if rid in oom_retried:
            return False
        oom_queue.append((a.spec, a.attempt + 1))
        return True

    def launch(spec: RunSpec, attempt: int) -> None:
        model = REGISTRY[spec.model]
        proc = spawn.Process(target=worker_main, args=(spec, job, execute, attempt),
                             daemon=True)
        proc.start()
        active.append(_Active(spec=spec, attempt=attempt, proc=proc, cost=model.cost,
                              device=model.device, started_at=_now(),
                              started_mono=time.monotonic()))
        _log_event(res, rid_of(spec), spec.model, "start", "running")

    def reap() -> None:
        nonlocal executed, failed
        for a in [x for x in active if x.proc.exitcode is not None]:
            active.remove(a)
            rid = rid_of(a.spec)
            f = res / "runs" / f"{rid}.parquet"
            queued = False
            if a.killed is not None:                  # killed by us: timeout or watchdog
                status = a.killed
                write_parent_row(a, status)
                if status == "oom":
                    queued = queue_oom(a)
            elif a.proc.exitcode == 0 and f.exists():  # the worker wrote its own row
                status = _existing_status_attempt(f)[0]
            elif a.proc.exitcode == -signal.SIGKILL:  # killed from outside: oom killer
                status = "oom"
                write_parent_row(a, status)
                queued = queue_oom(a)
            else:
                status = "failed"
                write_parent_row(a, status,
                                 error=f"worker exited with code {a.proc.exitcode}")
            if not queued:
                executed += 1
                failed += status in _FAILED
            _log_event(res, rid, a.spec.model, "end", status)

    def fill() -> None:
        cpu = sum(a.device == "cpu" for a in active)
        slow = sum(a.device == "cpu" and a.cost == "slow" for a in active)
        gpu = sum(a.device == "gpu" for a in active)
        i = 0
        while i < len(pending):
            spec, attempt = pending[i]
            model = REGISTRY[spec.model]
            if model.device == "gpu":
                if gpu:
                    i += 1
                    continue
                gpu += 1
            elif cpu >= workers or (model.cost == "slow" and slow >= slow_workers):
                i += 1
                continue
            else:
                cpu += 1
                slow += model.cost == "slow"
            pending.pop(i)
            launch(spec, attempt)
        if not pending and not active and oom_queue:  # solo oom rerun, nothing else active
            spec, attempt = oom_queue.pop(0)
            oom_retried.add(rid_of(spec))
            launch(spec, attempt)

    last_watch = 0.0

    def enforce() -> None:
        nonlocal last_watch
        now = time.monotonic()
        for a in active:
            if a.proc.exitcode is None and now - a.started_mono > cfg.timeouts_s[a.cost]:
                a.killed = "timeout"
                _kill(a.proc.pid, a.proc)
        if now - last_watch < cfg.watchdog_interval_s:
            return
        last_watch = now
        if active and available_bytes() < cfg.mem_floor_gb * 2**30:
            running = [a for a in active if a.proc.exitcode is None and a.killed is None]
            if running:
                victim = max(running, key=lambda a: _rss(a.proc.pid))
                victim.killed = "oom"
                _kill(victim.proc.pid, victim.proc)

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    stop = False

    def on_signal(signum, frame) -> None:
        nonlocal stop
        stop = True

    try:
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        while (pending or oom_queue or active) and not stop:
            reap()
            fill()
            enforce()
            if not stop:
                time.sleep(min(_POLL_S, cfg.watchdog_interval_s))
        if stop:
            _shutdown(active)
            raise KeyboardInterrupt
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    return BatchSummary(executed, skipped, failed)
