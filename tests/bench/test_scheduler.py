"""Process-per-run scheduler tests: slots, timeouts, watchdog, crashes, resume
(SPEC 12.2, 12.4, 12.5, 12.7)."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import polars as pl
import psutil
from polars.testing import assert_frame_equal

import hids
from hids.bench.provenance import RunSpec, code_version, data_fingerprint
from hids.bench.scheduler import run_parallel
from hids.bench.worker import JobContext, load_worker_context
from hids.cli import main
from hids.config import load_config
from hids.lineage import (splits_file, splits_lineage_file, windows_file,
                          windows_lineage_file)
from hids.models.registry import REGISTRY
from hids.paths import Paths
from tests.fixtures.synthetic import make_synthetic_raw

FAKE = "tests.bench.fake_exec"
SIZES = (100, 250, 500, 1000)
DRIVER = """
import sys
from dataclasses import replace

from hids.bench.provenance import RunSpec
from hids.bench.scheduler import run_parallel
from hids.bench.worker import JobContext
from hids.config import load_config

runs = [RunSpec("E2", "adfa", m, "F1", 100, 42, "unsupervised", "sequence")
        for m in ("seq_stide", "seq_tstide")]
job = JobContext(root=sys.argv[1], experiment="E2", code_version="test", is_dirty=False,
                 fingerprint={100: "fp"})
cfg = replace(load_config(), watchdog_interval_s=0.05, mem_floor_gb=0)
run_parallel(runs, job, cfg, workers=2, slow_workers=1,
             execute="tests.bench.fake_exec:sleep_forever")
"""


def _spec(model: str, w: int = 100, fs: str = "F1") -> RunSpec:
    m = REGISTRY[model]
    return RunSpec("E2", "adfa", model, fs, w, load_config().seed, m.paradigm, m.modality)


def _job(root: Path) -> JobContext:
    return JobContext(root=str(root), experiment="E2", code_version="test", is_dirty=False,
                      fingerprint={w: "fp" for w in SIZES})


def _cfg(**over):
    base = dict(watchdog_interval_s=0.05, mem_floor_gb=0,
                timeouts_s={"fast": 30, "medium": 30, "slow": 30})
    base.update(over)
    return replace(load_config(), **base)


def _rows(root: Path) -> pl.DataFrame:
    files = sorted((Path(root) / "results" / "runs").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files])


def _intervals(root: Path) -> list[list[str]]:
    return [ln.split() for ln in (root / "intervals.txt").read_text().splitlines()]


def _max_overlap(ivs: list[list[float]]) -> int:
    return max(sum(1 for b in ivs if b[0] < a[1] and a[0] < b[1]) for a in ivs)


def test_watchdog_interval_default():
    assert load_config().watchdog_interval_s == 2


def test_worker_context_loads_dataset_filtered_windows(tmp_path):
    make_synthetic_raw(tmp_path / "data" / "raw")
    argv = ["--root", str(tmp_path)]
    assert main(argv + ["ingest", "adfa"]) == 0
    assert main(argv + ["split", "--experiment", "E2"]) == 0
    assert main(argv + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    ctx = load_worker_context(_job(tmp_path), "adfa", 100)
    assert set(ctx.windows[100]["dataset"].unique()) == {"adfa"}
    assert set(ctx.stores) == {"adfa"} and ctx.stores["adfa"].codebook


def test_exception_failed_batch_continues(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_RAISE_MODEL", "sk_logreg_l2")
    runs = [_spec("seq_stide"), _spec("sk_logreg_l2"), _spec("pyod_ecod")]
    s = run_parallel(runs, _job(tmp_path), _cfg(), workers=2, slow_workers=1,
                     execute=f"{FAKE}:raise_error")
    assert (s.executed, s.skipped_existing, s.failed) == (3, 0, 1)
    rows = _rows(tmp_path).sort("model")
    assert rows["status"].to_list() == ["ok", "ok", "failed"]
    assert rows["attempt"].to_list() == [1, 1, 1]


def test_timeout(tmp_path):
    cfg = _cfg(timeouts_s={"fast": 1, "medium": 30, "slow": 30})
    s = run_parallel([_spec("seq_stide")], _job(tmp_path), cfg, workers=1, slow_workers=1,
                     execute=f"{FAKE}:sleep_forever")
    assert (s.executed, s.skipped_existing, s.failed) == (1, 0, 1)
    row = _rows(tmp_path).row(0, named=True)
    assert row["status"] == "timeout" and row["attempt"] == 1


def test_worker_crash_becomes_failed(tmp_path):
    s = run_parallel([_spec("seq_stide")], _job(tmp_path), _cfg(), workers=1, slow_workers=1,
                     execute=f"{FAKE}:segfault")
    assert (s.executed, s.failed) == (1, 1)
    row = _rows(tmp_path).row(0, named=True)
    assert row["status"] == "failed" and row["error"] == "worker exited with code -11"

def test_external_sigkill_becomes_oom(tmp_path):
    s = run_parallel([_spec("seq_stide")], _job(tmp_path), _cfg(), workers=1, slow_workers=1,
                     execute=f"{FAKE}:self_sigkill")
    assert (s.executed, s.failed) == (1, 1)
    row = _rows(tmp_path).row(0, named=True)
    assert row["status"] == "oom" and row["attempt"] == 2


def test_watchdog_oom_then_solo_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_RECORD_FILE", str(tmp_path / "intervals.txt"))
    monkeypatch.setenv("FAKE_HOLD_S", "0.6")
    polls = iter([1, 1])  # below the floor for the first two polls only
    runs = [_spec(m) for m in ("seq_stide", "seq_tstide", "seq_markov", "pyod_ecod")]
    s = run_parallel(runs, _job(tmp_path), _cfg(mem_floor_gb=1), workers=2, slow_workers=2,
                     execute=f"{FAKE}:record_interval",
                     available_bytes=lambda: next(polls, 10**12))
    assert (s.executed, s.skipped_existing, s.failed) == (4, 0, 0)
    rows = _rows(tmp_path)
    retried = set(rows.filter(pl.col("attempt") == 2)["model"].to_list())
    assert len(retried) == 2
    assert set(rows.filter(pl.col("attempt") == 2)["status"]) == {"ok"}
    assert set(rows.filter(pl.col("attempt") == 1)["model"]) == set(rows["model"]) - retried
    iv = _intervals(tmp_path)
    for m in retried:  # the solo reruns overlap nothing else
        mine = [x for x in iv if x[0] == m]
        others = [x for x in iv if x[0] != m]
        assert len(mine) == 1
        assert not any(float(o[1]) < float(mine[0][2]) and float(mine[0][1]) < float(o[2])
                       for o in others)


def test_slow_and_gpu_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_RECORD_FILE", str(tmp_path / "intervals.txt"))
    monkeypatch.setenv("FAKE_HOLD_S", "0.5")
    runs = ([_spec("sk_svc_rbf", w) for w in SIZES] + [_spec("sk_knn5", w) for w in (100, 250)]
            + [_spec("dl_lstm", w) for w in (100, 250, 500)])
    s = run_parallel(runs, _job(tmp_path), _cfg(), workers=4, slow_workers=2,
                     execute=f"{FAKE}:record_interval")
    assert (s.executed, s.skipped_existing, s.failed) == (9, 0, 0)
    assert set(_rows(tmp_path)["status"]) == {"ok"}
    iv = _intervals(tmp_path)
    slow = [[float(x[1]), float(x[2])] for x in iv if x[0].startswith("sk_")]
    gpu = [[float(x[1]), float(x[2])] for x in iv if x[0].startswith("dl_")]
    assert len(slow) == 6 and len(gpu) == 3
    assert _max_overlap(slow) <= 2  # slow_workers=2
    assert _max_overlap(gpu) <= 1   # one GPU run at a time


def test_sigint_writes_nothing_and_kills_workers(tmp_path):
    repo = Path(hids.__file__).resolve().parents[1]
    err = tmp_path / "driver.err"

    def workers_of(pid: int) -> list[psutil.Process]:
        out = []
        for c in psutil.Process(pid).children():
            try:
                cmd = " ".join(c.cmdline())
            except psutil.Error:
                continue
            if "resource_tracker" not in cmd:  # multiprocessing helper, not a worker
                out.append(c)
        return out

    with open(err, "wb") as err_f:
        proc = subprocess.Popen([sys.executable, "-c", DRIVER, str(tmp_path)], cwd=repo,
                                env={**os.environ, "PYTHONPATH": str(repo)},
                                stdout=subprocess.DEVNULL, stderr=err_f)
        children: list[psutil.Process] = []
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and len(children) < 2:
                children = workers_of(proc.pid)
                time.sleep(0.05)
            assert len(children) == 2, err.read_text()
            proc.send_signal(signal.SIGINT)
            rc = proc.wait(timeout=30)
            assert rc != 0, err.read_text()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
    _, alive = psutil.wait_procs(children, timeout=15)
    assert not alive, [p.pid for p in alive]
    assert not list((tmp_path / "results" / "runs").glob("*.parquet"))


def test_resume_and_retry_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_RAISE_MODEL", "sk_logreg_l2")
    runs = [_spec("seq_stide"), _spec("sk_logreg_l2"), _spec("pyod_ecod")]
    job, cfg, ex = _job(tmp_path), _cfg(), f"{FAKE}:raise_error"
    first = run_parallel(runs, job, cfg, workers=2, slow_workers=1, execute=ex)
    assert (first.executed, first.skipped_existing, first.failed) == (3, 0, 1)
    second = run_parallel(runs, job, cfg, workers=2, slow_workers=1, execute=ex)
    assert (second.executed, second.skipped_existing, second.failed) == (0, 3, 0)
    third = run_parallel(runs, job, cfg, workers=2, slow_workers=1, execute=ex,
                         retry_failed=True)
    assert (third.executed, third.skipped_existing, third.failed) == (1, 2, 1)
    rows = _rows(tmp_path)
    lr = rows.filter(pl.col("model") == "sk_logreg_l2")
    assert lr["status"][0] == "failed" and lr["attempt"][0] == 2


VOLATILE = ("train_time_s", "infer_time_per_window_ms", "peak_ram_mb", "peak_gpu_ram_mb",
            "started_at", "finished_at")


def test_cpu_rerun_reproduces_metrics(tmp_path):
    make_synthetic_raw(tmp_path / "data" / "raw")
    argv = ["--root", str(tmp_path)]
    assert main(argv + ["ingest", "adfa"]) == 0
    assert main(argv + ["split", "--experiment", "E2"]) == 0
    assert main(argv + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    paths = Paths(tmp_path)
    version, dirty = code_version(Path(hids.__file__).resolve().parents[1])
    job = JobContext(root=str(tmp_path), experiment="E2", code_version=version,
                     is_dirty=dirty,
                     fingerprint={100: data_fingerprint([
                         splits_file(paths, "E2"), splits_lineage_file(paths, "E2"),
                         windows_file(paths, "E2", 100),
                         windows_lineage_file(paths, "E2", 100)])})
    seed = load_config().seed
    runs = [RunSpec("E2", "adfa", "sk_logreg_l2", "F1", 100, seed, "supervised", "tabular"),
            RunSpec("E2", "adfa", "seq_stide", "F4", 100, seed, "unsupervised", "sequence")]
    cfg = _cfg(timeouts_s={"fast": 60, "medium": 120, "slow": 120})
    first = run_parallel(runs, job, cfg, workers=2, slow_workers=1)
    assert (first.executed, first.failed) == (2, 0)
    rows_a = _rows(tmp_path)
    assert set(rows_a["status"]) == {"ok"} and rows_a.height == 2
    shutil.rmtree(paths.results)
    second = run_parallel(runs, job, cfg, workers=2, slow_workers=1)
    assert (second.executed, second.failed) == (2, 0)
    rows_b = _rows(tmp_path)
    cols = [c for c in rows_a.columns if c not in VOLATILE]
    assert_frame_equal(rows_a.sort("model").select(cols), rows_b.sort("model").select(cols))
