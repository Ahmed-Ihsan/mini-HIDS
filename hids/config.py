"""Benchmark configuration loaded from configs/benchmark.yaml."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
_TUPLE_KEYS = ("local_split", "attack_split")


@dataclass(frozen=True)
class Config:
    seed: int
    window_sizes: list[int]
    stride_ratio: float
    partial_min_events: int
    max_windows_per_session: int
    local_split: tuple[float, float, float]
    min_local_sessions: int
    attack_split: tuple[float, float, float]
    lidds_control_ratio: float
    adfa_val_test_ratio: float
    fpr_quantile: float
    max_failed_trace_ratio: float
    ngram_top_k: int
    dense_limit: int
    stide_k: int
    deeplog_top_g: int
    slow_train_cap: int
    gp_train_cap: int
    tstide_rare_freq: float
    hmm_states: int
    deep: dict[str, float]
    cpu_workers: int
    slow_workers: int
    watchdog_interval_s: int
    mem_floor_gb: int
    timeouts_s: dict[str, int]
    bootstrap_resamples: int
    leak_flag_abs: float
    leak_flag_margin: float
    l1_folds: int
    sysdig_snaplen: int
    session_minutes: int
    capture_file_mb: int
    ingest_batch_lines: int
    top_k_models: int
    sysdig_image: str
    drop_warn_pct: float
    profile: str
    non_syscall_events: frozenset[str]


def load_alias_map(path: Path | None = None) -> dict[str, str]:
    """i386/legacy syscall names mapped to x86_64 names; applied only by E4 (ADR-0005)."""
    path = Path(path) if path is not None else CONFIGS_DIR / "syscall_alias_map.yaml"
    return {str(k): str(v) for k, v in yaml.safe_load(path.read_text()).items()}


def load_config(path: Path | None = None, **overrides) -> Config:
    path = Path(path) if path is not None else CONFIGS_DIR / "benchmark.yaml"
    data = yaml.safe_load(path.read_text())
    data["non_syscall_events"] = frozenset(
        yaml.safe_load((CONFIGS_DIR / "non_syscall_events.yaml").read_text())
    )
    names = {f.name for f in dataclasses.fields(Config)}
    unknown = set(overrides) - names
    if unknown:
        raise TypeError(f"unknown config override(s): {sorted(unknown)}")
    data.update(overrides)
    for k in _TUPLE_KEYS:
        data[k] = tuple(data[k])
    return Config(**data)
