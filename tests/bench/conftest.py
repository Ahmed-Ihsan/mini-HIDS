"""In-memory benchmark fixtures: no raw files, no processed data."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from hids.bench.runner import RunContext
from hids.config import load_config
from hids.features.cache import FeatureCache
from hids.features.store import Seq, SequenceStore
from hids.features.windows import make_windows
from hids.models.registry import REGISTRY
from hids.paths import Paths

_NORMAL_CODES = 10   # normals use codes 0..9, attacks use 10..14
_LEN = 120


def _seq(codes: np.ndarray, label: int) -> Seq:
    return Seq(event_idx=np.arange(len(codes), dtype=np.int64), codes=codes.astype(np.int32),
               labels=np.full(len(codes), label, dtype=np.int8), ts=None)


def _build(tmp_path, n_normal, n_attack, split_of):
    cfg = load_config()
    rng = np.random.default_rng(0)
    codebook = [f"sc_{i}" for i in range(_NORMAL_CODES + 5)]
    store = SequenceStore(codebook=codebook)
    rows = []
    for kind, n in (("normal", n_normal), ("attack", n_attack)):
        for i in range(n):
            tid_name = f"{kind}_{i:02d}"
            off = int(rng.integers(0, 10))
            base = np.arange(_LEN) + off
            codes = base % 10 if kind == "normal" else 10 + base % 5
            store.seqs[(tid_name, 1)] = _seq(codes, 0 if kind == "normal" else 1)
            store.trace_meta[tid_name] = dict(
                source="adfa", scenario="adfa", session_id=tid_name,
                attack_type="adduser" if kind == "attack" else None, label_source="trace")
            rows.append((tid_name, split_of(kind, i), kind))
    splits = pl.DataFrame(rows, schema={"trace_id": pl.String, "split": pl.String,
                                        "role": pl.String}, orient="row"
                          ).with_columns(dataset=pl.lit("adfa")).sort("trace_id")
    windows = make_windows(store, splits, 100, cfg)
    traces = pl.DataFrame(
        [{"trace_id": f"{kind}_{i:02d}", "source": "adfa",
          "exploit_start_ts": None if kind == "normal" else 1_000,
          "exploit_start_idx": None if kind == "normal" else 0}
         for kind, n in (("normal", n_normal), ("attack", n_attack)) for i in range(n)],
        schema={"trace_id": pl.String, "source": pl.String, "exploit_start_ts": pl.Int64,
                "exploit_start_idx": pl.Int64})
    return RunContext(paths=Paths(tmp_path), cfg=cfg, stores={"adfa": store},
                      windows={100: windows}, traces=traces,
                      registry=REGISTRY, code_version="test", is_dirty=False,
                      fingerprint={100: "fp"}, splits=splits, cache=None,
                      file_hashes={"splits": "s", "w100": "w"})


def _std(kind, i):
    n = 24 if kind == "normal" else 12      # of 40 normal / 20 attack
    v = 8 if kind == "normal" else 4
    return "train" if i < n else ("val" if i < n + v else "test")


@pytest.fixture
def tiny_ctx(tmp_path):
    return _build(tmp_path, 40, 20, _std)


@pytest.fixture
def tiny_ctx_cached(tmp_path):
    ctx = _build(tmp_path, 40, 20, _std)
    ctx.cache = FeatureCache(tmp_path / "cache")
    return ctx


@pytest.fixture
def tiny_ctx_no_attacks(tmp_path):
    return _build(tmp_path, 40, 0, _std)


@pytest.fixture
def big_ctx(tmp_path):
    """tiny_ctx's larger sibling: ~300 test windows for stable statistical self-tests."""
    return _build(tmp_path, 200, 150, _std)


@pytest.fixture
def tiny_ctx_val_attacks_only(tmp_path):
    """Attacks only in val: the test split is single-class (all normal)."""
    return _build(tmp_path, 40, 20,
                  lambda kind, i: "val" if kind == "attack" else _std(kind, i))


def _seq_ts(codes: np.ndarray, label: int, ts0: int) -> Seq:
    return Seq(event_idx=np.arange(len(codes), dtype=np.int64), codes=codes.astype(np.int32),
               labels=np.full(len(codes), label, dtype=np.int8),
               ts=ts0 + np.arange(len(codes), dtype=np.int64) * 1_000_000)


@pytest.fixture
def tiny_ctx_local(tmp_path):
    """E3-shaped: local-sourced traces with timestamps, attacks only in train/val."""
    cfg = load_config()
    store = SequenceStore(codebook=[f"sc_{i}" for i in range(15)])
    rows, trows = [], []
    layout = ([("normal", "train")] * 3 + [("normal", "val")]
              + [("attack", "val")] * 2 + [("normal", "test")] * 2)
    for i, (kind, split) in enumerate(layout):
        tid = f"local:s{i}"
        base = np.arange(_LEN)
        codes = base % 10 if kind == "normal" else 10 + base % 5
        ts0 = 1_700_000_000_000_000_000 + i * 600_000_000_000
        store.seqs[(tid, 1)] = _seq_ts(codes, 0 if kind == "normal" else 1, ts0)
        store.trace_meta[tid] = dict(
            source="local", scenario="local", session_id=f"s{i}",
            attack_type="adduser" if kind == "attack" else None, label_source="trace")
        rows.append((tid, split, kind))
        trows.append({"trace_id": tid, "source": "local", "session_id": f"s{i}",
                      "start_ts": ts0, "duration_s": 1800.0, "exploit_start_ts": None,
                      "exploit_start_idx": None})
    splits = pl.DataFrame(rows, schema={"trace_id": pl.String, "split": pl.String,
                                        "role": pl.String}, orient="row"
                          ).with_columns(dataset=pl.lit("e3")).sort("trace_id")
    windows = make_windows(store, splits, 100, cfg)
    traces = pl.DataFrame(
        trows, schema={"trace_id": pl.String, "source": pl.String, "session_id": pl.String,
                       "start_ts": pl.Int64, "duration_s": pl.Float64,
                       "exploit_start_ts": pl.Int64, "exploit_start_idx": pl.Int64})
    return RunContext(paths=Paths(tmp_path), cfg=cfg, stores={"e3": store},
                      windows={100: windows}, traces=traces,
                      registry=REGISTRY, code_version="test", is_dirty=False,
                      fingerprint={100: "fp"}, splits=splits, cache=None,
                      file_hashes={"splits": "s", "w100": "w"})
