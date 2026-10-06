"""Planted-leak self-tests (SPEC section 12.8): a host marker that perfectly marks
attacks must be caught by L2; without it the control run stays at chance."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from hids.bench.leakage import l2_table
from hids.bench.provenance import RunSpec
from hids.bench.runner import (RESULT_SCHEMA, RunContext, atomic_write_parquet,
                               compact_results, execute_run)
from hids.config import load_config
from hids.features.store import Seq, SequenceStore
from hids.features.windows import make_windows, relabel_control
from hids.models.registry import REGISTRY
from hids.paths import Paths

_LEN = 600
_TS0 = 1_700_000_000_000_000_000
_MARKER_AT = 15  # codebook slot of the planted host marker, absent from all normals


def _seq(codes: np.ndarray, label: int, ts0: int) -> Seq:
    return Seq(event_idx=np.arange(len(codes), dtype=np.int64),
               codes=np.asarray(codes, dtype=np.int32),
               labels=np.full(len(codes), label, dtype=np.int8),
               ts=ts0 + np.arange(len(codes), dtype=np.int64) * 1_000_000)


def _plain(base: int) -> np.ndarray:
    # uniform code counts regardless of base, so unmarked windows are indistinguishable
    return (np.arange(_LEN) + base) % 10


def _attack_codes(base: int, marker: bool) -> np.ndarray:
    codes = 10 + (np.arange(_LEN) + base) % 5
    if marker:
        codes[np.arange(_LEN) % 10 == 5] = _MARKER_AT
    return codes


def _control_codes(base: int, marker: bool) -> np.ndarray:
    codes = _plain(base)
    if marker:
        codes[np.arange(_LEN) % 10 == 5] = _MARKER_AT
    return codes


def _leak_ctx(tmp_path, experiment: str, marker: bool):
    """E3- or E3C-shaped in-memory context: local sessions + LID-DS normal pool, plus
    attack traces (E3) or control-pool traces as attacks (E3C)."""
    cfg = load_config()
    store = SequenceStore(codebook=[f"sc_{i}" for i in range(16)])
    rows, trows = [], []
    layout = ([("local", f"s{i}", sp, "normal", _plain(3 * i + 1), 0)
               for i, sp in enumerate(("train", "val", "test"))]
              + [("lidds", f"n{i}", sp, "normal", _plain(2 + 3 * i), 0)
                 for i, sp in enumerate(("train", "val", "test"))]
              + ([("lidds", f"a{i}", sp, "attack", _attack_codes(4 + 5 * i, marker), 1)
                  for i, sp in enumerate(("train", "val", "test"))]
                 if experiment == "E3" else
                 [("lidds", f"c{i}", sp, "attack", _control_codes(6 + 7 * i, marker), 0)
                  for i, sp in enumerate(("train", "val", "test"))]))
    for i, (source, name, split, role, codes, label) in enumerate(layout):
        tid = f"{source}:{name}"
        ts0 = _TS0 + i * 600_000_000_000
        store.seqs[(tid, 1)] = _seq(codes, label, ts0)
        store.trace_meta[tid] = dict(
            source=source, scenario="local" if source == "local" else "S",
            session_id=name,
            attack_type="adduser" if role == "attack" and experiment == "E3" else None,
            label_source=("assumed_normal_local" if source == "local"
                          else "trace" if experiment == "E3" else "dataset_recording"))
        rows.append((tid, split, role))
        trows.append({"trace_id": tid, "source": source, "session_id": name,
                      "start_ts": ts0, "duration_s": 1800.0,
                      "exploit_start_ts": 1000 if experiment == "E3" and source == "lidds"
                      and role == "attack" else None,
                      "exploit_start_idx": 0 if experiment == "E3" and source == "lidds"
                      and role == "attack" else None})
    splits = pl.DataFrame(rows, schema={"trace_id": pl.String, "split": pl.String,
                                        "role": pl.String}, orient="row"
                          ).with_columns(dataset=pl.lit("e3")).sort("trace_id")
    windows = make_windows(store, splits, 100, cfg)
    if experiment == "E3C":  # mirrors _cmd_window: relabel before capping
        windows = relabel_control(windows)
    traces = pl.DataFrame(
        trows, schema={"trace_id": pl.String, "source": pl.String, "session_id": pl.String,
                       "start_ts": pl.Int64, "duration_s": pl.Float64,
                       "exploit_start_ts": pl.Int64, "exploit_start_idx": pl.Int64})
    return _ctx(tmp_path, cfg, store, splits, windows, traces)


def _ctx(tmp_path, cfg, store, splits, windows, traces):
    return RunContext(paths=Paths(tmp_path), cfg=cfg, stores={"e3": store},
                      windows={100: windows}, traces=traces, registry=REGISTRY,
                      code_version="test", is_dirty=False, fingerprint={100: "fp"},
                      splits=splits, cache=None, file_hashes={"splits": "s", "w100": "w"})


_E3 = RunSpec("E3", "e3", "sk_logreg_l2", "F1", 100, 42, "supervised", "tabular")
_E3C = RunSpec("E3C", "e3", "sk_logreg_l2", "F1", 100, 42, "supervised", "tabular")


def _l2(tmp_path: Path_like, marker: bool) -> pl.DataFrame:
    """Run E3 and E3C, persist their rows, compact, and return the L2 table."""
    ctx3 = _leak_ctx(tmp_path, "E3", marker)
    ctx3c = _leak_ctx(tmp_path, "E3C", marker)
    row3, _ = execute_run(_E3, ctx3)
    row3c, _ = execute_run(_E3C, ctx3c)
    assert row3["status"] == "ok" and row3c["status"] == "ok"
    res = ctx3.paths.results
    for row in (row3, row3c):
        atomic_write_parquet(pl.DataFrame([row], schema=RESULT_SCHEMA),
                             res / "runs" / f"{row['run_id']}.parquet")
    return row3c, l2_table(compact_results(ctx3.paths), ctx3.cfg)


def test_planted_host_marker_is_flagged(tmp_path):
    row3c, table = _l2(tmp_path / "marked", True)
    assert row3c["roc_auc"] >= 0.9
    assert table.height == 1 and table["leak_flag"].to_list() == [True]
    assert table["host_leak_score"].to_list() == [row3c["roc_auc"]]
    _, table = _l2(tmp_path / "clean", False)
    assert table.height == 1 and table["leak_flag"].to_list() == [False]


def test_shuffled_labels_give_chance_pr_auc(big_ctx):
    """Shuffled labels destroy any real score-label correspondence: both a supervised
    and an unsupervised model must land within 0.1 of the test prevalence (SPEC 12.8)."""
    ctx = big_ctx
    rng = np.random.default_rng(7)
    parts = []
    for sp in ("train", "val", "test"):
        part = ctx.windows[100].filter(pl.col("split") == sp)
        labels = part["label"].to_numpy().copy()
        rng.shuffle(labels)
        parts.append(part.with_columns(pl.Series("label", labels, dtype=pl.Int8)))
    ctx.windows[100] = pl.concat(parts)
    test_rows = ctx.windows[100].filter(pl.col("split") == "test")
    prevalence = test_rows["label"].mean()
    assert test_rows.height >= 200 and prevalence > 0.3  # stable-estimate sizing
    for spec in (RunSpec("E2", "adfa", "sk_logreg_l2", "F1", 100, 42,
                         "supervised", "tabular"),
                 RunSpec("E2", "adfa", "pyod_iforest", "F1", 100, 42,
                         "unsupervised", "tabular")):
        row, _ = execute_run(spec, ctx)
        assert row["status"] == "ok", row["error"]
        assert abs(row["pr_auc"] - prevalence) <= 0.1
