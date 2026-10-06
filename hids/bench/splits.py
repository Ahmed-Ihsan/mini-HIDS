"""Trace-level train/val/test assignment (ADR-0006, SPEC section 6).

Whole traces (or whole ADFA attack runs) are assigned to a split BEFORE
windowing, so overlapping windows can never leak across splits.
"""
from __future__ import annotations

import math
import zlib
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from hids.config import Config
from hids.lineage import (sha256_file, splits_file, splits_lineage_file,
                          write_lineage)
from hids.paths import Paths

_SPLITS = ("train", "val", "test")
_OUT_SCHEMA = {"trace_id": pl.String, "split": pl.String, "role": pl.String}


class InsufficientSessions(ValueError):
    pass


def allocate(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    if n < 3:
        raise ValueError(f"need at least 3 items to fill train/val/test, got {n}")
    train = max(1, round(ratios[0] * n))
    val = max(1, round(ratios[1] * n))
    test = n - train - val
    if test < 1:
        train -= 1
        test = n - train - val
    return train, val, test


def _frame(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    df = pl.DataFrame(rows, schema=_OUT_SCHEMA, orient="row")
    return df.sort("trace_id")


def _spread(keys: list, counts: tuple[int, int, int]) -> dict:
    out = {}
    i = 0
    for name, c in zip(_SPLITS, counts):
        for k in keys[i:i + c]:
            out[k] = name
        i += c
    return out


def split_local(t: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    loc = t.filter(pl.col("source") == "local").sort(["start_ts", "trace_id"])
    n = loc.height
    if n < cfg.min_local_sessions:
        raise InsufficientSessions(
            f"local has {n} sessions, need at least {cfg.min_local_sessions}")
    ids = loc["trace_id"].to_list()
    m = _spread(ids, allocate(n, cfg.local_split))
    return _frame([(i, m[i], "normal") for i in ids])


def _rng(seed: int, *keys: int) -> np.random.Generator:
    """One independent stream per (scenario/family, phase): adding a scenario never
    reshuffles the others (R13)."""
    return np.random.default_rng([seed, *keys])


def _crc(s: str) -> int:
    return zlib.crc32(s.encode())


def split_lidds(t: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    ld = t.filter(pl.col("source") == "lidds").sort("trace_id")
    rows: list[tuple[str, str, str]] = []

    # attacks: per scenario, allocate recordings
    att = ld.filter(pl.col("kind") == "attack")
    for scen in sorted(att["scenario"].unique().to_list()):
        ids = att.filter(pl.col("scenario") == scen)["trace_id"].to_list()
        if len(ids) < 3:
            rows += [(i, "test", "attack") for i in ids]
            continue
        rng = _rng(cfg.seed, _crc(scen), 0)
        perm = [ids[j] for j in rng.permutation(len(ids))]
        m = _spread(perm, allocate(len(ids), cfg.attack_split))
        rows += [(i, m[i], "attack") for i in ids]

    # normals: native split, then per-(scenario, split) normal/control pool
    nat = {"training": "train", "validation": "val", "test": "test"}
    norm = ld.filter(pl.col("kind") == "normal")
    bad = norm.filter(~pl.col("native_split").is_in(list(nat)) | pl.col("native_split").is_null())
    if bad.height:
        raise ValueError(
            f"LID-DS normal traces without a usable native_split: {bad['trace_id'].to_list()[:5]}")
    for scen in sorted(norm["scenario"].unique().to_list()):
        for native in ("training", "validation", "test"):
            ids = norm.filter((pl.col("scenario") == scen)
                              & (pl.col("native_split") == native))["trace_id"].to_list()
            if not ids:
                continue
            rng = _rng(cfg.seed, _crc(scen), 1, _crc(native))
            perm = [ids[j] for j in rng.permutation(len(ids))]
            n_norm = math.floor(len(ids) * (1 - cfg.lidds_control_ratio) + 1e-9)
            rows += [(i, nat[native], "normal") for i in perm[:n_norm]]
            rows += [(i, nat[native], "control") for i in perm[n_norm:]]
    return _frame(rows)


def split_adfa(t: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    ad = t.filter(pl.col("source") == "adfa").sort("trace_id")
    rows: list[tuple[str, str, str]] = []
    norm = ad.filter(pl.col("kind") == "normal")
    bad = norm.filter(~pl.col("native_split").is_in(["training", "validation"])
                      | pl.col("native_split").is_null())
    if bad.height:
        raise ValueError(
            f"ADFA normal traces with unexpected native_split: {bad['trace_id'].to_list()[:5]}")
    rows += [(i, "train", "normal")
             for i in norm.filter(pl.col("native_split") == "training")["trace_id"]]
    vids = norm.filter(pl.col("native_split") == "validation")["trace_id"].to_list()
    perm = [vids[j] for j in _rng(cfg.seed, 2).permutation(len(vids))]
    n_val = int(len(vids) * cfg.adfa_val_test_ratio)
    rows += [(i, "val", "normal") for i in perm[:n_val]]
    rows += [(i, "test", "normal") for i in perm[n_val:]]

    att = ad.filter(pl.col("kind") == "attack")
    for fam in sorted(att["group"].unique().to_list()):
        f = att.filter(pl.col("group") == fam)
        runs = sorted(f["run"].unique().to_list())
        try:
            counts = allocate(len(runs), cfg.attack_split)
        except ValueError as e:
            raise ValueError(f"ADFA attack family {fam!r} has {len(runs)} runs: {e}") from e
        perm = [runs[j] for j in _rng(cfg.seed, _crc(fam), 0).permutation(len(runs))]
        m = _spread(perm, counts)
        for tid, run in zip(f["trace_id"], f["run"]):
            rows.append((tid, m[run], "attack"))
    return _frame(rows)


def assign_splits(traces: pl.DataFrame,
                  experiment: Literal["E1", "E2", "E3", "E3C", "E4", "L3"],
                  cfg: Config) -> pl.DataFrame:
    if experiment == "E1":
        out = split_lidds(traces, cfg).filter(pl.col("role") != "control")
        scen = traces.select("trace_id", dataset="lidds/" + pl.col("scenario"))
        out = out.join(scen, on="trace_id", how="left")
    elif experiment == "E2":
        out = split_adfa(traces, cfg).with_columns(dataset=pl.lit("adfa"))
    elif experiment in ("E3", "E3C"):
        out = pl.concat([split_local(traces, cfg), split_lidds(traces, cfg)]).with_columns(
            dataset=pl.lit("e3"))
        if experiment == "E3C":
            # the control rerun: LID-DS attacks removed, control-pool normals stand in
            # as the attack class (the runner reads roles normal/attack only)
            out = (out.filter(pl.col("role") != "attack")
                   .with_columns(role=pl.when(pl.col("role") == "control")
                                 .then(pl.lit("attack", dtype=pl.String))
                                 .otherwise(pl.col("role"))))
    elif experiment == "E4":
        # cross-dataset: train/val always come from the source dataset, test from the
        # other one; control-pool recordings never take part
        ld = split_lidds(traces, cfg).filter(pl.col("role") != "control")
        ad = split_adfa(traces, cfg)
        out = pl.concat([
            ld.filter(pl.col("split").is_in(["train", "val"])).with_columns(
                dataset=pl.lit("lidds_to_adfa")),
            ad.filter(pl.col("split") == "test").with_columns(
                dataset=pl.lit("lidds_to_adfa")),
            ad.filter(pl.col("split").is_in(["train", "val"])).with_columns(
                dataset=pl.lit("adfa_to_lidds")),
            ld.filter(pl.col("split") == "test").with_columns(
                dataset=pl.lit("adfa_to_lidds")),
        ])
    elif experiment == "L3":
        # leave-one-session-out: one dataset per local session, which stands alone as
        # the test split while every other session and the LID-DS train/val rows are
        # shared by all datasets (ADR-0011)
        loc = traces.filter(pl.col("source") == "local").sort(["start_ts", "trace_id"])
        n = loc.height
        if n < 3:
            raise InsufficientSessions(
                f"local has {n} sessions; L3 needs at least 3 so that holding one out "
                f"leaves 1 train and 1 val session")
        tids = loc["trace_id"].to_list()
        sids = loc["session_id"].to_list()
        ld = split_lidds(traces, cfg).filter(
            pl.col("split").is_in(["train", "val"])
            & pl.col("role").is_in(["normal", "attack"]))
        ld_rows = list(ld.iter_rows())
        # remaining sessions go to train/val by the local ratio (renormalised without
        # the test share), at least one each
        share = cfg.local_split[0] / (cfg.local_split[0] + cfg.local_split[1])
        train_n = max(1, min(round(share * (n - 1)), n - 2))
        rows: list[tuple[str, str, str, str]] = []
        for held_tid, sid in zip(tids, sids):
            rest = [i for i in tids if i != held_tid]
            rows += [(i, "train", "normal", f"l3_{sid}") for i in rest[:train_n]]
            rows += [(i, "val", "normal", f"l3_{sid}") for i in rest[train_n:]]
            rows.append((held_tid, "test", "normal", f"l3_{sid}"))
            rows += [(t, s, r, f"l3_{sid}") for t, s, r in ld_rows]
        out = pl.DataFrame(rows, schema={**_OUT_SCHEMA, "dataset": pl.String}, orient="row")
    else:
        raise ValueError(f"unknown experiment {experiment!r}")
    return out.select("trace_id", "split", "role", "dataset").sort("trace_id")


def save_splits(paths: Paths, experiment: str, df: pl.DataFrame) -> Path:
    paths.splits.mkdir(parents=True, exist_ok=True)
    p = splits_file(paths, experiment)
    df.write_parquet(p)
    write_lineage(splits_lineage_file(paths, experiment),
                  {"traces_hash": sha256_file(paths.traces_file)})
    return p


def load_splits(paths: Paths, experiment: str) -> pl.DataFrame:
    return pl.read_parquet(splits_file(paths, experiment))
