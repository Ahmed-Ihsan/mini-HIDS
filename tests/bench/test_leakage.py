import numpy as np
import polars as pl
import pytest

import hids.bench.leakage as leakage
from hids.bench.leakage import l1_fold_scores, l2_table, l3_runs, l3_table, l4_table
from hids.bench.provenance import RunSpec
from hids.bench.runner import (RESULT_KEYS, RESULT_SCHEMA, atomic_write_parquet,
                               compact_results, run_batch)
from hids.config import load_config
from hids.features.store import Seq, SequenceStore
from hids.features.windows import make_windows
from hids.models.registry import REGISTRY
from hids.paths import Paths

_LEN = 200          # events per trace -> two full windows at w=100
_MARKER = 12        # local-only code planted into local normal traces
_HELD_OUT = 14      # code written only into the mutated trace's own codes


def _row(rid, experiment, model, status="ok", roc_auc=None):
    r = dict.fromkeys(RESULT_SCHEMA)
    r.update(run_id=rid, experiment=experiment, dataset="e3", model=model,
             feature_set="F1", window_size=100, seed=42, status=status, roc_auc=roc_auc)
    return r


def _runs(rows):
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


def test_l2_flag_rule():
    rows = [_row("e3a", "E3", "m1", roc_auc=0.95), _row("c1", "E3C", "m1", roc_auc=0.90),
            _row("e3b", "E3", "m2", roc_auc=0.95), _row("c2", "E3C", "m2", roc_auc=0.50),
            _row("e3c", "E3", "m3", roc_auc=0.70), _row("c3", "E3C", "m3", roc_auc=0.65),
            _row("e3d", "E3", "m4", roc_auc=0.55), _row("c4", "E3C", "m4", roc_auc=0.61),
            _row("e3e", "E3", "m5", roc_auc=0.90), _row("c5", "E3C", "m5", status="failed"),
            _row("e3f", "E3", "m6", roc_auc=0.90),
            _row("e3g", "E3", "m7", status="failed", roc_auc=0.99)]
    table = l2_table(_runs(rows), load_config())
    assert table.columns == ["run_id", "model", "feature_set", "window_size", "roc_auc",
                             "host_leak_score", "leak_flag"]
    assert table["leak_flag"].dtype == pl.Boolean
    assert table["host_leak_score"].dtype == pl.Float64
    got = {r["model"]: (r["run_id"], r["host_leak_score"], r["leak_flag"])
           for r in table.iter_rows(named=True)}
    assert set(got) == {"m1", "m2", "m3", "m4", "m5", "m6"}  # non-ok E3 runs have no row
    assert got["m1"] == ("e3a", 0.90, True)    # margin: 0.90 >= 0.95 - 0.1
    assert got["m2"] == ("e3b", 0.50, False)
    assert got["m3"] == ("e3c", 0.65, True)    # margin: 0.65 >= 0.70 - 0.1
    assert got["m4"] == ("e3d", 0.61, True)    # abs: 0.61 > 0.6
    assert got["m5"] == ("e3e", None, True)    # failed control: unverified counts as flagged
    assert got["m6"] == ("e3f", None, True)    # missing control: unverified counts as flagged


def test_compact_fills_leak_columns(tiny_ctx):
    runs = [RunSpec("E3", "adfa", "sk_logreg_l2", "F1", 100, 42, "supervised", "tabular"),
            RunSpec("E3", "adfa", "seq_stide", "F4", 100, 42, "unsupervised", "sequence")]
    run_batch(runs, tiny_ctx)
    res = tiny_ctx.paths.results
    written = pl.read_parquet(next((res / "runs").glob("*.parquet")))
    assert "host_leak_score" in written.columns and "leak_flag" in written.columns
    assert written["host_leak_score"][0] is None and written["leak_flag"][0] is None
    ids = compact_results(tiny_ctx.paths)["run_id"].to_list()
    atomic_write_parquet(pl.DataFrame(
        {"run_id": ids[:1], "host_leak_score": [0.7], "leak_flag": [True]}),
        res / "leakage" / "l2.parquet")
    df = compact_results(tiny_ctx.paths)
    assert df.columns == list(RESULT_KEYS)
    got = dict(zip(df["run_id"], zip(df["host_leak_score"], df["leak_flag"])))
    assert got[ids[0]] == (0.7, True)
    assert got[ids[1]] == (None, None)  # not in l2.parquet: stays null


def _seq(codes: np.ndarray) -> Seq:
    return Seq(event_idx=np.arange(len(codes), dtype=np.int64),
               codes=codes.astype(np.int32), labels=np.zeros(len(codes), np.int8),
               ts=None)


def _l1_windows(tmp_path, marked=False, attack=False, control=False, mutated=None):
    """Normal local + LID-DS traces (uniform code counts) plus optional attack/control
    stand-ins; `marked` plants _MARKER into every local trace, `mutated` rewrites one
    trace's codes to carry _HELD_OUT (a code no other trace ever has)."""
    cfg = load_config()
    store = SequenceStore(codebook=[f"sc_{i}" for i in range(15)])
    rows = []

    def add(tid, source, split, role, codes):
        store.seqs[(tid, 1)] = _seq(codes)
        store.trace_meta[tid] = dict(source=source, scenario="S", session_id=tid,
                                     attack_type="adduser" if role == "attack" else None,
                                     label_source="trace")
        rows.append((tid, split, role))

    def codes_of(base, marked_):
        c = (np.arange(_LEN) + base) % 10
        if marked_:
            c[np.arange(_LEN) % 10 == 5] = _MARKER
        return c

    for i in range(20):
        add(f"local:s{i:02d}", "local", ("train", "val", "test")[i % 3], "normal",
            codes_of(3 * i + 1, marked))
    for i in range(20):
        add(f"lidds:n{i:02d}", "lidds", ("train", "val", "test")[i % 3], "normal",
            codes_of(2 + 3 * i, False))
    if attack:
        add("lidds:a00", "lidds", "train", "attack", codes_of(5, marked))
    if control:
        add("lidds:c00", "lidds", "train", "control", codes_of(7, marked))
    if mutated is not None:
        codes = store.seqs[(mutated, 1)].codes.copy()
        codes[np.arange(_LEN) % 25 == 0] = _HELD_OUT
        store.seqs[(mutated, 1)] = _seq(codes)
    splits = pl.DataFrame(rows, schema={"trace_id": pl.String, "split": pl.String,
                                        "role": pl.String}, orient="row"
                          ).with_columns(dataset=pl.lit("e3")).sort("trace_id")
    return store, make_windows(store, splits, 100, cfg)


def test_l1_detects_planted_host_feature(tmp_path):
    store, windows = _l1_windows(tmp_path, marked=True)
    scores = l1_fold_scores(windows, store, "F1", 100, load_config())
    assert scores.columns == ["feature_set", "window_size", "fold", "balanced_accuracy",
                              "roc_auc"]
    assert scores.height == 5 and scores["fold"].to_list() == [0, 1, 2, 3, 4]
    assert scores["roc_auc"].mean() >= 0.99


def test_l1_chance_without_marker(tmp_path):
    store, windows = _l1_windows(tmp_path)
    scores = l1_fold_scores(windows, store, "F1", 100, load_config())
    assert 0.35 <= scores["roc_auc"].mean() <= 0.65


def test_l1_fits_on_training_fold_only(tmp_path, monkeypatch):
    real = leakage.build_features
    seen = []  # (codes present in the fold's raw training windows, fitted vocabulary)

    def spy(fs, w, Xtr, Xva, Xte, top_k=2000):
        codes = set().union(*(set(np.unique(x).tolist()) for x in Xtr))
        out = real(fs, w, Xtr, Xva, Xte, top_k=top_k)
        seen.append((codes, np.asarray(out[3].vocab_)))
        return out

    monkeypatch.setattr(leakage, "build_features", spy)
    cfg = load_config()
    store, windows = _l1_windows(tmp_path)
    l1_fold_scores(windows, store, "F1", 100, cfg)
    clean = list(seen)
    seen.clear()
    store, windows = _l1_windows(tmp_path, mutated="lidds:n00")
    l1_fold_scores(windows, store, "F1", 100, cfg)
    assert any(_HELD_OUT in codes for codes, _ in seen)  # mutation reached some trains
    held = [i for i, (codes, _) in enumerate(seen) if _HELD_OUT not in codes]
    assert len(held) == 1  # exactly the fold that holds the mutated trace out
    f = held[0]
    assert _HELD_OUT not in seen[f][1] and np.array_equal(seen[f][1], clean[f][1])


def test_l1_excludes_attack_and_control_windows(tmp_path):
    store, windows = _l1_windows(tmp_path, marked=True, attack=True, control=True)
    scores = l1_fold_scores(windows, store, "F1", 100, load_config())
    # the attack/control traces carry the local marker: including them would break
    # the local-vs-lidds separation completely
    assert scores["roc_auc"].mean() >= 0.99


def _e3_row(rid, model, modality, fs, w, pr_auc, status="ok"):
    r = dict.fromkeys(RESULT_SCHEMA)
    r.update(run_id=rid, experiment="E3", dataset="e3", model=model, modality=modality,
             feature_set=fs, window_size=w, seed=42, status=status, pr_auc=pr_auc)
    return r


def test_l3_runs_use_best_config():
    e3 = _runs([
        _e3_row("a", "sk_logreg_l2", "tabular", "F1", 100, 0.8),
        _e3_row("b", "sk_logreg_l2", "tabular", "F2", 250, 0.9),
        _e3_row("c", "pyod_iforest", "tabular", "F1", 100, 0.7),
        _e3_row("d", "seq_hmm", "sequence", "F4", 500, 0.85),
        _e3_row("e", "seq_stide", "sequence", "F4", 500, 0.6),
        _e3_row("f", "seq_stide", "sequence", "F1", 100, None, status="failed"),
    ])
    got = l3_runs(e3, ["l3_l0", "l3_l1"], 1, 42, REGISTRY)
    # fast models come first (cost order); each at its best E3 configuration
    assert [(r.model, r.dataset, r.feature_set, r.window_size) for r in got] == [
        ("sk_logreg_l2", "l3_l0", "F2", 250), ("sk_logreg_l2", "l3_l1", "F2", 250),
        ("seq_hmm", "l3_l0", "F4", 500), ("seq_hmm", "l3_l1", "F4", 500)]
    assert all(r.experiment == "L3" and r.seed == 42 for r in got)
    assert {r.paradigm for r in got} == {"supervised", "unsupervised"}
    assert {r.modality for r in got} == {"tabular", "sequence"}


def _l3_run_row(rid, ds, thr=0.5):
    r = dict.fromkeys(RESULT_SCHEMA)
    r.update(run_id=rid, experiment="L3", dataset=ds, model="seq_stide",
             modality="sequence", feature_set="F4", window_size=100, seed=42,
             status="ok", thr_fpr=thr)
    return r


def _l3_window(wid, ds, split, source):
    return {"window_id": wid, "split": split, "role": "normal", "dataset": ds,
            "source": source, "session_id": ds.removeprefix("l3_"), "window_size": 100}


def test_l3_table_fpr(tmp_path):
    p = Paths(tmp_path)
    for rid, ds in (("r1", "l3_s1"), ("r2", "l3_s2")):
        atomic_write_parquet(pl.DataFrame([_l3_run_row(rid, ds)], schema=RESULT_SCHEMA),
                             p.results / "runs" / f"{rid}.parquet")
    atomic_write_parquet(pl.DataFrame(
        [_e3_row("x", "sk_logreg_l2", "tabular", "F1", 100, 0.9)], schema=RESULT_SCHEMA),
        p.results / "runs" / "x.parquet")
    compact_results(p)
    windows = ([_l3_window(f"a{i}", "l3_s1", "test", "local") for i in range(4)]
               + [_l3_window("at", "l3_s1", "train", "local")]
               + [_l3_window("av", "l3_s1", "val", "lidds")]
               + [_l3_window(f"b{i}", "l3_s2", "test", "local") for i in range(4)]
               + [_l3_window("bv", "l3_s2", "val", "local")])
    atomic_write_parquet(pl.DataFrame(windows), p.windows / "L3" / "w=100.parquet")
    scores = {"r1": (["a0", "a1", "a2", "a3", "av"], [0.1, 0.3, 0.5, 0.9, 0.2]),
              "r2": (["b0", "b1", "b2", "b3", "bv"], [0.1, 0.2, 0.3, 0.6, 0.7])}
    for rid, (wids, sc) in scores.items():
        atomic_write_parquet(pl.DataFrame({"window_id": wids, "score": sc}),
                             p.results / "scores" / f"{rid}.parquet")
    per_run, summary = l3_table(p)
    assert per_run.columns == ["model", "modality", "feature_set", "window_size",
                               "held_out_session", "n_windows", "fpr"]
    got = {r["held_out_session"]: r for r in per_run.iter_rows(named=True)}
    assert set(got) == {"s1", "s2"}  # the E3 row is ignored
    assert got["s1"]["n_windows"] == 4 and got["s1"]["fpr"] == 0.5
    assert got["s2"]["fpr"] == 0.25
    assert summary.columns == ["model", "modality", "fpr_max", "fpr_median"]
    assert summary["model"].to_list() == ["seq_stide"]
    assert summary["fpr_max"][0] == 0.5 and summary["fpr_median"][0] == 0.375


def test_l4_delta_and_l1_join():
    runs = _runs([
        _e3_row("t1", "m1", "tabular", "F5", 250, 0.95),
        _e3_row("t2", "m1", "tabular", "F5", 100, 0.90),
        _e3_row("t3", "m1", "tabular", "F5", 100, 0.99, status="failed"),
        _e3_row("t4", "m1", "tabular", "F1", 100, 0.80),
        _e3_row("t5", "m1", "tabular", "F2", 100, 0.85),
        _e3_row("s1", "m2", "sequence", "F5", 100, 0.70),
        _e3_row("s2", "m2", "sequence", "F5", 250, 0.70),
        _e3_row("s3", "m2", "sequence", "F4", 100, 0.70),
        _e3_row("s4", "m2", "sequence", "F3", 100, 0.70),
    ])
    l1 = pl.DataFrame(
        {"feature_set": ["F5", "F5", "F5", "F5", "F1"],
         "window_size": [100, 100, 100, 250, 250],
         "fold": [0, 1, None, None, None],
         "balanced_accuracy": [0.60, 0.80, 0.70, 0.90, 0.55],
         "roc_auc": [0.60, 0.80, 0.70, 0.90, 0.55]},
        schema={"feature_set": pl.String, "window_size": pl.Int64, "fold": pl.Int64,
                "balanced_accuracy": pl.Float64, "roc_auc": pl.Float64})
    table = l4_table(runs, l1)
    assert table.columns == ["model", "modality", "best_f5_pr_auc", "best_f5_window",
                             "best_other_pr_auc", "best_other_feature_set", "delta",
                             "f5_l1_roc_auc"]
    assert table["model"].to_list() == ["m1", "m2"]  # sorted by model
    got = {r["model"]: r for r in table.iter_rows(named=True)}
    assert got["m1"]["modality"] == "tabular"
    assert got["m1"]["best_f5_pr_auc"] == 0.95   # the failed F5 run is ignored
    assert got["m1"]["best_f5_window"] == 250
    assert got["m1"]["best_other_feature_set"] == "F2"
    assert got["m1"]["best_other_pr_auc"] == 0.85
    assert got["m1"]["delta"] == pytest.approx(0.10)
    assert got["m1"]["f5_l1_roc_auc"] == 0.90    # mean row (fold null) at w=250
    assert got["m2"]["modality"] == "sequence"
    assert got["m2"]["best_f5_window"] == 100    # pr_auc tie: smaller window wins
    assert got["m2"]["best_other_feature_set"] == "F3"  # tie: smaller name wins
    assert got["m2"]["delta"] == 0.0
    assert got["m2"]["f5_l1_roc_auc"] == 0.70    # fold rows are not read


def test_l4_without_l1():
    runs = _runs([_e3_row("t1", "m1", "tabular", "F5", 100, 0.9)])
    table = l4_table(runs, None)
    assert table.height == 1
    assert table["f5_l1_roc_auc"].dtype == pl.Float64
    assert table["f5_l1_roc_auc"].to_list() == [None]


def test_l4_skips_models_without_f5():
    runs = _runs([
        _e3_row("a", "no_f5", "tabular", "F1", 100, 0.9),
        _e3_row("b", "failed_f5", "tabular", "F5", 100, 0.9, status="failed"),
        _e3_row("c", "null_pr_f5", "tabular", "F5", 100, None),
        _e3_row("d", "has_f5", "tabular", "F5", 100, 0.7),
    ])
    table = l4_table(runs, None)
    assert table["model"].to_list() == ["has_f5"]
