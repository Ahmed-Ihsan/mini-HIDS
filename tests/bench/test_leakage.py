import polars as pl

from hids.bench.leakage import l2_table
from hids.bench.provenance import RunSpec
from hids.bench.runner import (RESULT_KEYS, RESULT_SCHEMA, atomic_write_parquet,
                               compact_results, run_batch)
from hids.config import load_config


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
