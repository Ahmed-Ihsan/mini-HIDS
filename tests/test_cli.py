import numpy as np
import polars as pl
import pytest

from hids.cli import main
from hids.config import load_config
from hids.datasets.ingest import ingest_source
from hids.bench.runner import RESULT_SCHEMA, atomic_write_parquet
from hids.features.store import Seq, SequenceStore, load_store, save_store
from hids.lineage import stale_windows, store_dir
from hids.models.registry import REGISTRY
from hids.paths import Paths
from tests.fixtures.adfa import make_adfa

BENCH_MODELS = "sk_logreg_l2,seq_stide,sk_svc_rbf"  # fast, fast, slow — all cpu
E4_PLAN_MODELS = {"sk_logreg_l2", "pyod_iforest", "seq_stide", "seq_tstide"}


def _ranked_runs():
    """Compacted E1/E2 results with known per-modality ranks at one (w, feature set)."""
    tiers = {"tabular": [("sk_logreg_l2", 0.9), ("pyod_iforest", 0.8), ("sk_svc_rbf", 0.7)],
             "sequence": [("seq_stide", 0.9), ("seq_tstide", 0.8), ("seq_hmm", 0.7)]}
    rows = []
    for experiment, dataset in (("E1", "lidds/S1"), ("E2", "adfa")):
        for modality, ranked in tiers.items():
            for model, pr_auc in ranked:
                r = dict.fromkeys(RESULT_SCHEMA)
                r.update(run_id=f"{experiment}-{model}", experiment=experiment,
                         dataset=dataset, model=model, modality=modality,
                         feature_set="F1", window_size=100, seed=42, status="ok",
                         pr_auc=pr_auc)
                rows.append(r)
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


def _e4_root(tmp_path, monkeypatch):
    from tests.fixtures.synthetic import make_synthetic_raw
    monkeypatch.setattr("hids.cli.code_version", lambda repo: ("abc", False))
    make_synthetic_raw(tmp_path / "data/raw")
    r = ["--root", str(tmp_path)]
    assert main(r + ["ingest", "adfa"]) == 0
    assert main(r + ["ingest", "lidds"]) == 0
    assert main(r + ["split", "--experiment", "E4"]) == 0
    return r


def test_e4_plan_uses_top_k(tmp_path, monkeypatch, capsys):
    r = _e4_root(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E4", "--window-sizes", "100"]) == 0
    monkeypatch.setattr("hids.cli.compact_results", lambda paths: _ranked_runs())
    capsys.readouterr()
    code = main(r + ["bench", "plan", "--experiment", "E4", "--top-k", "2",
                     "--window-sizes", "100"])
    out = capsys.readouterr().out
    assert code == 0
    plan = pl.read_parquet(Paths(tmp_path).results / "plan" / "E4.parquet")
    assert set(plan["model"]) == E4_PLAN_MODELS
    assert f"models: {', '.join(sorted(E4_PLAN_MODELS))}" in out.splitlines()


def test_e4_plan_without_results_errors(tmp_path, monkeypatch, capsys):
    r = _e4_root(tmp_path, monkeypatch)
    capsys.readouterr()
    code = main(r + ["bench", "plan", "--experiment", "E4", "--window-sizes", "100"])
    err = capsys.readouterr().err
    assert code == 1
    assert "E1" in err and "E2" in err


def _l3_ranked_runs():
    """Compacted E3 results whose per-modality top-1 models are logreg and hmm."""
    tiers = {"tabular": [("sk_logreg_l2", 0.9), ("pyod_iforest", 0.8)],
             "sequence": [("seq_hmm", 0.85), ("seq_stide", 0.6)]}
    rows = []
    for modality, ranked in tiers.items():
        for model, pr_auc in ranked:
            r = dict.fromkeys(RESULT_SCHEMA)
            r.update(run_id=f"E3-{model}", experiment="E3", dataset="e3", model=model,
                     modality=modality, feature_set="F1", window_size=100, seed=42,
                     status="ok", pr_auc=pr_auc)
            rows.append(r)
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


def _l3_root(tmp_path, monkeypatch):
    from tests.fixtures.synthetic import fake_scap_text, make_synthetic_raw
    monkeypatch.setattr("hids.cli.code_version", lambda repo: ("abc", False))
    monkeypatch.setattr("hids.datasets.ingest.scap_to_text", fake_scap_text)
    make_synthetic_raw(tmp_path / "data/raw")
    r = ["--root", str(tmp_path)]
    assert main(r + ["ingest", "local"]) == 0
    assert main(r + ["ingest", "lidds"]) == 0
    assert main(r + ["split", "--experiment", "L3"]) == 0
    return r


def test_l3_plan_uses_top_k(tmp_path, monkeypatch, capsys):
    r = _l3_root(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "L3", "--window-sizes", "100"]) == 0
    p = Paths(tmp_path)
    stores = sorted((p.processed / "stores" / "L3").iterdir())
    assert len(stores) == 5 and sum(d.is_symlink() for d in stores) == 4
    wins = pl.read_parquet(p.windows / "L3" / "w=100.parquet")
    assert wins.height == wins.unique(subset=["dataset", "window_id"]).height
    for d in wins["dataset"].unique().to_list():
        test = wins.filter((pl.col("dataset") == d) & (pl.col("split") == "test"))
        assert set(test["session_id"].to_list()) == {d.removeprefix("l3_")}
    monkeypatch.setattr("hids.cli.compact_results", lambda paths: _l3_ranked_runs())
    capsys.readouterr()
    assert main(r + ["bench", "plan", "--experiment", "L3", "--top-k", "1"]) == 0
    plan = pl.read_parquet(p.results / "plan" / "L3.parquet")
    assert plan.height == 10  # 5 held-out sessions x (top-1 tabular + top-1 sequence)
    assert set(plan["model"]) == {"sk_logreg_l2", "seq_hmm"}
    assert plan["dataset"].n_unique() == 5


def test_l3_plan_without_results_errors(tmp_path, monkeypatch, capsys):
    r = _l3_root(tmp_path, monkeypatch)
    capsys.readouterr()
    code = main(r + ["bench", "plan", "--experiment", "L3", "--top-k", "1"])
    err = capsys.readouterr().err
    assert code == 1
    assert "E3" in err


def _l4_runs():
    """Compacted E3 results: one stide F5 run beating its own F4 run."""
    rows = []
    for fs, pr in (("F5", 0.9), ("F4", 0.6)):
        r = dict.fromkeys(RESULT_SCHEMA)
        r.update(run_id=f"E3-seq_stide-{fs}", experiment="E3", dataset="e3",
                 model="seq_stide", modality="sequence", feature_set=fs,
                 window_size=100, seed=42, status="ok", pr_auc=pr)
        rows.append(r)
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


def test_leak_l4_writes_table(tmp_path, monkeypatch, capsys):
    p = Paths(tmp_path)
    atomic_write_parquet(pl.DataFrame(
        {"feature_set": ["F5"], "window_size": [100], "fold": [None],
         "balanced_accuracy": [0.8], "roc_auc": [0.86]}),
        p.results / "leakage" / "l1.parquet")
    monkeypatch.setattr("hids.cli.compact_results", lambda paths: _l4_runs())
    capsys.readouterr()
    assert main(["--root", str(tmp_path), "leak", "l4"]) == 0
    assert "seq_stide" in capsys.readouterr().out
    out = pl.read_parquet(p.results / "leakage" / "l4.parquet")
    assert out.columns == ["model", "modality", "best_f5_pr_auc", "best_f5_window",
                           "best_other_pr_auc", "best_other_feature_set", "delta",
                           "f5_l1_roc_auc"]
    row = out.row(0, named=True)
    assert row["best_f5_pr_auc"] == 0.9 and row["best_other_feature_set"] == "F4"
    assert row["delta"] == pytest.approx(0.3) and row["f5_l1_roc_auc"] == 0.86


def test_bench_run_refuses_dirty(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("hids.cli.code_version", lambda repo: ("abc+def", True))
    assert main(["--root", str(tmp_path), "bench", "run", "--experiment", "E2"]) == 2
    assert "--allow-dirty" in capsys.readouterr().err


def test_split_e2_on_ingested_adfa(tmp_path, capsys):
    p = Paths(tmp_path)
    make_adfa(p.raw / "adfa")
    for i in (2, 3):
        f = p.raw / "adfa" / "Attack_Data_Master" / f"Adduser_{i}" / f"UAD-Adduser-{i}-1.txt"
        f.parent.mkdir(parents=True)
        f.write_text("11 213 9999")
    ingest_source("adfa", p, load_config())
    assert main(["--root", str(tmp_path), "split", "--experiment", "E2"]) == 0
    assert (p.splits / "E2.parquet").exists()
    assert pl.read_parquet(p.splits / "E2.parquet").height == 5
    assert "adfa" in capsys.readouterr().out


def _adfa_pipeline(tmp_path, monkeypatch):
    from tests.fixtures.synthetic import make_synthetic_raw
    monkeypatch.setattr("hids.cli.code_version", lambda repo: ("abc", False))
    make_synthetic_raw(tmp_path / "data/raw")
    r = ["--root", str(tmp_path)]
    assert main(r + ["ingest", "adfa"]) == 0
    assert main(r + ["split", "--experiment", "E2"]) == 0
    return r


def _bench(r, sizes, capsys):
    capsys.readouterr()
    code = main(r + ["bench", "run", "--experiment", "E2", "--models", "seq_stide",
                     "--feature-sets", "F4", "--window-sizes", sizes])
    return code, capsys.readouterr()


def test_adding_a_window_size_does_not_rerun_existing_sizes(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    code, out = _bench(r, "100", capsys)
    assert code == 0 and "executed=1 skipped_existing=0" in out.out
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "250"]) == 0
    code, out = _bench(r, "100,250", capsys)
    assert code == 0 and "executed=1 skipped_existing=1" in out.out


def _shrink_and_reingest(tmp_path, r):
    (tmp_path / "data/raw/adfa/Training_Data_Master/UTD-0001.txt").write_text("3 4 5 ")
    assert main(r + ["ingest", "adfa"]) == 0


def test_bench_run_refuses_stale_windows_after_reingest(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    _shrink_and_reingest(tmp_path, r)
    code, out = _bench(r, "100", capsys)
    assert code == 1 and "hids split" in out.err and "hids window" in out.err
    assert not (tmp_path / "results/runs").exists() or not list(
        (tmp_path / "results/runs").glob("*.parquet"))


def test_window_refuses_split_from_old_traces(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    _shrink_and_reingest(tmp_path, r)
    capsys.readouterr()
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 1
    assert "hids split" in capsys.readouterr().err


def test_bench_run_refuses_windows_from_old_split(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    assert main(r + ["split", "--experiment", "E2"]) == 0  # same content, but rewritten ok
    code, _ = _bench(r, "100", capsys)
    assert code == 0  # identical split bytes => lineage still matches


def test_stale_when_store_changes(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    p = Paths(tmp_path)
    assert not stale_windows(p, "E2", 100)
    old = load_store(store_dir(p, "E2", "adfa"))
    seqs = {}
    for k, s in old.seqs.items():
        codes = np.array(s.codes)
        codes[0] = (codes[0] + 1) % len(old.codebook)
        seqs[k] = Seq(np.array(s.event_idx), codes, np.array(s.labels),
                      None if s.ts is None else np.array(s.ts))
    save_store(SequenceStore(old.codebook, seqs, old.trace_meta),
               store_dir(p, "E2", "adfa"))
    assert stale_windows(p, "E2", 100)
    code, out = _bench(r, "100", capsys)
    assert code == 1 and "hids window" in out.err


def test_bench_plan_writes_file_and_counts(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    capsys.readouterr()
    code = main(r + ["bench", "plan", "--experiment", "E2", "--models", BENCH_MODELS,
                     "--window-sizes", "100"])
    out = capsys.readouterr().out
    assert code == 0
    assert (Paths(tmp_path).results / "plan" / "E2.parquet").exists()
    # logreg/svc take F1,F2,F3 of the E2 default sets, stide takes F4: 3 + 1 + 3
    assert out.splitlines() == ["7 runs", "fast cpu: 4", "slow cpu: 3"]


def test_bench_status_remaining(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    assert main(r + ["bench", "plan", "--experiment", "E2", "--models", BENCH_MODELS,
                     "--window-sizes", "100"]) == 0
    capsys.readouterr()
    assert main(r + ["bench", "run", "--experiment", "E2", "--models", BENCH_MODELS,
                     "--window-sizes", "100", "--only-fast", "--workers", "2"]) == 0
    capsys.readouterr()
    assert main(r + ["bench", "status", "--experiment", "E2"]) == 0
    out = capsys.readouterr().out
    assert "ok: 4" in out and "remaining: 3" in out  # planned 7 - 4 fast executed


def test_bench_defaults_to_saved_sizes_ignoring_caps(tmp_path, monkeypatch, capsys):
    """`window` also writes a w=<size>.caps.parquet sidecar; bench must not parse it
    as a window size when no --window-sizes is given."""
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    assert (Paths(tmp_path).windows / "E2" / "w=100.caps.parquet").exists()
    capsys.readouterr()
    code = main(r + ["bench", "plan", "--experiment", "E2", "--models", "seq_stide",
                     "--feature-sets", "F4"])
    out = capsys.readouterr()
    assert code == 0, out.err
    assert out.out.splitlines()[0] == "1 runs"


def test_only_fast(tmp_path, monkeypatch, capsys):
    r = _adfa_pipeline(tmp_path, monkeypatch)
    assert main(r + ["window", "--experiment", "E2", "--window-sizes", "100"]) == 0
    capsys.readouterr()
    code = main(r + ["bench", "run", "--experiment", "E2", "--models", BENCH_MODELS,
                     "--window-sizes", "100", "--only-fast", "--workers", "2"])
    assert code == 0
    runs = pl.read_parquet(Paths(tmp_path).results / "runs.parquet")
    assert runs.height == 4
    assert set(runs["model"]) <= {m for m, s in REGISTRY.items() if s.cost == "fast"}
