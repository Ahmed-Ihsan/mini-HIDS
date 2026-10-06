import polars as pl

from hids.bench.runner import RESULT_SCHEMA
from hids.report.ranks import best_config, group_ranks, rank_matrix, top_k_models


def _row(status="ok", pr_auc=None, experiment="E2", dataset="adfa", modality="tabular",
         model="m", window_size=100, feature_set="F1"):
    r = dict.fromkeys(RESULT_SCHEMA)
    r.update(experiment=experiment, dataset=dataset, modality=modality, model=model,
             window_size=window_size, feature_set=feature_set, status=status, pr_auc=pr_auc)
    return r


def _runs(rows):
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


def test_group_ranks_min_method():
    runs = _runs([_row(model="a", pr_auc=0.9), _row(model="b", pr_auc=0.9),
                  _row(model="c", pr_auc=0.5), _row(model="d", pr_auc=None),
                  _row(model="e", pr_auc=0.7, status="failed")])
    ranked = group_ranks(runs)
    assert ranked["rank"].dtype == pl.Int64
    assert dict(zip(ranked["model"], ranked["rank"])) == {"a": 1, "b": 1, "c": 3}


def test_rank_matrix_median_over_sizes_and_sets():
    runs = _runs([
        _row(experiment="E2", model="m", window_size=100, feature_set="F1", pr_auc=0.9),
        _row(experiment="E2", model="r", window_size=100, feature_set="F1", pr_auc=0.5),
        _row(experiment="E2", model="m", window_size=100, feature_set="F2", pr_auc=0.7),
        _row(experiment="E2", model="r", window_size=100, feature_set="F2", pr_auc=0.3),
        _row(experiment="E2", model="s", window_size=100, feature_set="F2", pr_auc=0.9),
        _row(experiment="E2", model="m", window_size=250, feature_set="F1", pr_auc=0.4),
        _row(experiment="E2", model="r", window_size=250, feature_set="F1", pr_auc=0.8),
        _row(experiment="E2", model="m", window_size=250, feature_set="F2", pr_auc=0.6),
        _row(experiment="E2", model="m", window_size=250, feature_set="F2", pr_auc=None),
        _row(experiment="E2", model="m", window_size=250, feature_set="F2", status="failed",
             pr_auc=0.99),
        _row(experiment="E1", dataset="lidds/S1", model="m", pr_auc=0.9),
    ])
    rm = rank_matrix(runs)
    assert rm.columns == ["model", "modality", "experiment", "dataset", "median_rank"]
    assert rm["median_rank"].dtype == pl.Float64
    got = {(row["model"], row["experiment"], row["dataset"]): row["median_rank"]
           for row in rm.iter_rows(named=True)}
    assert got == {("m", "E2", "adfa"): 1.5, ("r", "E2", "adfa"): 2.0,
                   ("s", "E2", "adfa"): 1.0, ("m", "E1", "lidds/S1"): 1.0}


def test_top_k_per_modality():
    runs = _runs([
        _row(experiment="E1", dataset="lidds/S1", model="m_c", pr_auc=0.95),
        _row(experiment="E1", dataset="lidds/S1", model="m_b", pr_auc=0.85),
        _row(experiment="E1", dataset="lidds/S1", model="m_a", pr_auc=0.75),
        _row(experiment="E1", dataset="lidds/S1", model="m_a", window_size=250, pr_auc=0.95),
        _row(experiment="E1", dataset="lidds/S1", model="m_b", window_size=250, pr_auc=0.85),
        _row(experiment="E1", dataset="lidds/S1", model="m_c", window_size=250, pr_auc=0.75),
        _row(experiment="E2", model="m_c", pr_auc=0.9),
        _row(experiment="E2", model="m_b", pr_auc=0.5),
        _row(experiment="E3", dataset="local", model="m_d", pr_auc=0.9),
        _row(experiment="E3", dataset="local", model="m_a", pr_auc=0.5),
        _row(experiment="E2", model="m_e", status="failed", pr_auc=0.99),
        _row(experiment="E1", dataset="lidds/S1", modality="sequence", model="s_a", pr_auc=0.9),
        _row(experiment="E1", dataset="lidds/S1", modality="sequence", model="s_b", pr_auc=0.8),
    ])
    assert top_k_models(runs, ["E1", "E2"], k=2) == {
        "tabular": ["m_c", "m_a"], "sequence": ["s_a", "s_b"]}


def test_best_config_tiebreak():
    runs = _runs([
        _row(model="m", window_size=250, feature_set="F1", pr_auc=0.9),
        _row(model="m", window_size=100, feature_set="F2", pr_auc=0.9),
        _row(model="m", window_size=100, feature_set="F3", pr_auc=0.9),
        _row(model="m", window_size=100, feature_set="F1", pr_auc=0.5),
        _row(model="m", window_size=100, feature_set="F4", pr_auc=0.99,
             experiment="E1", dataset="lidds/S1"),
        _row(model="m", window_size=500, feature_set="F1", status="failed", pr_auc=0.99),
        _row(model="none_ok", status="failed", pr_auc=0.9),
    ])
    assert best_config(runs, "E2", "m") == ("F2", 100)
    assert best_config(runs, "E2", "none_ok") is None
    assert best_config(runs, "E9", "m") is None
