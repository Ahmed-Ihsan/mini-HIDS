import polars as pl

from hids.bench.runner import RESULT_SCHEMA
from hids.report.leaderboard import write_leaderboards


def _row(status="ok", pr_auc=None, dataset="adfa", experiment="E2", model="m"):
    r = dict.fromkeys(RESULT_SCHEMA)
    r.update(experiment=experiment, dataset=dataset, modality="tabular", window_size=100,
             feature_set="F1", status=status, pr_auc=pr_auc, model=model)
    return r


def _runs(rows):
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


def test_leaderboard_files_sorted_and_ok_only(tmp_path):
    runs = _runs([_row(pr_auc=0.5), _row(pr_auc=0.9), _row(pr_auc=None),
                  _row(status="failed")])
    files = write_leaderboards(runs, tmp_path)
    lb = pl.read_csv(tmp_path / "E2__adfa__tabular__w100__F1.csv")
    assert lb["pr_auc"].to_list()[:2] == [0.9, 0.5] and lb.height == 3
    assert lb["pr_auc"].to_list()[2] is None
    assert (tmp_path / "status_summary.csv").exists()
    assert set(pl.read_csv(tmp_path / "status_summary.csv").columns) == {
        "experiment", "status", "count"}
    assert tmp_path / "E2__adfa__tabular__w100__F1.csv" in files


def test_dataset_slash_in_filename(tmp_path):
    runs = _runs([_row(pr_auc=0.5, dataset="lidds/S1", experiment="E1")])
    write_leaderboards(runs, tmp_path / "out")
    assert (tmp_path / "out" / "E1__lidds_S1__tabular__w100__F1.csv").exists()


def test_tied_with_best(tmp_path):
    rows = []
    for model, pr, lo, hi in (("top", 0.9, 0.85, 0.95), ("mid", 0.86, 0.80, 0.86),
                              ("low", 0.7, 0.60, 0.80)):
        r = _row(pr_auc=pr, model=model)
        r["pr_auc_ci_low"], r["pr_auc_ci_high"] = lo, hi
        rows.append(r)
    write_leaderboards(_runs(rows), tmp_path)
    lb = pl.read_csv(tmp_path / "E2__adfa__tabular__w100__F1.csv")
    assert lb["tied_with_best"].to_list() == [True, True, False]
    assert lb["pr_auc_ci_low"].to_list() == [0.85, 0.80, 0.60]


def test_tied_with_best_null_cis(tmp_path):
    rows = [_row(pr_auc=0.9, model="top"), _row(pr_auc=0.8, model="other")]
    write_leaderboards(_runs(rows), tmp_path)
    lb = pl.read_csv(tmp_path / "E2__adfa__tabular__w100__F1.csv")
    assert lb["tied_with_best"].to_list() == [True, False]


def test_leaderboard_leak_marker(tmp_path):
    rows = [_row(pr_auc=0.9, model="leaky"), _row(pr_auc=0.5, model="unset"),
            _row(pr_auc=0.3, model="clean")]
    rows[0]["leak_flag"] = True
    write_leaderboards(_runs(rows), tmp_path)
    lb = pl.read_csv(tmp_path / "E2__adfa__tabular__w100__F1.csv")
    assert lb["leak_marker"].to_list() == ["⚠", "", ""]
