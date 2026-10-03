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
