import re

import polars as pl

from hids.bench.runner import RESULT_SCHEMA
from hids.paths import Paths
from hids.report.html import render_report, write_rank_matrix, write_report

SECTION_IDS = ["protocol", "datasets", "ingest", "leaderboards", "rank-matrix",
               "leakage", "compute", "deviations"]


def _row(status="ok", pr_auc=None, experiment="E2", dataset="adfa", model="m",
         modality="tabular", window_size=100, feature_set="F1", ci_low=None,
         ci_high=None):
    r = dict.fromkeys(RESULT_SCHEMA)
    r.update(experiment=experiment, dataset=dataset, model=model, modality=modality,
             window_size=window_size, feature_set=feature_set, status=status,
             pr_auc=pr_auc, pr_auc_ci_low=ci_low, pr_auc_ci_high=ci_high)
    return r


def _runs(rows):
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


def _section_ids(html):
    return re.findall(r'<section id="([^"]+)"', html)


def test_rank_matrix_csv_shape(tmp_path):
    runs = _runs([
        _row(model="m", pr_auc=0.9),
        _row(model="a", pr_auc=0.5),
        _row(model="m", experiment="E1", dataset="lidds/S1", pr_auc=0.8),
        _row(model="m", experiment="E3", dataset="e3", pr_auc=0.7),
        _row(model="m", experiment="E3C", dataset="e3", pr_auc=0.6),
        _row(model="m", experiment="L3", dataset="l3_s1", pr_auc=0.55),
        _row(model="m", experiment="E4", dataset="lidds_to_adfa", pr_auc=0.6),
    ])
    path = write_rank_matrix(runs, tmp_path / "rank_matrix.csv")
    rm = pl.read_csv(path)
    assert rm.columns == ["model", "modality", "E1|lidds/S1", "E2|adfa", "E3|e3",
                          "E4|lidds_to_adfa"]
    assert rm["model"].to_list() == ["a", "m"]
    assert rm.row(0, named=True)["E2|adfa"] == 2.0
    assert rm.row(0, named=True)["E1|lidds/S1"] is None
    assert rm.row(1, named=True)["E2|adfa"] == 1.0
    assert rm.row(1, named=True)["E4|lidds_to_adfa"] == 1.0


def test_report_sections_in_order(tmp_path):
    runs = _runs([_row(model="a", pr_auc=0.9, ci_low=0.85, ci_high=0.95),
                  _row(model="b", pr_auc=0.5)])
    html = render_report(Paths(tmp_path), runs)
    assert _section_ids(html) == SECTION_IDS
    assert "standardized out-of-the-box benchmark under a fixed protocol" in html
    assert "best overall" not in html


def test_report_partial_results(tmp_path):
    runs = _runs([_row(model="a", pr_auc=0.8), _row(model="b", status="failed")])
    html = render_report(Paths(tmp_path), runs)
    assert _section_ids(html) == SECTION_IDS
    leakage = html.split('id="leakage"', 1)[1].split("</section>", 1)[0]
    assert "not run" in leakage


def test_report_escapes_html(tmp_path):
    runs = _runs([_row(model="m<script>alert(1)</script>", dataset="d<d>\"x",
                       pr_auc=0.7)])
    html = render_report(Paths(tmp_path), runs)
    assert "<script>" not in html
    assert "m&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "d&lt;d&gt;" in html


def test_write_report_writes_index(tmp_path):
    runs = _runs([_row(model="a", pr_auc=0.9, ci_low=0.85, ci_high=0.95)])
    assert write_report(Paths(tmp_path), runs) == tmp_path / "reports" / "index.html"
    assert (tmp_path / "reports" / "index.html").exists()


def test_report_leaderboards_exclude_control_reruns(tmp_path):
    """E3C's attack class is relabelled control-pool normals and L3 has no attacks, so
    neither belongs in the leaderboards or the compute table."""
    runs = _runs([_row(model="real", pr_auc=0.8, experiment="E3", dataset="e3"),
                  _row(model="ctrl", pr_auc=0.9, experiment="E3C", dataset="e3"),
                  _row(model="loso", pr_auc=0.7, experiment="L3", dataset="l3_s1")])
    html = render_report(Paths(tmp_path), runs)
    for sid in ("leaderboards", "compute"):
        sec = html.split(f'id="{sid}"', 1)[1].split("</section>", 1)[0]
        assert "real" in sec and "ctrl" not in sec and "loso" not in sec
