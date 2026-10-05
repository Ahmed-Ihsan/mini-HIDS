"""M1 walking skeleton: ingest -> split -> window -> bench -> report on synthetic raw data."""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from hids.cli import main
from tests.fixtures.synthetic import fake_scap_text, make_synthetic_raw


# representative subset (SPEC 12.8): supervised + unsupervised tabular, sequence;
# feature sets pinned so the smoke grid stays this small now that the per-experiment
# defaults cover F1-F5
SMOKE_MODELS = ["sk_logreg_l2", "sk_random_forest", "pyod_iforest", "pyod_ecod", "seq_stide"]


def bench_argv(root: Path, experiment: str) -> list[str]:
    return ["--root", str(root), "bench", "run", "--experiment", experiment,
            "--window-sizes", "100", "--models", ",".join(SMOKE_MODELS),
            "--feature-sets", "F1,F4", "--workers", "2", "--allow-dirty"]


def run_pipeline(root: Path, monkeypatch) -> None:
    make_synthetic_raw(root / "data/raw")
    # ingest binds `scap_to_text` by name at import, so patch it there
    monkeypatch.setattr("hids.datasets.ingest.scap_to_text", fake_scap_text)
    r = ["--root", str(root)]
    for src in ("adfa", "lidds", "local"):
        assert main(r + ["ingest", src]) == 0
    for e in ("E1", "E2", "E3"):
        assert main(r + ["split", "--experiment", e]) == 0
        assert main(r + ["window", "--experiment", e, "--window-sizes", "100"]) == 0
        assert main(bench_argv(root, e)) == 0
    assert main(r + ["report"]) == 0


@pytest.mark.e2e
def test_smoke_end_to_end(tmp_path, monkeypatch, capsys):
    start = time.monotonic()
    run_pipeline(tmp_path, monkeypatch)
    runs = pl.read_parquet(tmp_path / "results/runs.parquet")
    for exp in ("E1", "E2", "E3"):
        assert set(runs.filter(pl.col("experiment") == exp)["status"]) == {"ok"}, exp
    assert set(runs["model"]) == set(SMOKE_MODELS)
    lr = runs.filter((pl.col("experiment") == "E2") & (pl.col("dataset") == "adfa")
                     & (pl.col("model") == "sk_logreg_l2"))
    assert lr.height > 0 and all(v >= 0.9 for v in lr["pr_auc"])  # labels flow end to end
    assert any((tmp_path / "reports/leaderboards").glob("E3__e3__*"))
    # a second identical run resumes: nothing executes, no metric changes
    before = runs.drop(VOLATILE, strict=True).sort(KEYS)
    for e in ("E1", "E2", "E3"):
        assert main(bench_argv(tmp_path, e)) == 0
    assert capsys.readouterr().out.count(
        "executed=0 skipped_existing=5 failed=0") == 3
    after = pl.read_parquet(tmp_path / "results/runs.parquet")
    assert_frame_equal(before, after.drop(VOLATILE, strict=True).sort(KEYS))
    assert time.monotonic() - start < 120


VOLATILE = ["train_time_s", "infer_time_per_window_ms", "peak_ram_mb", "started_at",
            "finished_at"]
KEYS = ["experiment", "dataset", "model", "feature_set", "window_size"]


@pytest.mark.e2e
def test_smoke_reproducible(tmp_path, monkeypatch):
    frames = []
    for name in ("a", "b"):
        root = tmp_path / name
        run_pipeline(root, monkeypatch)
        df = pl.read_parquet(root / "results/runs.parquet")
        frames.append(df.drop(VOLATILE, strict=True).sort(KEYS))
    assert_frame_equal(frames[0], frames[1])
