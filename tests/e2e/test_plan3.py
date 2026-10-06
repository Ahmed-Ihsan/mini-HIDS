"""Plan 3 end-to-end smoke: E3C, E4, L3, leakage checks L1-L4 and the HTML report."""
from __future__ import annotations

import time

import polars as pl
import pytest

from hids.cli import main
from hids.config import load_config
from tests.e2e.test_smoke import SMOKE_MODELS, bench_argv
from tests.fixtures.synthetic import fake_scap_text, make_synthetic_raw

SECTION_IDS = ("protocol", "datasets", "ingest", "leaderboards", "rank-matrix",
               "leakage", "compute", "deviations")
L3_DATASETS = {f"l3_session_{i:03d}" for i in range(1, 6)}


def hids(root, *args: str) -> int:
    return main(["--root", str(root), *args])


@pytest.mark.e2e
def test_plan3_end_to_end(tmp_path, monkeypatch):
    start = time.monotonic()
    make_synthetic_raw(tmp_path / "data/raw")
    # ingest binds `scap_to_text` by name at import, so patch it there
    monkeypatch.setattr("hids.datasets.ingest.scap_to_text", fake_scap_text)
    # the CLI calls load_config() itself; route it through an override so local
    # ingest reads the 600-line synthetic stream in 50-line batches
    real_load_config = load_config
    monkeypatch.setattr(
        "hids.cli.load_config",
        lambda *a, **k: real_load_config(*a, ingest_batch_lines=50, **k))

    for src in ("adfa", "lidds", "local"):
        assert hids(tmp_path, "ingest", src) == 0
    for e in ("E1", "E2", "E3", "E3C"):
        assert hids(tmp_path, "split", "--experiment", e) == 0
        assert hids(tmp_path, "window", "--experiment", e, "--window-sizes", "100") == 0
        assert main(bench_argv(tmp_path, e)) == 0

    assert hids(tmp_path, "split", "--experiment", "E4") == 0
    assert hids(tmp_path, "window", "--experiment", "E4", "--window-sizes", "100") == 0
    assert hids(tmp_path, "bench", "run", "--experiment", "E4", "--top-k", "1",
                "--feature-sets", "F1,F4", "--workers", "2", "--allow-dirty") == 0

    assert hids(tmp_path, "split", "--experiment", "L3") == 0
    assert hids(tmp_path, "window", "--experiment", "L3", "--window-sizes", "100") == 0
    assert hids(tmp_path, "bench", "run", "--experiment", "L3", "--top-k", "1",
                "--workers", "2", "--allow-dirty") == 0

    for check in ("l1", "l2", "l3", "l4"):
        assert hids(tmp_path, "leak", check) == 0, check
    assert hids(tmp_path, "report") == 0

    runs = pl.read_parquet(tmp_path / "results/runs.parquet")
    e3_ok = runs.filter((pl.col("experiment") == "E3") & (pl.col("status") == "ok"))
    assert e3_ok.height > 0
    assert e3_ok["leak_flag"].is_not_null().all()
    assert e3_ok["fa_per_hour_at_fpr"].is_not_null().all()
    for n in range(1, 5):
        assert (tmp_path / f"results/leakage/l{n}.parquet").is_file()
    assert (tmp_path / "reports/index.html").is_file()
    assert (tmp_path / "reports/rank_matrix.csv").is_file()
    assert set(runs.filter(pl.col("experiment") == "L3")["dataset"]) == L3_DATASETS
    html = (tmp_path / "reports/index.html").read_text()
    pos = [html.find(f'id="{sid}"') for sid in SECTION_IDS]
    missing = [sid for sid, p in zip(SECTION_IDS, pos) if p < 0]
    assert not missing, missing
    assert pos == sorted(pos), SECTION_IDS
    print(f"plan3 e2e wall-clock: {time.monotonic() - start:.1f}s")
