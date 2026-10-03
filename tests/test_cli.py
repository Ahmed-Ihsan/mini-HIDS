import polars as pl

from hids.cli import main
from hids.config import load_config
from hids.datasets.ingest import ingest_source
from hids.paths import Paths
from tests.fixtures.adfa import make_adfa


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
