import subprocess

import polars as pl

from hids.bench.provenance import (RunSpec, code_version, data_fingerprint, lib_versions,
                                   plan_runs, run_id, save_plan)
from hids.models.registry import REGISTRY
from hids.paths import Paths

S = RunSpec("E2", "adfa", "seq_stide", "F4", 100, 42, "unsupervised", "sequence")


def test_run_id_changes_with_code_and_data():
    assert len({run_id(S, "a", "x"), run_id(S, "b", "x"), run_id(S, "a", "y")}) == 3


def test_run_id_is_pure_and_16_hex():
    r = run_id(S, "a", "x")
    assert r == run_id(S, "a", "x") and len(r) == 16 and int(r, 16) >= 0
    assert run_id(RunSpec("E2", "adfa", "seq_stide", "F4", 100, 43, "unsupervised", "sequence"),
                  "a", "x") != r


def _git(repo, *a):
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)


def test_code_version_dirty_suffix(tmp_path):
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "f.txt").write_text("a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "x")
    head, dirty = code_version(tmp_path)
    assert len(head) == 40 and dirty is False
    (tmp_path / "f.txt").write_text("b")
    v, dirty = code_version(tmp_path)
    assert dirty is True and v.startswith(head + "+") and len(v.split("+")[1]) == 12
    int(v.split("+")[1], 16)


def test_data_fingerprint_order_content_and_names(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"1"); b.write_bytes(b"2")
    f = data_fingerprint([a, b])
    assert f == data_fingerprint([b, a])
    b.write_bytes(b"3")
    assert data_fingerprint([a, b]) != f
    c = tmp_path / "c.bin"
    c.write_bytes(b"1")
    assert data_fingerprint([c]) != data_fingerprint([a])  # rename changes it


def test_lib_versions_has_core_libs():
    v = lib_versions()
    assert {"polars", "numpy", "scikit-learn"} <= set(v)


def test_plan_filters_by_inputs():
    runs = plan_runs("E2", ["adfa"], REGISTRY, ["F1", "F4"], [100], 42)
    expected = {(m.name, fs) for m in REGISTRY.values() for fs in ("F1", "F4") if fs in m.inputs}
    assert {(r.model, r.feature_set) for r in runs} == expected
    assert all(r.experiment == "E2" and r.seed == 42 and r.window_size == 100 for r in runs)


def test_f5_dropped_without_timestamps():
    keep = plan_runs("E2", ["adfa"], REGISTRY, ["F1", "F5"], [100], 42)
    assert {r.feature_set for r in keep} == {"F1", "F5"}
    runs = plan_runs("E2", ["adfa"], REGISTRY, ["F1", "F5"], [100], 42, timestamps_ok=False)
    assert {r.feature_set for r in runs} == {"F1"}


def test_plan_order_by_cost():
    runs = plan_runs("E1", ["lidds/a", "lidds/b"], REGISTRY, ["F1", "F4"], [100, 250], 42)
    order = {"fast": 0, "medium": 1, "slow": 2}
    keys = [(order[REGISTRY[r.model].cost], r.experiment, r.window_size) for r in runs]
    assert keys == sorted(keys)


def test_save_plan_writes_run_ids_and_cost(tmp_path):
    paths = Paths(tmp_path)
    runs = plan_runs("E2", ["adfa"], REGISTRY, ["F1"], [100], 42)
    out = save_plan(paths, "E2", runs, REGISTRY, "test", {100: "fp"})
    assert out == tmp_path / "results" / "plan" / "E2.parquet"
    assert not list(out.parent.glob("*.tmp"))
    df = pl.read_parquet(out)
    assert df.height == len(runs) and df.columns[0] == "run_id"
    assert {"experiment", "dataset", "model", "feature_set", "window_size", "seed",
            "paradigm", "modality", "cost", "device"} <= set(df.columns)
    assert df["run_id"].to_list() == [run_id(r, "test", "fp") for r in runs]
    assert set(df["cost"]) <= {"fast", "medium", "slow"}
    assert set(df["device"]) <= {"cpu", "gpu"}


def test_data_fingerprint_directory_names_matter(tmp_path):
    for d in "AB":
        (tmp_path / d).mkdir()
    (tmp_path / "A" / "w.parquet").write_bytes(b"x")
    (tmp_path / "B" / "w.parquet").write_bytes(b"y")
    f1 = data_fingerprint([tmp_path / "A" / "w.parquet", tmp_path / "B" / "w.parquet"])
    (tmp_path / "A" / "w.parquet").write_bytes(b"y")
    (tmp_path / "B" / "w.parquet").write_bytes(b"x")
    f2 = data_fingerprint([tmp_path / "A" / "w.parquet", tmp_path / "B" / "w.parquet"])
    assert f1 != f2
    (tmp_path / "C").mkdir()
    (tmp_path / "C" / "w.parquet").write_bytes(b"x")
    (tmp_path / "A" / "w.parquet").unlink()
    f3 = data_fingerprint([tmp_path / "C" / "w.parquet", tmp_path / "B" / "w.parquet"])
    assert f3 != f2


def test_code_version_untracked_files(tmp_path):
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "f.txt").write_text("a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "x")
    (tmp_path / "ignored.txt").write_text("zzz")
    assert code_version(tmp_path)[1] is False
    (tmp_path / "new_mod.py").write_text("A")
    va, dirty = code_version(tmp_path)
    assert dirty is True and "+" in va
    (tmp_path / "new_mod.py").write_text("B")
    assert code_version(tmp_path)[0] != va
