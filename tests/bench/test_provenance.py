import subprocess

from hids.bench.provenance import (RunSpec, code_version, data_fingerprint, lib_versions,
                                   plan_runs, run_id)
from hids.models.registry import REGISTRY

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
    assert {(r.model, r.feature_set) for r in runs} == {
        ("sk_logreg_l2", "F1"), ("sk_random_forest", "F1"),
        ("pyod_iforest", "F1"), ("pyod_ecod", "F1"), ("pyod_gmm5", "F1"),
        ("seq_stide", "F4")}
    assert all(r.experiment == "E2" and r.seed == 42 and r.window_size == 100 for r in runs)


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
