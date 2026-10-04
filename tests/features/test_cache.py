"""Feature cache (ADR-0014): file-locked entries keyed by code + data hashes."""
import json
import multiprocessing as mp
import os
import signal
import time
from dataclasses import asdict

import numpy as np
import pytest
from scipy import sparse

from hids.features.cache import FeatureCache
from tests.features import cache_helpers as helpers


def dense_build():
    return (np.ones((2, 2), np.float32), np.ones((1, 2), np.float32),
            np.ones((1, 2), np.float32), {"v": 1})


def boom():
    raise AssertionError("build must not run on a cache hit")


def test_hit_does_not_rebuild(tmp_path):
    c, key = FeatureCache(tmp_path), helpers.make_key()
    entry = tmp_path / key.digest()
    assert len(key.digest()) == 64 and entry.name == key.digest()

    Xtr, Xva, Xte, built = c.get_or_build(key, dense_build)
    assert built and Xtr.shape == (2, 2) and Xva.shape == (1, 2) and Xte.shape == (1, 2)
    assert (entry / "X_train.npy").exists() and not (entry / "X_train.npz").exists()
    assert (entry / "transformer.pkl").exists()
    assert json.loads((entry / "meta.json").read_text()) == asdict(key)

    tr2, va2, te2, built2 = c.get_or_build(key, boom)
    assert not built2
    for a, b in ((Xtr, tr2), (Xva, va2), (Xte, te2)):
        assert np.array_equal(a, b) and a.dtype == b.dtype


def test_code_version_change_forces_refit(tmp_path):
    c, calls = FeatureCache(tmp_path), []

    def build():
        calls.append(1)
        return np.ones((2, 2)), np.ones((1, 2)), np.ones((1, 2)), {"v": 1}

    key = helpers.make_key()
    c.get_or_build(key, build)
    c.get_or_build(helpers.make_key(code_version="other"), build)
    assert len(calls) == 2


@pytest.mark.parametrize("field,value", [
    ("windows_hash", "w1"), ("paradigm", "supervised"), ("cap_hash", "abc123")])
def test_window_file_change_forces_refit(tmp_path, field, value):
    c, calls = FeatureCache(tmp_path), []

    def build():
        calls.append(1)
        return np.ones((2, 2)), np.ones((1, 2)), np.ones((1, 2)), {"v": 1}

    key = helpers.make_key()
    c.get_or_build(key, build)
    c.get_or_build(helpers.make_key(**{field: value}), build)
    assert len(calls) == 2


def test_sparse_roundtrip(tmp_path):
    c, key = FeatureCache(tmp_path), helpers.make_key(feature_set="F2")
    Xtr = sparse.csr_matrix(np.array([[0.0, 1.5], [2.0, 0.0]], np.float32))
    Xva = sparse.csr_matrix((1, 2), dtype=np.float32)

    tr, va, te, built = c.get_or_build(
        key, lambda: (Xtr, Xva, Xtr.copy(), {"kind": "f2"}))
    assert built
    assert sparse.isspmatrix_csr(tr) and tr.dtype == np.float32
    assert (tr != Xtr).nnz == 0 and va.nnz == 0 and va.shape == (1, 2)
    entry = tmp_path / key.digest()
    assert (entry / "X_train.npz").exists() and not (entry / "X_train.npy").exists()

    tr2, va2, te2, built2 = c.get_or_build(key, boom)
    assert not built2
    assert sparse.isspmatrix_csr(tr2) and tr2.dtype == np.float32
    assert (tr2 != Xtr).nnz == 0 and va2.nnz == 0 and va2.shape == (1, 2)


def test_concurrent_requests_build_once(tmp_path):
    key, marker = helpers.make_key(), tmp_path / "built.txt"
    outs = [tmp_path / f"p{i}.json" for i in range(2)]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=helpers.worker,
                         args=(str(tmp_path), key, str(marker), str(out)))
             for out in outs]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
    assert all(p.exitcode == 0 for p in procs)
    assert len(marker.read_text().splitlines()) == 1  # fitted exactly once

    r0, r1 = (json.loads(out.read_text()) for out in outs)
    assert sorted(r["built"] for r in (r0, r1)) == [False, True]
    assert r0["digest"] == r1["digest"] and r0["shapes"] == r1["shapes"] == [[2, 2], [1, 2], [1, 2]]


def test_lock_released_when_holder_killed(tmp_path):
    c, key = FeatureCache(tmp_path), helpers.make_key()
    started = tmp_path / "started"
    ctx = mp.get_context("spawn")
    holder = ctx.Process(target=helpers.hold_lock,
                         args=(str(tmp_path), key, str(started)))
    holder.start()
    deadline = time.monotonic() + 10
    while not started.exists() and time.monotonic() < deadline:  # lock is held now
        time.sleep(0.02)
    assert started.exists()
    os.kill(holder.pid, signal.SIGKILL)
    holder.join(30)

    tmp = tmp_path / f"{key.digest()}.tmp"  # simulate a half-written entry
    tmp.mkdir()
    (tmp / "X_train.npy").write_bytes(b"garbage")

    Xtr, Xva, Xte, built = c.get_or_build(key, dense_build)
    assert built and Xtr.shape == (2, 2)
    assert not tmp.exists()  # get_or_build cleared the leftover before writing

    leftover = tmp_path / f"{key.digest()}.tmp"  # clean_tmp removes *.tmp dirs
    leftover.mkdir()
    (leftover / "junk").write_text("x")
    assert c.clean_tmp() == 1 and not leftover.exists()
    assert c.clean_tmp() == 0


def test_prune_old_code_versions(tmp_path):
    c = FeatureCache(tmp_path)
    old, cur = helpers.make_key(), helpers.make_key(code_version="v2")
    c.get_or_build(old, dense_build)
    c.get_or_build(cur, dense_build)

    assert c.prune("v2") == 1
    assert not (tmp_path / old.digest()).exists()
    assert (tmp_path / cur.digest()).exists()
    assert c.get_or_build(cur, boom)[3] is False  # survivor still hits
    assert c.prune("v2") == 0
