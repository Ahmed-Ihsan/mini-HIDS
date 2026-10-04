import hashlib

import numpy as np
import polars as pl
import scipy.sparse as sp

from hids.bench.prep import apply_train_cap, densify
from hids.config import load_config


def _fit(labels: list[int]) -> pl.DataFrame:
    return pl.DataFrame({"window_id": [f"w{i}" for i in range(len(labels))], "label": labels})


def test_cap_noop_below_cap():
    fit = _fit([0] * 8 + [1] * 2)
    a, h = apply_train_cap(fit, 20, 42, stratify=True)
    assert a.equals(fit) and h is None
    b, hb = apply_train_cap(fit, None, 42, stratify=False)
    assert b.equals(fit) and hb is None


def test_cap_stratified_exact_and_seeded():
    fit = pl.DataFrame({"window_id": [f"w{i}" for i in range(100)], "label": [1] * 10 + [0] * 90})
    a, ha = apply_train_cap(fit, 20, 42, stratify=True)
    b, hb = apply_train_cap(fit, 20, 42, stratify=True)
    assert a.height == 20 and (a["label"] == 1).sum() == 2 and a.equals(b) and ha == hb and len(ha) == 16
    assert a["window_id"].to_list() == sorted(a["window_id"].to_list(), key=lambda s: int(s[1:]))


def test_cap_keeps_rare_class():
    fit = _fit([1] + [0] * 999)
    a, _ = apply_train_cap(fit, 10, 7, stratify=True)
    assert a.height == 10 and (a["label"] == 1).sum() == 1
    ids = a["window_id"].to_list()
    assert ids[0] == "w0" and ids == sorted(ids, key=lambda s: int(s[1:]))


def test_cap_unstratified_exact_and_seeded():
    fit = _fit([1] * 20 + [0] * 30)
    a, h = apply_train_cap(fit, 10, 3, stratify=False)
    b, hb = apply_train_cap(fit, 10, 3, stratify=False)
    assert a.height == 10 and a.equals(b) and h == hb and len(h) == 16
    assert a["window_id"].to_list() == sorted(a["window_id"].to_list(), key=lambda s: int(s[1:]))


def test_cap_hash_is_sha256_over_sorted_ids():
    fit = _fit([0] * 20 + [1] * 10)
    a, h = apply_train_cap(fit, 12, 5, stratify=False)
    expect = hashlib.sha256("\n".join(sorted(a["window_id"].to_list())).encode("utf-8")).hexdigest()[:16]
    assert h == expect


def test_densify_limits():
    mats = [sp.csr_matrix(np.arange(50, dtype=np.float32).reshape(10, 5)),
            sp.csr_matrix(np.arange(25, dtype=np.float32).reshape(5, 5))]
    assert densify(mats, 74) is None
    dense = densify(mats, 75)
    assert dense is not None
    assert all(isinstance(m, np.ndarray) for m in dense)
    assert dense[0].shape == (10, 5) and dense[1].shape == (5, 5)
    assert np.array_equal(dense[0], np.arange(50, dtype=np.float32).reshape(10, 5))


def test_densify_noop_when_all_dense():
    arr = np.ones((2, 3))
    out = densify([arr], 1)
    assert len(out) == 1 and out[0] is arr


def test_config_caps_loaded():
    cfg = load_config()
    assert cfg.slow_train_cap == 20000 and cfg.gp_train_cap == 5000
