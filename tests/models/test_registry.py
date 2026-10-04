import dataclasses
from collections import Counter

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.preprocessing import MaxAbsScaler

from hids.config import load_config
from hids.models.adapters import PyODDetector, SklearnSupervised
from hids.models.catalog_supervised import supervised_specs
from hids.models.registry import REGISTRY
from hids.models.spec import make_detector

SUP_TAB = [
    "sk_logreg_l2", "sk_logreg_l1", "sk_ridge", "sk_sgd_hinge", "sk_sgd_modhuber",
    "sk_perceptron", "sk_linear_svc", "sk_lda", "sk_qda",
    "sk_gaussian_nb", "sk_multinomial_nb", "sk_complement_nb", "sk_bernoulli_nb",
    "sk_knn5", "sk_knn15_dist", "sk_nearest_centroid",
    "sk_svc_rbf", "sk_svc_poly", "sk_nusvc", "sk_gaussian_process",
    "sk_decision_tree", "sk_extra_tree",
    "sk_random_forest", "sk_extra_trees", "sk_adaboost", "sk_gradient_boosting",
    "sk_hist_gb", "sk_bagging_dt", "sk_stacking",
    "xgb_classifier", "lgbm_classifier", "cat_classifier",
    "sk_mlp_small", "sk_mlp_large",
]


def test_registry_full_order():
    assert list(REGISTRY) == SUP_TAB + ["pyod_iforest", "pyod_ecod", "pyod_gmm5", "seq_stide"]


def test_supervised_tabular_catalog():
    specs = supervised_specs(load_config())
    assert [s.name for s in specs] == SUP_TAB
    assert Counter(s.family for s in specs) == {"linear": 9, "naive_bayes": 4, "neighbors": 3,
                                                "kernel": 4, "tree": 2, "ensemble": 7,
                                                "boosting": 3, "neural": 2}
    by = {s.name: s for s in specs}
    assert {n for n, s in by.items() if s.dense_only} == {"sk_lda", "sk_qda", "sk_gaussian_nb",
                                                          "sk_gaussian_process", "sk_hist_gb",
                                                          "sk_stacking", "cat_classifier"}
    assert {n for n, s in by.items() if s.cost == "slow"} == {"sk_knn5", "sk_knn15_dist",
                                                              "sk_svc_rbf", "sk_svc_poly",
                                                              "sk_nusvc", "sk_gaussian_process"}
    assert by["sk_gaussian_process"].train_cap == 5000 and by["sk_knn5"].train_cap == 20000
    assert by["sk_qda"].needs_pca and not by["sk_multinomial_nb"].needs_scaling


def _with_nusvc_xfail(names):
    return [
        pytest.param(n, marks=pytest.mark.xfail(
            raises=ValueError, strict=True,
            reason="NuSVC default nu=0.5 is infeasible for the 50/10 split; "
                   "the benchmark records this as run status 'failed'"))
        if n == "sk_nusvc" else n
        for n in names
    ]


CONTRACT_TAB = _with_nusvc_xfail(SUP_TAB)

@pytest.mark.parametrize("name", CONTRACT_TAB)
def test_supervised_contract_dense_and_sparse(name):
    spec = REGISTRY[name]
    rng = np.random.default_rng(0)
    X = rng.random((60, 8))
    y = np.r_[np.zeros(50), np.ones(10)]
    det, _ = make_detector(spec, 42)
    det.fit(X, y)
    s = det.score(X)
    assert s.shape == (60,) and s.dtype == np.float64 and np.isfinite(s).all()
    if spec.dense_only:
        return
    det, _ = make_detector(spec, 42, sparse=True)
    det.fit(sp.csr_matrix(X), y)
    s = det.score(sp.csr_matrix(X))
    assert s.shape == (60,) and s.dtype == np.float64 and np.isfinite(s).all()


def test_single_thread_params():
    for name in SUP_TAB:
        for k, v in REGISTRY[name].factory(0).get_params(deep=True).items():
            if k.endswith(("n_jobs", "thread_count", "nthread")):
                assert v == 1, f"{name}: {k}={v}"


def test_spec_fields():
    s = REGISTRY["sk_logreg_l2"]
    assert (s.family, s.paradigm, s.modality) == ("linear", "supervised", "tabular")
    assert s.inputs == frozenset({"F1", "F2", "F3", "F5"})
    assert s.needs_scaling and not s.needs_pca and s.supports_class_weight
    assert s.device == "cpu" and s.cost == "fast" and s.train_cap is None
    assert REGISTRY["sk_random_forest"].cost == "medium"
    assert REGISTRY["pyod_ecod"].dense_only and REGISTRY["pyod_ecod"].inputs == frozenset({"F1", "F5"})
    assert REGISTRY["seq_stide"].inputs == frozenset({"F4"})


def test_gmm5_spec_and_components():
    s = REGISTRY["pyod_gmm5"]
    assert (s.family, s.paradigm, s.modality) == ("probabilistic", "unsupervised", "tabular")
    assert s.inputs == frozenset({"F1", "F5"}) and s.dense_only and not s.needs_scaling
    det, p = make_detector(s, 7)
    assert isinstance(det, PyODDetector) and p == "none"
    assert det.estimator.n_components == 5 and det.estimator.random_state == 7


def test_adapters_and_preprocessing():
    d, p = make_detector(REGISTRY["sk_logreg_l2"], 1)
    assert isinstance(d, SklearnSupervised) and p == "standard_scaler"
    d, p = make_detector(REGISTRY["pyod_iforest"], 1)
    assert isinstance(d, PyODDetector) and p == "none"


def test_make_detector_sparse_uses_maxabs():
    det, p = make_detector(REGISTRY["sk_logreg_l2"], 1, sparse=True)
    assert isinstance(det, SklearnSupervised) and p == "maxabs_scaler"
    assert isinstance(det.estimator.steps[0][1], MaxAbsScaler)
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.random((60, 8)))
    y = np.r_[np.zeros(50), np.ones(10)]
    det.fit(X, y)
    s = det.score(X)
    assert s.shape == (60,) and np.isfinite(s).all()


def test_make_detector_sparse_skips_pca():
    spec = dataclasses.replace(REGISTRY["sk_logreg_l2"], needs_pca=True)
    _, p = make_detector(spec, 1, sparse=True)
    assert p == "maxabs_scaler"
    _, p = make_detector(spec, 1)
    assert p == "standard_scaler+pca50"


def test_make_detector_gpu_factory_gets_batch_size():
    calls = []

    def factory(seed, batch_size=None):
        calls.append((seed, batch_size))
        return object()

    spec = dataclasses.replace(REGISTRY["sk_logreg_l2"], device="gpu", factory=factory)
    make_detector(spec, 9, batch_size=128)
    assert calls == [(9, 128)]
    calls.clear()
    make_detector(spec, 9)
    assert calls == [(9, None)]


@pytest.mark.parametrize("name", _with_nusvc_xfail(list(REGISTRY)))
def test_contract_fit_score_finite(name):
    spec = REGISTRY[name]; rng = np.random.default_rng(0)
    X = rng.integers(2, 12, (60, 20)).astype(np.int32) if spec.modality == "sequence" else rng.random((60, 8))
    y = np.r_[np.zeros(50), np.ones(10)]
    det, _ = make_detector(spec, 42)
    det.fit(X, y if spec.paradigm == "supervised" else None)
    s = det.score(X); assert s.shape == (60,) and np.isfinite(s).all()
    assert s.dtype == np.float64
