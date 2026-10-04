import numpy as np
import pytest

from hids.models.adapters import PyODDetector, SklearnSupervised
from hids.models.registry import REGISTRY
from hids.models.spec import make_detector


def test_registry_plan1_models():
    assert list(REGISTRY) == ["sk_logreg_l2", "sk_random_forest", "pyod_iforest", "pyod_ecod",
                              "pyod_gmm5", "seq_stide"]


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


@pytest.mark.parametrize("name", list(REGISTRY))
def test_contract_fit_score_finite(name):
    spec = REGISTRY[name]; rng = np.random.default_rng(0)
    X = rng.integers(2, 12, (60, 20)).astype(np.int32) if spec.modality == "sequence" else rng.random((60, 8))
    y = np.r_[np.zeros(50), np.ones(10)]
    det, _ = make_detector(spec, 42)
    det.fit(X, y if spec.paradigm == "supervised" else None)
    s = det.score(X); assert s.shape == (60,) and np.isfinite(s).all()
    assert s.dtype == np.float64
