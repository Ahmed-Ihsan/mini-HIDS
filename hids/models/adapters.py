"""Adapters giving sklearn / PyOD estimators the uniform Detector interface."""
from __future__ import annotations

import numpy as np


class SklearnSupervised:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("SklearnSupervised.fit requires y")
        self.estimator.fit(X, y)
        return self

    def score(self, X) -> np.ndarray:
        if hasattr(self.estimator, "predict_proba"):
            s = self.estimator.predict_proba(X)[:, 1]
        else:
            s = self.estimator.decision_function(X)
        return np.asarray(s, dtype=np.float64)


class PyODDetector:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None):
        self.estimator.fit(X)
        return self

    def score(self, X) -> np.ndarray:
        return np.asarray(self.estimator.decision_function(X), dtype=np.float64)
