"""ModelSpec (SPEC section 8.1), the Detector protocol and make_detector."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler


class Detector(Protocol):
    def fit(self, X, y: np.ndarray | None = None) -> "Detector": ...

    def score(self, X) -> np.ndarray: ...


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    paradigm: str  # "supervised" | "unsupervised"
    modality: str  # "tabular" | "sequence"
    inputs: frozenset[str]
    dense_only: bool
    needs_scaling: bool
    needs_pca: bool
    supports_class_weight: bool
    device: str
    cost: str
    train_cap: int | None
    factory: Callable[..., object]


class _PCA50(PCA):
    """PCA(n_components=min(50, n_features, n_samples)) resolved at fit time."""

    def __init__(self, random_state=None):
        super().__init__(random_state=random_state)

    def fit(self, X, y=None):
        self.n_components = min(50, X.shape[1], X.shape[0])
        return super().fit(X, y)

    def fit_transform(self, X, y=None):
        self.n_components = min(50, X.shape[1], X.shape[0])
        return super().fit_transform(X, y)


def make_detector(spec: ModelSpec, seed: int, sparse: bool = False,
                  batch_size: int | None = None) -> tuple[Detector, str]:
    from hids.models.adapters import PyODDetector, SklearnSupervised

    est = spec.factory(seed, batch_size) if spec.device == "gpu" else spec.factory(seed)
    if spec.modality == "sequence":
        return est, "none"  # factory already returns a Detector
    steps = []
    parts = []
    if spec.needs_scaling:
        steps.append(("scaler", MaxAbsScaler() if sparse else StandardScaler()))
        parts.append("maxabs_scaler" if sparse else "standard_scaler")
    if spec.needs_pca and not sparse:
        steps.append(("pca", _PCA50(random_state=seed)))
        parts.append("pca50")
    steps.append(("est", est))
    pipe = Pipeline(steps) if len(steps) > 1 else est
    prep = "+".join(parts) or "none"
    adapter = SklearnSupervised if spec.paradigm == "supervised" else PyODDetector
    return adapter(pipe), prep
