"""Sequence baselines: STIDE (sliding-window k-gram lookup)."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PAD = 0


class Stide:
    def __init__(self, k: int):
        self.k = k
        self._grams: set[tuple] = set()

    def _grams_of(self, X: np.ndarray):
        X = np.asarray(X)
        if X.shape[1] < self.k:
            return np.empty((X.shape[0], 0, self.k), X.dtype)
        return sliding_window_view(X, self.k, axis=1)  # (n, w-k+1, k)

    def fit(self, X, y=None):
        g = self._grams_of(X)
        g = g[(g != PAD).all(axis=2)]
        self._grams = set(map(tuple, np.unique(g, axis=0).tolist())) if len(g) else set()
        return self

    def score(self, X) -> np.ndarray:
        g = self._grams_of(X)
        valid = (g != PAD).all(axis=2)
        out = np.zeros(g.shape[0], dtype=np.float64)
        for i in range(g.shape[0]):
            rows = g[i][valid[i]]
            if len(rows):
                miss = sum(tuple(r) not in self._grams for r in rows.tolist())
                out[i] = miss / len(rows)
        return out
