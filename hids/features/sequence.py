"""F4: integer-encoded sequences. 0 = PAD, 1 = UNK, known codes -> 2.. (ascending code order).
The index is learned from training rows only."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class SequenceEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, window_size: int):
        self.window_size = window_size

    def fit(self, X: list[np.ndarray], y=None) -> "SequenceEncoder":
        codes = (np.unique(np.concatenate([np.asarray(x) for x in X]))
                 if len(X) else np.array([], dtype=np.int32))
        self.index_ = {int(c): i + 2 for i, c in enumerate(codes)}
        return self

    def transform(self, X: list[np.ndarray]) -> np.ndarray:
        check_is_fitted(self, "index_")
        out = np.zeros((len(X), self.window_size), dtype=np.int32)
        get = self.index_.get
        for i, w in enumerate(X):
            w = w[: self.window_size]
            out[i, : len(w)] = [get(int(c), 1) for c in w]
        return out
