"""F1: relative syscall-frequency vectors. Vocabulary is learned from training rows only."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FreqVectorizer(BaseEstimator, TransformerMixin):
    def fit(self, X: list[np.ndarray], y=None) -> "FreqVectorizer":
        self.vocab_ = (np.unique(np.concatenate([np.asarray(x) for x in X]))
                       if len(X) else np.array([], dtype=np.int32))
        return self

    def transform(self, X: list[np.ndarray]) -> np.ndarray:
        check_is_fitted(self, "vocab_")
        k = len(self.vocab_)
        out = np.zeros((len(X), k + 1), dtype=np.float32)
        for i, w in enumerate(X):
            n = len(w)
            if n == 0:
                continue
            pos = np.searchsorted(self.vocab_, w)
            pos_c = np.minimum(pos, max(k - 1, 0))
            known = (pos < k) & (self.vocab_[pos_c] == w) if k else np.zeros(n, bool)
            cols = np.where(known, pos_c, k)
            out[i] = np.bincount(cols, minlength=k + 1) / n
        return out
