"""F2: raw 2-/3-gram counts; F3: TF-IDF over those counts (SPEC 7.2).

N-gram keys are int64: 2-gram (1 << 60) | a << 20 | b, 3-gram (2 << 60) | a << 40 | b << 20 | c,
so syscall codes must be < 2**20. Vocabulary and IDF are learned from training rows only.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.utils.validation import check_is_fitted

_MAX_CODE = 1 << 20


def _ngram_keys(w: np.ndarray) -> np.ndarray:
    """int64 keys of every 2- and 3-gram in one window, vectorised."""
    w = np.asarray(w, dtype=np.int64)
    if w.size and int(w.max()) >= _MAX_CODE:
        raise ValueError("syscall codes must be < 2**20")
    if w.size < 2:
        return np.empty(0, dtype=np.int64)
    k2 = (1 << 60) | (w[:-1] << 20) | w[1:]
    if w.size < 3:
        return k2
    k3 = (2 << 60) | (w[:-2] << 40) | (w[1:-1] << 20) | w[2:]
    return np.concatenate([k2, k3])


class NgramVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, top_k: int):
        self.top_k = top_k

    def fit(self, X: list[np.ndarray], y=None) -> "NgramVectorizer":
        per_window = [np.unique(_ngram_keys(w)) for w in X]
        if per_window:
            keys, df = np.unique(np.concatenate(per_window), return_counts=True)
            order = np.lexsort((keys, -df))  # document frequency desc, ties by key asc
            self.vocab_ = keys[order[: min(self.top_k, keys.size)]]
        else:
            self.vocab_ = np.empty(0, dtype=np.int64)
        by_key = np.argsort(self.vocab_)  # vocab_ is in DF order; lookups need key order
        self._sorted_keys_ = self.vocab_[by_key]
        self._col_of_sorted_ = by_key
        return self

    def transform(self, X: list[np.ndarray]) -> sparse.csr_matrix:
        check_is_fitted(self, "vocab_")
        rows, cols, vals = [], [], []
        for i, w in enumerate(X):
            keys = _ngram_keys(w)
            if keys.size and self._sorted_keys_.size:
                uniq, cnt = np.unique(keys, return_counts=True)
                pos = np.searchsorted(self._sorted_keys_, uniq)
                np.minimum(pos, self._sorted_keys_.size - 1, out=pos)
                hit = self._sorted_keys_[pos] == uniq
                rows.append(np.full(int(hit.sum()), i, dtype=np.int32))
                cols.append(self._col_of_sorted_[pos[hit]])
                vals.append(cnt[hit].astype(np.float32))
        if rows:
            row, col, val = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        else:
            row, col, val = (np.empty(0, np.int32), np.empty(0, np.int64),
                             np.empty(0, np.float32))
        return sparse.csr_matrix((val, (row, col)),
                                 shape=(len(X), self.vocab_.size), dtype=np.float32)


class TfidfNgram(NgramVectorizer):
    """F2 counts passed through TfidfTransformer(smooth_idf=True, norm="l2")."""

    def __init__(self, top_k: int):
        super().__init__(top_k=top_k)
        self.tfidf = TfidfTransformer(smooth_idf=True, norm="l2")

    @property
    def idf_(self) -> np.ndarray:
        return self.tfidf.idf_

    def fit(self, X: list[np.ndarray], y=None) -> "TfidfNgram":
        super().fit(X, y)
        self.tfidf.fit(NgramVectorizer.transform(self, X))
        return self

    def transform(self, X: list[np.ndarray]) -> sparse.csr_matrix:
        return self.tfidf.transform(NgramVectorizer.transform(self, X)).astype(np.float32)
