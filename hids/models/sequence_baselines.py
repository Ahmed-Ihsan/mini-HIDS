"""Sequence baselines: STIDE (sliding-window k-gram lookup), t-STIDE, Markov chain, HMM."""
from __future__ import annotations

import numpy as np
from hmmlearn.hmm import CategoricalHMM
from numpy.lib.stride_tricks import sliding_window_view

PAD = 0
UNK = 1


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


class TStide(Stide):
    """STIDE that also treats k-grams below a training frequency threshold as unseen."""

    def __init__(self, k: int, rare_freq: float):
        super().__init__(k)
        self.rare_freq = rare_freq
        self._counts: dict[tuple, int] = {}
        self._total = 0

    def fit(self, X, y=None):
        g = self._grams_of(X)
        g = g[(g != PAD).all(axis=2)]
        if len(g):
            uniq, cnt = np.unique(g, axis=0, return_counts=True)
            self._counts = dict(zip(map(tuple, uniq.tolist()), cnt.tolist()))
            self._total = int(cnt.sum())
        return self

    def score(self, X) -> np.ndarray:
        g = self._grams_of(X)
        valid = (g != PAD).all(axis=2)
        out = np.zeros(g.shape[0], dtype=np.float64)
        min_count = self.rare_freq * self._total
        for i in range(g.shape[0]):
            rows = g[i][valid[i]]
            if len(rows):
                miss = sum(self._counts.get(tuple(r), 0) < min_count for r in rows.tolist())
                out[i] = miss / len(rows)
        return out


class MarkovChain:
    """First-order Markov model over syscall ids; score = mean negative log-likelihood
    of the window's transitions under add-one smoothed transition probabilities."""

    def __init__(self):
        self._V = 2
        self._logp: np.ndarray = np.full((2, 2), -np.log(2.0))

    @staticmethod
    def _pairs(X: np.ndarray):
        a, b = X[:, :-1], X[:, 1:]
        keep = (a != PAD) & (b != PAD)
        return a[keep], b[keep]

    def fit(self, X, y=None):
        X = np.asarray(X)
        self._V = max(int(X.max()) + 1 if X.size else 2, 2)
        counts = np.ones((self._V, self._V), dtype=np.float64)
        a, b = self._pairs(X)
        if len(a):
            np.add.at(counts, (a, b), 1.0)
        self._logp = np.log(counts / counts.sum(axis=1, keepdims=True))
        return self

    def score(self, X) -> np.ndarray:
        X = np.where(np.asarray(X) >= self._V, UNK, X)
        a, b = X[:, :-1], X[:, 1:]
        valid = (a != PAD) & (b != PAD)
        nll = -self._logp[np.where(valid, a, 0), np.where(valid, b, 0)]
        cnt = valid.sum(axis=1)
        out = np.zeros(X.shape[0], dtype=np.float64)
        np.divide(np.where(valid, nll, 0.0).sum(axis=1), cnt, out=out, where=cnt > 0)
        return out


class HmmDetector:
    """Unsupervised n-state categorical HMM; score = negative per-event log-likelihood."""

    def __init__(self, n_states: int, seed: int):
        self.n_states = n_states
        self.seed = seed
        self._V = 2
        self._model: CategoricalHMM | None = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        self._V = max(int(X.max()) + 1 if X.size else 2, 2)
        seqs = [row[row != PAD] for row in X]
        seqs = [s for s in seqs if len(s)]
        data = np.concatenate(seqs).astype(np.int64).reshape(-1, 1)
        self._model = CategoricalHMM(
            n_components=self.n_states, random_state=self.seed, n_features=self._V
        )
        self._model.fit(data, [len(s) for s in seqs])
        self._model.emissionprob_ = self._model.emissionprob_ + 1e-6
        self._model.emissionprob_ /= self._model.emissionprob_.sum(axis=1, keepdims=True)
        return self

    def score(self, X) -> np.ndarray:
        assert self._model is not None
        X = np.where(np.asarray(X) >= self._V, UNK, X)
        out = np.zeros(X.shape[0], dtype=np.float64)
        for i, row in enumerate(X):
            seq = row[row != PAD].astype(np.int64).reshape(-1, 1)
            if len(seq):
                out[i] = -self._model.score(seq) / len(seq)
        return out
