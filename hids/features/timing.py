"""F5: inter-call timing features over int64 ns timestamps. Stateless, no fitted vocabulary."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TimingFeatures(BaseEstimator, TransformerMixin):
    """Nine features per window (SPEC 7.2 F5): log1p of the gap Delta-t mean, std, min,
    p50, p90, p99, max (Delta-t = np.diff(ts) clipped at 0), calls per second, and the
    window duration in seconds (0 calls/s when the duration is 0)."""

    def fit(self, X: list[np.ndarray], y=None) -> "TimingFeatures":
        return self

    def transform(self, X: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(X), 9), dtype=np.float32)
        for i, ts in enumerate(X):
            ts = np.asarray(ts, dtype=np.int64)
            dt = np.clip(np.diff(ts), 0, None).astype(np.float64)
            if dt.size:
                stats = [dt.mean(), dt.std(), dt.min(),
                         *np.percentile(dt, (50, 90, 99)), dt.max()]
            else:
                stats = [0.0] * 7
            duration_s = float(ts[-1] - ts[0]) / 1e9 if ts.size else 0.0
            out[i, :7] = np.log1p(stats)
            out[i, 7] = (ts.size - 1) / duration_s if duration_s > 0 else 0.0
            out[i, 8] = duration_s
        return out
