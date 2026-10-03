"""Threshold selection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def threshold_fpr(normal_val_scores: np.ndarray, q: float) -> float:
    return float(np.quantile(normal_val_scores, q))


def threshold_f1(scores, labels) -> float | None:
    scores, labels = np.asarray(scores), np.asarray(labels)
    if not (labels == 1).any():
        return None
    p, r, thr = precision_recall_curve(labels, scores)
    p, r = p[:-1], r[:-1]  # align with thresholds
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(f1 == f1.max())
    return float(thr[best[-1]])  # thresholds ascending -> last = highest
