"""Score-level evaluation metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_scores(scores, labels, thr: float | None) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    two = pos > 0 and neg > 0
    out: dict = {
        "pr_auc": float(average_precision_score(labels, scores)) if two else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if two else None,
    }
    if thr is not None:
        flagged = scores >= thr
        tp = int((flagged & (labels == 1)).sum())
        fp = int((flagged & (labels == 0)).sum())
        tpr = tp / pos if pos else None
        fpr = fp / neg if neg else None
        prec = tp / int(flagged.sum()) if flagged.any() else None
        f1 = None
        if prec is not None and tpr is not None and (prec + tpr) > 0:
            f1 = 2 * prec * tpr / (prec + tpr)
        out.update(tpr=tpr, fpr=fpr, precision=prec, f1=f1)
    out["degenerate"] = bool(np.ptp(scores) == 0)
    return out
