"""Score-level evaluation metrics."""
from __future__ import annotations

import numpy as np
import polars as pl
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
        fn, tn = pos - tp, neg - fp
        tpr = tp / pos if pos else None
        fpr = fp / neg if neg else None
        prec = tp / int(flagged.sum()) if flagged.any() else None
        f1 = None
        if prec is not None and tpr is not None and (prec + tpr) > 0:
            f1 = 2 * prec * tpr / (prec + tpr)
        spec = tn / neg if neg else None
        acc = (tp + tn) / (pos + neg) if pos + neg else None
        bal = (tpr + spec) / 2 if tpr is not None and spec is not None else None
        den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        mcc = (tp * tn - fp * fn) / den ** 0.5 if den else None
        out.update(tpr=tpr, fpr=fpr, precision=prec, f1=f1, tp=tp, fp=fp, tn=tn, fn=fn,
                   specificity=spec, accuracy=acc, balanced_accuracy=bal, mcc=mcc)
    out["degenerate"] = bool(np.ptp(scores) == 0)
    return out


def recording_rates(scores, labels, trace_ids, roles, sources, thr: float) -> dict:
    """Per-recording rates (SPEC §10.2): detection rate over attack recordings;
    false-alarm recording rate over normal recordings, excluding local sessions."""
    df = pl.DataFrame({
        "trace_id": list(trace_ids), "role": list(roles), "source": list(sources),
        "label": np.asarray(labels).astype(int),
        "flagged": np.asarray(scores, dtype=np.float64) >= thr})
    atk = df.filter(pl.col("role") == "attack")
    det = atk.filter(pl.col("flagged") & (pl.col("label") == 1))["trace_id"].n_unique()
    nor = df.filter((pl.col("role") == "normal") & (pl.col("source") != "local"))
    nfa = nor.filter(pl.col("flagged"))["trace_id"].n_unique()
    return {"detection_rate": det / atk["trace_id"].n_unique() if atk.height else None,
            "false_alarm_rec_rate": nfa / nor["trace_id"].n_unique() if nor.height else None}
