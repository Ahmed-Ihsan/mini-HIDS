"""Score-level evaluation metrics."""
from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score


def roc_auc_fast(y: np.ndarray, s: np.ndarray) -> float:
    """Tie-corrected rank-sum ROC-AUC (Mann-Whitney); equals sklearn, ~4x faster."""
    order = np.argsort(s)
    xs, ys = s[order], y[order]
    n = s.size
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ends = np.r_[starts[1:], n]
    avg_rank = (starts + 1 + ends) / 2.0
    block = np.cumsum(np.r_[True, xs[1:] != xs[:-1]]) - 1
    n_pos = float(ys.sum())
    sum_pos = float(avg_rank[block][ys == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * (n - n_pos))


def pr_auc_fast(y: np.ndarray, s: np.ndarray) -> float:
    """Step-wise average precision; equals sklearn, ~2x faster."""
    order = np.argsort(s)[::-1]
    xs, ys = s[order], y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    last = np.r_[xs[1:] != xs[:-1], True]  # last element of each tie block
    tpc, fpc = tp[last].astype(np.float64), fp[last]
    recall = tpc / tpc[-1]
    precision = tpc / (tpc + fpc)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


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


_TTD_NONE = {"ttd_s_median": None, "ttd_s_p90": None,
             "ttd_calls_median": None, "ttd_calls_p90": None}


def time_to_detect(test: pl.DataFrame, scores, thr: float, traces: pl.DataFrame) -> dict:
    """Time to detect (SPEC §10.2): per attack recording with a known exploit start, the
    first flagged label-1 window; seconds and syscalls from the exploit start; median/p90."""
    flagged = test.with_columns(flag=np.asarray(scores, dtype=np.float64) >= thr).filter(
        (pl.col("role") == "attack") & (pl.col("label") == 1) & pl.col("flag"))
    if not flagged.height:
        return dict(_TTD_NONE)
    first = (flagged.group_by("trace_id")
             .agg(pl.exclude("trace_id").sort_by("end_idx").first()))
    det = (first.join(traces.select("trace_id", "exploit_start_ts", "exploit_start_idx"),
                      on="trace_id", how="inner")
           .filter(pl.col("exploit_start_ts").is_not_null())
           .with_columns(ttd_s=(pl.col("end_ts") - pl.col("exploit_start_ts")) / 1e9,
                         ttd_calls=(pl.col("end_idx") - pl.col("exploit_start_idx"))
                         .cast(pl.Float64)))
    if not det.height:
        return dict(_TTD_NONE)
    s = det["ttd_s"].drop_nulls().to_numpy()
    c = det["ttd_calls"].drop_nulls().to_numpy()
    return {"ttd_s_median": float(np.percentile(s, 50)) if s.size else None,
            "ttd_s_p90": float(np.percentile(s, 90)) if s.size else None,
            "ttd_calls_median": float(np.percentile(c, 50)) if c.size else None,
            "ttd_calls_p90": float(np.percentile(c, 90)) if c.size else None}
