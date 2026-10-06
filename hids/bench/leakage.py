"""Leakage checks (ADR-0011, SPEC section 9.2).

L2 matches every ok E3 run to its E3C control rerun (same dataset, model, feature
set, window size, seed); the control ROC-AUC becomes the host-leak score.
L1 measures how separable local and LID-DS normal windows are by host origin alone.
L3 reruns the per-modality top-k E3 models once per held-out local session and
reports the FPR at tau_fpr on the held-out session's test windows.
L4 compares each model's best F5 result against its best F1-F4 result in E3,
next to F5's L1 separability.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

from hids.bench.provenance import RunSpec, order_by_cost
from hids.bench.runner import compact_results
from hids.config import Config
from hids.features.build import FEATURE_INPUT, build_features
from hids.features.store import SequenceStore, load_store, window_ts
from hids.features.windows import load_windows, window_codes
from hids.lineage import store_dir, windows_file
from hids.paths import Paths
from hids.report.ranks import best_config, best_run, top_k_models

_L2_KEY = ["dataset", "model", "feature_set", "window_size", "seed"]

L1_FILE = Path("leakage") / "l1.parquet"

_L1_SCHEMA = {"feature_set": pl.String, "window_size": pl.Int64, "fold": pl.Int64,
              "balanced_accuracy": pl.Float64, "roc_auc": pl.Float64}

L3_FILE = Path("leakage") / "l3.parquet"
L3_SUMMARY_FILE = Path("leakage") / "l3_summary.parquet"

_L3_SCHEMA = {"model": pl.String, "modality": pl.String, "feature_set": pl.String,
              "window_size": pl.Int64, "held_out_session": pl.String,
              "n_windows": pl.Int64, "fpr": pl.Float64}

L4_FILE = Path("leakage") / "l4.parquet"

_L4_SCHEMA = {"model": pl.String, "modality": pl.String, "best_f5_pr_auc": pl.Float64,
              "best_f5_window": pl.Int64, "best_other_pr_auc": pl.Float64,
              "best_other_feature_set": pl.String, "delta": pl.Float64,
              "f5_l1_roc_auc": pl.Float64}


def l2_table(runs: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """One row per ok E3 run with its control ROC-AUC and the leak flag: true when
    the score exceeds the absolute bound, comes within the margin of the real
    ROC-AUC, or cannot be verified (control failed, or E3 ROC-AUC unknown)."""
    e3 = runs.filter((pl.col("experiment") == "E3") & (pl.col("status") == "ok"))
    e3c = (runs.filter((pl.col("experiment") == "E3C") & (pl.col("status") == "ok"))
           .select(_L2_KEY + [pl.col("roc_auc").alias("host_leak_score")]))
    m = e3.drop("host_leak_score", "leak_flag").join(e3c, on=_L2_KEY, how="left")
    flagged = ((pl.col("host_leak_score") > cfg.leak_flag_abs)
               | (pl.col("host_leak_score") >= pl.col("roc_auc") - cfg.leak_flag_margin))
    return m.select(
        pl.col("run_id"), pl.col("model"), pl.col("feature_set"), pl.col("window_size"),
        pl.col("roc_auc"), pl.col("host_leak_score"),
        pl.when(pl.col("host_leak_score").is_null() | pl.col("roc_auc").is_null())
        .then(pl.lit(True, dtype=pl.Boolean)).otherwise(flagged).alias("leak_flag"))


def l1_fold_scores(windows: pl.DataFrame, store: SequenceStore, fs: str, w: int,
                   cfg: Config) -> pl.DataFrame:
    """L1 (SPEC section 9.2): balanced accuracy and ROC-AUC of a logistic regression
    predicting the source of normal windows (local = 1, LID-DS = 0), under
    GroupKFold by trace_id with features fitted on the training fold only. One row
    per fold; roc_auc is null when the fold's test windows hold a single class."""
    df = windows.filter((pl.col("role") == "normal")
                        & pl.col("source").is_in(["local", "lidds"]))
    y = (df["source"] == "local").to_numpy()
    kind = FEATURE_INPUT[fs]

    def raw(d: pl.DataFrame) -> list:
        return window_ts(store, d) if kind == "ts" else window_codes(store, d)

    rows = []
    split = GroupKFold(n_splits=cfg.l1_folds).split(df, y, df["trace_id"].to_numpy())
    for fold, (tr, te) in enumerate(split):
        Xtr, _, Xte, _ = build_features(fs, w, raw(df[tr]), raw(df[te]), raw(df[te]),
                                        top_k=cfg.ngram_top_k)
        scaler = MaxAbsScaler() if sp.issparse(Xtr) else StandardScaler()
        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)
        clf = LogisticRegression(class_weight="balanced", max_iter=1000,
                                 random_state=cfg.seed).fit(Xtr, y[tr])
        yte = y[te]
        rows.append({
            "feature_set": fs, "window_size": w, "fold": fold,
            "balanced_accuracy": float(balanced_accuracy_score(yte, clf.predict(Xte))),
            "roc_auc": (float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
                        if (yte == 1).any() and (yte == 0).any() else None)})
    return pl.DataFrame(rows, schema=_L1_SCHEMA)


def l1_table(paths: Paths, cfg: Config, window_sizes: list[int],
             feature_sets: tuple[str, ...] = ("F1", "F2", "F3", "F5")) -> pl.DataFrame:
    """Fold rows of l1_fold_scores over the E3 window files plus one mean row per
    (feature_set, window_size); mean rows carry fold = null while fold rows are
    numbered 0..n-1. F5 is skipped (not an error) when the store has no timestamps."""
    store = load_store(store_dir(paths, "E3", "e3"))
    has_ts = any(s.ts is not None for s in store.seqs.values())
    parts = []
    for w in window_sizes:
        windows = load_windows(paths, "E3", w)
        for fs in feature_sets:
            if fs == "F5" and not has_ts:
                continue
            parts.append(l1_fold_scores(windows, store, fs, w, cfg))
    folds = pl.concat(parts, how="vertical")
    means = (folds.group_by("feature_set", "window_size")
             .agg(pl.col("balanced_accuracy").mean(), pl.col("roc_auc").mean())
             .with_columns(pl.lit(None, dtype=pl.Int64).alias("fold"))
             .select(list(_L1_SCHEMA)).sort("feature_set", "window_size"))
    return pl.concat([folds, means], how="vertical")


def l3_runs(e3_runs: pl.DataFrame, datasets: list[str], k: int, seed: int,
            registry: dict) -> list[RunSpec]:
    """L3 (SPEC section 9.2): the per-modality top-k models from E3, rerun once per
    dataset at that model's best E3 configuration; models without an ok E3 run
    (hence no best configuration) are skipped."""
    runs: list[RunSpec] = []
    top = top_k_models(e3_runs, ["E3"], k)
    for model in top["tabular"] + top["sequence"]:
        best = best_config(e3_runs, "E3", model)
        if best is None:
            continue
        fs, w = best
        m = registry[model]
        runs += [RunSpec("L3", ds, model, fs, w, seed, m.paradigm, m.modality)
                 for ds in datasets]
    return order_by_cost(runs, registry)


def l3_table(paths: Paths) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One row per ok L3 run with the FPR at the run's tau_fpr over the held-out
    session's test windows (from the saved per-run scores plus the L3 window file),
    plus one summary row per model with the max and median FPR."""
    runs = (compact_results(paths)
            .filter((pl.col("experiment") == "L3") & (pl.col("status") == "ok")))
    rows = []
    for r in runs.iter_rows(named=True):
        windows = load_windows(paths, "L3", r["window_size"], dataset=r["dataset"])
        test = windows.filter((pl.col("split") == "test")
                              & (pl.col("source") == "local"))
        scores = pl.read_parquet(paths.results / "scores" / f"{r['run_id']}.parquet")
        flagged = (test.join(scores, on="window_id")
                   .filter(pl.col("score") >= r["thr_fpr"]).height)
        rows.append({
            "model": r["model"], "modality": r["modality"],
            "feature_set": r["feature_set"], "window_size": r["window_size"],
            "held_out_session": r["dataset"].removeprefix("l3_"),
            "n_windows": test.height,
            "fpr": flagged / test.height if test.height else None})
    per_run = pl.DataFrame(rows, schema=_L3_SCHEMA).sort(
        "model", "feature_set", "window_size", "held_out_session")
    summary = (per_run.group_by("model", "modality")
               .agg(fpr_max=pl.col("fpr").max(), fpr_median=pl.col("fpr").median())
               .sort("model"))
    return per_run, summary


def l4_table(runs: pl.DataFrame, l1: pl.DataFrame | None) -> pl.DataFrame:
    """One row per E3 model with an ok F5 run: the best F5 PR-AUC against the best
    F1-F4 PR-AUC (null when the model has no ok F1-F4 run), plus F5's L1 host
    separability (the mean row's ROC-AUC) at the best F5 window size."""
    rows = []
    e3 = runs.filter(pl.col("experiment") == "E3")
    for (model, modality), g in e3.group_by("model", "modality"):
        best_f5 = best_run(g.filter(pl.col("feature_set") == "F5"))
        if best_f5 is None:
            continue
        best_other = best_run(g.filter(pl.col("feature_set") != "F5"))
        sep = None
        if l1 is not None:
            mean = l1.filter((pl.col("feature_set") == "F5")
                             & (pl.col("window_size") == best_f5["window_size"])
                             & pl.col("fold").is_null())
            if not mean.is_empty():
                sep = mean["roc_auc"][0]
        rows.append({
            "model": model, "modality": modality,
            "best_f5_pr_auc": best_f5["pr_auc"],
            "best_f5_window": best_f5["window_size"],
            "best_other_pr_auc": None if best_other is None else best_other["pr_auc"],
            "best_other_feature_set": (None if best_other is None
                                       else best_other["feature_set"]),
            "delta": (None if best_other is None
                      else best_f5["pr_auc"] - best_other["pr_auc"]),
            "f5_l1_roc_auc": sep})
    return pl.DataFrame(rows, schema=_L4_SCHEMA).sort("model")
