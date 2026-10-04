"""Training-row cap sampling and sparse-to-dense conversion (SPEC section 7.2).

Both helpers run on the run's training rows only, before any feature fitting;
val/test rows are never touched and the sample depends only on the frame, cap and seed.
"""
from __future__ import annotations

import hashlib

import numpy as np
import polars as pl
import scipy.sparse as sp


def _cap_hash(window_ids: list[str]) -> str:
    joined = "\n".join(sorted(window_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _stratified_counts(labels: np.ndarray, cap: int) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Group row indices by label and allocate the cap: floor(cap * n_label / n) per
    label, remainder round-robin to the largest classes, then at least 1 row for every
    present label (taken from the largest class)."""
    by_label: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(int(lab), []).append(i)
    sizes = {lab: len(ix) for lab, ix in by_label.items()}
    alloc = {lab: cap * sizes[lab] // len(labels) for lab in by_label}
    remainder = cap - sum(alloc.values())
    by_size = sorted(by_label, key=lambda lab: (-sizes[lab], lab))
    while remainder > 0:
        for lab in by_size:
            if remainder == 0:
                break
            alloc[lab] += 1
            remainder -= 1
    for lab in sorted(by_label):
        if alloc[lab] == 0:
            donor = next(d for d in by_size if d != lab)
            alloc[lab] += 1
            alloc[donor] -= 1
    return by_label, alloc


def apply_train_cap(fit: pl.DataFrame, cap: int | None, seed: int,
                    stratify: bool) -> tuple[pl.DataFrame, str | None]:
    """Sample `cap` of `fit`'s rows (seeded, label-stratified for supervised runs).

    Returns `(fit, None)` when no cap applies; otherwise the sampled rows keep their
    original order and the second value is a hash over the sampled window_ids."""
    if cap is None or fit.height <= cap:
        return fit, None
    rng = np.random.default_rng(seed)
    if not stratify:
        picked = sorted(int(i) for i in rng.choice(fit.height, size=cap, replace=False))
        out = fit[picked]
        return out, _cap_hash(out["window_id"].to_list())
    labels = fit["label"].to_numpy()
    by_label, alloc = _stratified_counts(labels, cap)
    picked: list[int] = []
    for lab in sorted(by_label):
        rows = by_label[lab]
        k = alloc[lab]
        if k >= len(rows):
            picked.extend(rows)
        else:
            picked.extend(int(i) for i in rng.choice(rows, size=k, replace=False))
    picked.sort()
    out = fit[picked]
    return out, _cap_hash(out["window_id"].to_list())


def densify(mats: list, limit: int) -> list | None:
    """Convert sparse matrices to dense arrays unless rows x features exceeds `limit`."""
    if not any(sp.issparse(m) for m in mats):
        return mats
    rows = sum(m.shape[0] for m in mats)
    if rows * mats[0].shape[1] > limit:
        return None
    return [m.toarray() for m in mats]
