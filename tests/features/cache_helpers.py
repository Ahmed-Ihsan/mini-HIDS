"""Top-level helpers for the spawn-based feature-cache tests (spawn must import
them by qualified name, so they cannot live inside a test function)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from hids.features.cache import CacheKey, FeatureCache

KEY_FIELDS = dict(
    code_version="v1", experiment="E2", dataset="adfa", splits_hash="s0",
    windows_hash="w0", window_size=100, feature_set="F1", paradigm="unsupervised",
    cap_hash="none",
)


def make_key(**overrides) -> CacheKey:
    fields = dict(KEY_FIELDS)
    fields.update(overrides)
    return CacheKey(**fields)


def slow_build(marker: str):
    """A build that takes ~1 s and records that it ran."""
    def build():
        time.sleep(1.0)
        Path(marker).open("a").write("built\n")
        return (np.full((2, 2), 7.0, np.float32), np.full((1, 2), 7.0, np.float32),
                np.full((1, 2), 7.0, np.float32), {"v": 1})
    return build


def worker(root: str, key: CacheKey, marker: str, out: str) -> None:
    """get_or_build from a separate process; write a summary of what came back."""
    Xtr, Xva, Xte, built = FeatureCache(Path(root)).get_or_build(key, slow_build(marker))
    h = hashlib.sha256()
    for x in (Xtr, Xva, Xte):
        h.update(np.ascontiguousarray(x).tobytes())
    Path(out).write_text(json.dumps(
        {"built": built, "digest": h.hexdigest(),
         "shapes": [list(x.shape) for x in (Xtr, Xva, Xte)]}))


def hold_lock(root: str, key: CacheKey, started: str) -> None:
    """Acquire the cache lock via get_or_build, then hang until killed."""

    def build():
        Path(started).write_text("1")
        time.sleep(30)
        return np.ones((2, 2)), np.ones((1, 2)), np.ones((1, 2)), None

    FeatureCache(Path(root)).get_or_build(key, build)
