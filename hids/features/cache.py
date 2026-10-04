"""Feature cache (ADR-0014): fitted transformers and their train/val/test
matrices, keyed by code version and data hashes, guarded by a file lock."""
from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import os
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import sparse

Matrix = Any  # np.ndarray (dense) or scipy.sparse.csr_matrix (sparse)


@dataclass(frozen=True)
class CacheKey:
    """Every input that changes the training rows and their features."""
    code_version: str
    experiment: str
    dataset: str
    splits_hash: str
    windows_hash: str
    window_size: int
    feature_set: str
    paradigm: str
    cap_hash: str = "none"

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(dataclasses.asdict(self), sort_keys=True).encode()).hexdigest()


class FeatureCache:
    """One entry directory per CacheKey under root; concurrent requests for the
    same key are serialized with an exclusive flock on root/<digest>.lock."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def get_or_build(self, key: CacheKey,
                     build: Callable[[], tuple[Matrix, Matrix, Matrix, Any]]
                     ) -> tuple[Matrix, Matrix, Matrix, bool]:
        """Return (X_train, X_val, X_test, built); built is True when `build` ran.
        The fitted transformer is stored in the entry but not returned."""
        self.root.mkdir(parents=True, exist_ok=True)
        entry = self.root / key.digest()
        fd = os.open(self.root / f"{key.digest()}.lock",
                     os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if entry.exists():
                return *self._load_matrices(entry), False
            Xtr, Xva, Xte, transformer = build()
            self._write_entry(key, entry, Xtr, Xva, Xte, transformer)
            return Xtr, Xva, Xte, True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def clean_tmp(self) -> int:
        """Remove *.tmp dirs left by killed workers; returns how many."""
        return sum(self._remove(p) for p in sorted(self.root.glob("*.tmp")))

    def prune(self, code_version: str) -> int:
        """Delete entries whose meta.json code_version differs; returns how many."""
        removed = 0
        for p in sorted(self.root.iterdir()):
            if not p.is_dir() or p.suffix == ".tmp":
                continue
            try:
                meta = json.loads((p / "meta.json").read_text())
            except (OSError, json.JSONDecodeError):
                meta = {}
            if meta.get("code_version") != code_version:
                removed += self._remove(p)
        return removed

    def _write_entry(self, key: CacheKey, entry: Path,
                     Xtr: Matrix, Xva: Matrix, Xte: Matrix, transformer: Any) -> None:
        tmp = self.root / f"{key.digest()}.tmp"
        self._remove(tmp)
        tmp.mkdir(parents=True)
        for name, X in (("X_train", Xtr), ("X_val", Xva), ("X_test", Xte)):
            if sparse.issparse(X):
                sparse.save_npz(tmp / f"{name}.npz", X.tocsr())
            else:
                np.save(tmp / f"{name}.npy", np.asarray(X))
        with (tmp / "transformer.pkl").open("wb") as f:
            pickle.dump(transformer, f)
        (tmp / "meta.json").write_text(json.dumps(dataclasses.asdict(key), sort_keys=True))
        os.replace(tmp, entry)

    def _load_matrices(self, entry: Path) -> tuple[Matrix, Matrix, Matrix]:
        mats = []
        for name in ("X_train", "X_val", "X_test"):
            npz = entry / f"{name}.npz"
            mats.append(sparse.load_npz(npz).tocsr() if npz.exists()
                        else np.load(entry / f"{name}.npy"))
        return mats[0], mats[1], mats[2]

    @staticmethod
    def _remove(p: Path) -> int:
        if not p.exists():
            return 0
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        return 1
