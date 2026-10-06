"""Lineage sidecars: which traces/splits a split or window file was derived from."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hids.paths import Paths


def sha256_file(p: Path) -> str | None:
    p = Path(p)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def splits_file(paths: Paths, experiment: str) -> Path:
    return paths.splits / f"{experiment}.parquet"


def splits_lineage_file(paths: Paths, experiment: str) -> Path:
    return paths.splits / f"{experiment}.lineage.json"


def windows_file(paths: Paths, experiment: str, w: int) -> Path:
    return paths.windows / experiment / f"w={w}.parquet"


def windows_lineage_file(paths: Paths, experiment: str, w: int) -> Path:
    return paths.windows / experiment / f"w={w}.lineage.json"


def caps_file(paths: Paths, experiment: str, w: int) -> Path:
    return paths.windows / experiment / f"w={w}.caps.parquet"


def store_dir(paths: Paths, experiment: str, dataset: str) -> Path:
    return paths.processed / "stores" / experiment / dataset.replace("/", "__")


def write_lineage(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, sort_keys=True))


def read_lineage(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def splits_stale(paths: Paths, experiment: str) -> bool:
    """True when the split was not derived from the current traces.parquet."""
    lin = read_lineage(splits_lineage_file(paths, experiment))
    return lin is None or lin.get("traces_hash") != sha256_file(paths.traces_file)


def stale_windows(paths: Paths, experiment: str, w: int) -> bool:
    """True when the window file was not derived from the current traces, split file and
    per-dataset stores (store content hashes differ or a store is missing)."""
    lin = read_lineage(windows_lineage_file(paths, experiment, w))
    if (lin is None
            or lin.get("traces_hash") != sha256_file(paths.traces_file)
            or lin.get("splits_hash") != sha256_file(splits_file(paths, experiment))):
        return True
    for dataset, h in (lin.get("store_hashes") or {}).items():
        meta = read_lineage(store_dir(paths, experiment, dataset) / "meta.json")
        if meta is None or meta.get("content_hash") != h:
            return True
    return False
