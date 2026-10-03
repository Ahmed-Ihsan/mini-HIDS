"""Filesystem layout for data, results and reports."""
from __future__ import annotations

from pathlib import Path


class Paths:
    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def raw(self) -> Path: return self.data / "raw"
    @property
    def processed(self) -> Path: return self.data / "processed"
    @property
    def events(self) -> Path: return self.processed / "events"
    @property
    def traces_file(self) -> Path: return self.processed / "traces.parquet"
    @property
    def ingest_stats_file(self) -> Path: return self.processed / "ingest_stats.parquet"
    @property
    def sources_file(self) -> Path: return self.processed / "sources.parquet"
    @property
    def splits(self) -> Path: return self.processed / "splits"
    @property
    def windows(self) -> Path: return self.processed / "windows"
    @property
    def cache(self) -> Path: return self.data / "cache"
    @property
    def results(self) -> Path: return self.root / "results"
    @property
    def reports(self) -> Path: return self.root / "reports"

    def ensure(self) -> None:
        for d in (self.raw, self.events, self.splits, self.windows, self.cache,
                  self.results, self.reports):
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
            d.chmod(0o700)
        for d in (self.data, self.processed):
            d.chmod(0o700)
