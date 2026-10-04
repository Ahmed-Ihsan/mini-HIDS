"""Model registry assembled from the per-paradigm catalogs (SPEC section 8)."""
from __future__ import annotations

from hids.config import Config, load_config
from hids.models.catalog_sequence import sequence_specs
from hids.models.catalog_supervised import supervised_specs
from hids.models.catalog_unsupervised import unsupervised_specs
from hids.models.spec import ModelSpec


def get_registry(cfg: Config) -> dict[str, ModelSpec]:
    seq = sequence_specs(cfg)                       # [:6] supervised dl_*, [6:] unsupervised seq_*
    specs = supervised_specs(cfg) + seq[:6] + unsupervised_specs(cfg) + seq[6:]
    return {s.name: s for s in specs}


REGISTRY = get_registry(load_config())
