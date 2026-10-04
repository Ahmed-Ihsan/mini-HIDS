"""Model registry assembled from the per-paradigm catalogs (SPEC section 8)."""
from __future__ import annotations

from hids.config import Config, load_config
from hids.models.catalog_supervised import supervised_specs
from hids.models.catalog_unsupervised import unsupervised_specs
from hids.models.sequence_baselines import Stide
from hids.models.spec import ModelSpec


def get_registry(cfg: Config) -> dict[str, ModelSpec]:
    specs = supervised_specs(cfg) + unsupervised_specs(cfg) + [
        ModelSpec(name="seq_stide", family="hids_sequence", paradigm="unsupervised",
                  modality="sequence", inputs=frozenset({"F4"}), dense_only=False,
                  needs_scaling=False, needs_pca=False, supports_class_weight=False,
                  device="cpu", cost="fast", train_cap=None,
                  factory=lambda seed: Stide(cfg.stide_k)),
    ]
    return {s.name: s for s in specs}


REGISTRY = get_registry(load_config())
