"""Model registry assembled from the per-paradigm catalogs (SPEC section 8)."""
from __future__ import annotations

from hids.config import Config, load_config
from hids.models.catalog_supervised import supervised_specs
from hids.models.sequence_baselines import Stide
from hids.models.spec import ModelSpec


def _iforest(seed):
    from pyod.models.iforest import IForest
    return IForest(random_state=seed)


def _ecod(seed):
    from pyod.models.ecod import ECOD
    return ECOD()


def _gmm5(seed):
    from pyod.models.gmm import GMM
    return GMM(n_components=5, random_state=seed)  # deliberate non-default (library default: 1)


def get_registry(cfg: Config) -> dict[str, ModelSpec]:
    tab = dict(modality="tabular", dense_only=False, needs_pca=False, device="cpu", train_cap=None)
    specs = supervised_specs(cfg) + [
        ModelSpec(name="pyod_iforest", family="ensemble_od", paradigm="unsupervised",
                  inputs=frozenset({"F1", "F5"}), needs_scaling=False,
                  supports_class_weight=False, cost="fast", factory=_iforest,
                  **{**tab, "dense_only": True}),
        ModelSpec(name="pyod_ecod", family="probabilistic", paradigm="unsupervised",
                  inputs=frozenset({"F1", "F5"}), needs_scaling=False,
                  supports_class_weight=False, cost="fast", factory=_ecod,
                  **{**tab, "dense_only": True}),
        ModelSpec(name="pyod_gmm5", family="probabilistic", paradigm="unsupervised",
                  inputs=frozenset({"F1", "F5"}), needs_scaling=False,
                  supports_class_weight=False, cost="fast", factory=_gmm5,
                  **{**tab, "dense_only": True}),
        ModelSpec(name="seq_stide", family="hids_sequence", paradigm="unsupervised",
                  modality="sequence", inputs=frozenset({"F4"}), dense_only=False,
                  needs_scaling=False, needs_pca=False, supports_class_weight=False,
                  device="cpu", cost="fast", train_cap=None,
                  factory=lambda seed: Stide(cfg.stide_k)),
    ]
    return {s.name: s for s in specs}


REGISTRY = get_registry(load_config())
