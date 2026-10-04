"""Walking-skeleton model registry (6 models; Plan 2 grows it to 82)."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from hids.config import Config, load_config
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
    specs = [
        ModelSpec(name="sk_logreg_l2", family="linear", paradigm="supervised",
                  inputs=frozenset({"F1", "F2", "F3", "F5"}), needs_scaling=True,
                  supports_class_weight=True, cost="fast",
                  factory=lambda seed: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
                  **tab),
        ModelSpec(name="sk_random_forest", family="ensemble", paradigm="supervised",
                  inputs=frozenset({"F1", "F2", "F3", "F5"}), needs_scaling=False,
                  supports_class_weight=True, cost="medium",
                  factory=lambda seed: RandomForestClassifier(
                      n_estimators=100, class_weight="balanced", n_jobs=1, random_state=seed),
                  **tab),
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
