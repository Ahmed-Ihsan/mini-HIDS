"""Supervised tabular catalog: 34 ModelSpec entries (SPEC section 8.2)."""
from __future__ import annotations

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.linear_model import (
    LogisticRegression,
    Perceptron,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC, NuSVC, SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from hids.config import Config
from hids.models.spec import ModelSpec

_TABULAR_INPUTS = frozenset({"F1", "F2", "F3", "F5"})


def _bagging_dt(seed):
    return BaggingClassifier(DecisionTreeClassifier(random_state=seed), n_jobs=1, random_state=seed)


def _stacking(seed):
    return StackingClassifier(
        [("lr", LogisticRegression(max_iter=1000, n_jobs=1, random_state=seed)),
         ("rf", RandomForestClassifier(n_jobs=1, random_state=seed)),
         ("hgb", HistGradientBoostingClassifier(random_state=seed))],
        final_estimator=LogisticRegression(max_iter=1000, n_jobs=1, random_state=seed),
        n_jobs=1)


def _xgb(seed):
    from xgboost import XGBClassifier
    return XGBClassifier(n_jobs=1, random_state=seed)


def _lgbm(seed):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_jobs=1, verbose=-1, class_weight="balanced", random_state=seed)


def _cat(seed):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(thread_count=1, verbose=0, auto_class_weights="Balanced",
                              allow_writing_files=False, random_state=seed)


def _spec(name, family, factory, *, cost="fast", inputs=_TABULAR_INPUTS, dense_only=False,
          needs_scaling=False, needs_pca=False, supports_class_weight=False,
          train_cap=None) -> ModelSpec:
    return ModelSpec(name=name, family=family, paradigm="supervised", modality="tabular",
                     inputs=frozenset(inputs), dense_only=dense_only, needs_scaling=needs_scaling,
                     needs_pca=needs_pca, supports_class_weight=supports_class_weight,
                     device="cpu", cost=cost, train_cap=train_cap, factory=factory)


def supervised_specs(cfg: Config) -> list[ModelSpec]:
    slow = cfg.slow_train_cap
    return [
        _spec("sk_logreg_l2", "linear",
              lambda seed: LogisticRegression(max_iter=1000, n_jobs=1, class_weight="balanced",
                                              random_state=seed),
              needs_scaling=True, supports_class_weight=True),
        _spec("sk_logreg_l1", "linear",
              lambda seed: LogisticRegression(penalty="l1", solver="saga", max_iter=1000, n_jobs=1,
                                              class_weight="balanced", random_state=seed),
              needs_scaling=True, supports_class_weight=True),
        _spec("sk_ridge", "linear",
              lambda seed: RidgeClassifier(class_weight="balanced", random_state=seed),
              needs_scaling=True, supports_class_weight=True),
        _spec("sk_sgd_hinge", "linear",
              lambda seed: SGDClassifier(loss="hinge", n_jobs=1, class_weight="balanced",
                                         random_state=seed),
              needs_scaling=True, supports_class_weight=True),
        _spec("sk_sgd_modhuber", "linear",
              lambda seed: SGDClassifier(loss="modified_huber", n_jobs=1, class_weight="balanced",
                                         random_state=seed),
              needs_scaling=True, supports_class_weight=True),
        _spec("sk_perceptron", "linear",
              lambda seed: Perceptron(n_jobs=1, class_weight="balanced", random_state=seed),
              needs_scaling=True, supports_class_weight=True),
        _spec("sk_linear_svc", "linear",
              lambda seed: LinearSVC(class_weight="balanced", random_state=seed),
              needs_scaling=True, supports_class_weight=True),
        _spec("sk_lda", "linear", lambda seed: LinearDiscriminantAnalysis(),
              dense_only=True, needs_scaling=True),
        _spec("sk_qda", "linear", lambda seed: QuadraticDiscriminantAnalysis(),
              dense_only=True, needs_scaling=True, needs_pca=True),
        _spec("sk_gaussian_nb", "naive_bayes", lambda seed: GaussianNB(),
              inputs=frozenset({"F1", "F5"}), dense_only=True),
        _spec("sk_multinomial_nb", "naive_bayes", lambda seed: MultinomialNB(),
              inputs=frozenset({"F1", "F2", "F3"})),
        _spec("sk_complement_nb", "naive_bayes", lambda seed: ComplementNB(),
              inputs=frozenset({"F1", "F2", "F3"})),
        _spec("sk_bernoulli_nb", "naive_bayes", lambda seed: BernoulliNB(),
              inputs=frozenset({"F1", "F2", "F3"})),
        _spec("sk_knn5", "neighbors",
              lambda seed: KNeighborsClassifier(n_neighbors=5, n_jobs=1),
              needs_scaling=True, cost="slow", train_cap=slow),
        _spec("sk_knn15_dist", "neighbors",
              lambda seed: KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=1),
              needs_scaling=True, cost="slow", train_cap=slow),
        _spec("sk_nearest_centroid", "neighbors",
              lambda seed: NearestCentroid(),
              needs_scaling=True),
        _spec("sk_svc_rbf", "kernel",
              lambda seed: SVC(kernel="rbf", class_weight="balanced", random_state=seed),
              needs_scaling=True, supports_class_weight=True, cost="slow", train_cap=slow),
        _spec("sk_svc_poly", "kernel",
              lambda seed: SVC(kernel="poly", class_weight="balanced", random_state=seed),
              needs_scaling=True, supports_class_weight=True, cost="slow", train_cap=slow),
        _spec("sk_nusvc", "kernel",
              lambda seed: NuSVC(class_weight="balanced", random_state=seed),
              needs_scaling=True, supports_class_weight=True, cost="slow", train_cap=slow),
        _spec("sk_gaussian_process", "kernel",
              lambda seed: GaussianProcessClassifier(n_jobs=1, random_state=seed),
              dense_only=True, needs_scaling=True, cost="slow", train_cap=cfg.gp_train_cap),
        _spec("sk_decision_tree", "tree",
              lambda seed: DecisionTreeClassifier(class_weight="balanced", random_state=seed),
              supports_class_weight=True),
        _spec("sk_extra_tree", "tree",
              lambda seed: ExtraTreeClassifier(class_weight="balanced", random_state=seed),
              supports_class_weight=True),
        _spec("sk_random_forest", "ensemble",
              lambda seed: RandomForestClassifier(n_jobs=1, class_weight="balanced", random_state=seed),
              supports_class_weight=True, cost="medium"),
        _spec("sk_extra_trees", "ensemble",
              lambda seed: ExtraTreesClassifier(n_jobs=1, class_weight="balanced", random_state=seed),
              supports_class_weight=True, cost="medium"),
        _spec("sk_adaboost", "ensemble",
              lambda seed: AdaBoostClassifier(random_state=seed),
              cost="medium"),
        _spec("sk_gradient_boosting", "ensemble",
              lambda seed: GradientBoostingClassifier(random_state=seed),
              cost="medium"),
        _spec("sk_hist_gb", "ensemble",
              lambda seed: HistGradientBoostingClassifier(class_weight="balanced", random_state=seed),
              dense_only=True, supports_class_weight=True, cost="medium"),
        _spec("sk_bagging_dt", "ensemble", _bagging_dt, cost="medium"),
        _spec("sk_stacking", "ensemble", _stacking, dense_only=True, cost="medium"),
        _spec("xgb_classifier", "boosting", _xgb, cost="medium"),
        _spec("lgbm_classifier", "boosting", _lgbm, supports_class_weight=True, cost="medium"),
        _spec("cat_classifier", "boosting", _cat,
              dense_only=True, supports_class_weight=True, cost="medium"),
        _spec("sk_mlp_small", "neural",
              lambda seed: MLPClassifier(hidden_layer_sizes=(64,), random_state=seed),
              needs_scaling=True, cost="medium"),
        _spec("sk_mlp_large", "neural",
              lambda seed: MLPClassifier(hidden_layer_sizes=(256, 128), random_state=seed),
              needs_scaling=True, cost="medium"),
    ]
