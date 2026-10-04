"""Unsupervised tabular catalog: 36 PyOD ModelSpec entries (SPEC section 8.3)."""
from __future__ import annotations

from hids.config import Config
from hids.models.spec import ModelSpec

_DENSE_INPUTS = frozenset({"F1", "F5"})
_TABULAR_INPUTS = frozenset({"F1", "F2", "F3", "F5"})

_LSCP_NEIGHBORS = (15, 20, 25, 35)


def _cuda_kwargs(batch_size: int | None) -> dict:
    kw: dict = {"device": "cuda"}
    if batch_size is not None:
        kw["batch_size"] = batch_size
    return kw


def _knn(method, seed):
    from pyod.models.knn import KNN
    return KNN(method=method, n_jobs=1)


def _lof(seed):
    from pyod.models.lof import LOF
    return LOF(n_jobs=1)


def _cblof(seed):
    from pyod.models.cblof import CBLOF
    return CBLOF(n_jobs=1, random_state=seed)


def _lunar(seed):
    from pyod.models.lunar import LUNAR
    return LUNAR(n_jobs=1, random_state=seed)


def _inne(seed):
    from pyod.models.inne import INNE
    return INNE(random_state=seed)


def _cof(seed):
    from pyod.models.cof import COF
    return COF()


def _sod(seed):
    from pyod.models.sod import SOD
    return SOD(n_jobs=1)


def _abod(seed):
    from pyod.models.abod import ABOD
    return ABOD(method="fast", n_jobs=1)


def _copod(seed):
    from pyod.models.copod import COPOD
    return COPOD(n_jobs=1)


def _hbos(seed):
    from pyod.models.hbos import HBOS
    return HBOS()


def _qmcd(seed):
    from pyod.models.qmcd import QMCD
    return QMCD()


def _sampling(seed):
    from pyod.models.sampling import Sampling
    return Sampling(random_state=seed)


def _mcd(seed):
    from pyod.models.mcd import MCD
    return MCD(random_state=seed)


def _kde(seed):
    from pyod.models.kde import KDE
    return KDE()


def _sos(seed):
    from pyod.models.sos import SOS
    return SOS()


def _pca(seed):
    from pyod.models.pca import PCA
    return PCA(random_state=seed)


def _kpca(seed):
    from pyod.models.kpca import KPCA
    return KPCA(n_jobs=1, random_state=seed)


def _ocsvm(seed):
    from pyod.models.ocsvm import OCSVM
    return OCSVM()


def _lmdd(seed):
    from pyod.models.lmdd import LMDD
    return LMDD(random_state=seed)


def _loda(seed):
    from pyod.models.loda import LODA
    return LODA(random_state=seed)


def _feature_bagging(seed):
    from pyod.models.feature_bagging import FeatureBagging
    return FeatureBagging(n_jobs=1, random_state=seed)


def _suod(seed):
    from pyod.models.suod import SUOD
    return SUOD(n_jobs=1)


class _DeepSVDD:
    """DeepSVDD resolves n_features from the training matrix at fit time."""

    def __init__(self, seed: int, batch_size: int | None):
        import inspect

        from pyod.models.deep_svdd import DeepSVDD
        self.seed = seed
        # effective batch size known before fit, so an OOM during fit can be retried at half
        self.batch_size = (batch_size if batch_size is not None else
                           inspect.signature(DeepSVDD.__init__).parameters["batch_size"].default)
        self._model = None

    def fit(self, X, y=None):
        from pyod.models.deep_svdd import DeepSVDD
        self._model = DeepSVDD(n_features=X.shape[1], random_state=self.seed,
                               batch_size=self.batch_size)
        self._model.fit(X)
        return self

    def decision_function(self, X):
        return self._model.decision_function(X)


def _lscp(seed):
    from pyod.models.lof import LOF
    from pyod.models.lscp import LSCP
    return LSCP([LOF(n_neighbors=k) for k in _LSCP_NEIGHBORS], random_state=seed)


def _iforest(seed):
    from pyod.models.iforest import IForest
    return IForest(random_state=seed)


def _ecod(seed):
    from pyod.models.ecod import ECOD
    return ECOD()


def _gmm5(seed):
    from pyod.models.gmm import GMM
    return GMM(n_components=5, random_state=seed)  # deliberate non-default (library default: 1)


def _dif(seed, batch_size=None):
    from pyod.models.dif import DIF
    return DIF(random_state=seed, **_cuda_kwargs(batch_size))


def _autoencoder(seed, batch_size=None):
    from pyod.models.auto_encoder import AutoEncoder
    return AutoEncoder(random_state=seed, **_cuda_kwargs(batch_size))


def _vae(seed, batch_size=None):
    from pyod.models.vae import VAE
    return VAE(random_state=seed, **_cuda_kwargs(batch_size))


def _deepsvdd(seed, batch_size=None):
    return _DeepSVDD(seed, batch_size)


def _alad(seed, batch_size=None):
    from pyod.models.alad import ALAD
    return ALAD(**_cuda_kwargs(batch_size))


def _anogan(seed, batch_size=None):
    from pyod.models.anogan import AnoGAN
    return AnoGAN(**_cuda_kwargs(batch_size))


def _so_gaal(seed, batch_size=None):
    from pyod.models.so_gaal import SO_GAAL
    return SO_GAAL()


def _mo_gaal(seed, batch_size=None):
    from pyod.models.mo_gaal import MO_GAAL
    return MO_GAAL()


def _spec(name, family, factory, *, cost="fast", inputs=_DENSE_INPUTS, needs_scaling=False,
          needs_pca=False, device="cpu", train_cap=None) -> ModelSpec:
    return ModelSpec(name=name, family=family, paradigm="unsupervised", modality="tabular",
                     inputs=frozenset(inputs), dense_only=True, needs_scaling=needs_scaling,
                     needs_pca=needs_pca, supports_class_weight=False,
                     device=device, cost=cost, train_cap=train_cap, factory=factory)


def unsupervised_specs(cfg: Config) -> list[ModelSpec]:
    slow = cfg.slow_train_cap
    return [
        _spec("pyod_knn", "proximity",
              lambda seed: _knn("largest", seed), needs_scaling=True, inputs=_TABULAR_INPUTS,
              cost="medium"),
        _spec("pyod_avgknn", "proximity",
              lambda seed: _knn("mean", seed), needs_scaling=True, inputs=_TABULAR_INPUTS,
              cost="medium"),
        _spec("pyod_medknn", "proximity",
              lambda seed: _knn("median", seed), needs_scaling=True, inputs=_TABULAR_INPUTS,
              cost="medium"),
        _spec("pyod_lof", "proximity", _lof,
              needs_scaling=True, inputs=_TABULAR_INPUTS, cost="medium"),
        _spec("pyod_cblof", "proximity", _cblof,
              needs_scaling=True, inputs=_TABULAR_INPUTS, cost="medium"),
        _spec("pyod_lunar", "proximity", _lunar,
              needs_scaling=True, inputs=_TABULAR_INPUTS, cost="medium"),
        _spec("pyod_inne", "proximity", _inne,
              needs_scaling=True, inputs=_TABULAR_INPUTS),
        _spec("pyod_cof", "proximity", _cof,
              needs_scaling=True, inputs=_TABULAR_INPUTS, cost="slow", train_cap=slow),
        _spec("pyod_sod", "proximity", _sod,
              needs_scaling=True, inputs=_TABULAR_INPUTS, cost="slow", train_cap=slow),
        _spec("pyod_abod", "proximity", _abod,
              needs_scaling=True, inputs=_TABULAR_INPUTS, cost="slow", train_cap=slow),
        _spec("pyod_ecod", "probabilistic", _ecod),
        _spec("pyod_copod", "probabilistic", _copod),
        _spec("pyod_hbos", "probabilistic", _hbos),
        _spec("pyod_gmm5", "probabilistic", _gmm5),
        _spec("pyod_qmcd", "probabilistic", _qmcd),
        _spec("pyod_sampling", "probabilistic", _sampling, needs_scaling=True),
        _spec("pyod_mcd", "probabilistic", _mcd, needs_scaling=True, needs_pca=True),
        _spec("pyod_kde", "probabilistic", _kde, needs_scaling=True, cost="slow", train_cap=slow),
        _spec("pyod_sos", "probabilistic", _sos, needs_scaling=True, cost="slow", train_cap=slow),
        _spec("pyod_pca", "linear", _pca),
        _spec("pyod_kpca", "linear", _kpca, needs_scaling=True, cost="slow", train_cap=slow),
        _spec("pyod_ocsvm", "linear", _ocsvm, needs_scaling=True, cost="slow", train_cap=slow),
        _spec("pyod_lmdd", "linear", _lmdd, needs_scaling=True, cost="slow", train_cap=slow),
        _spec("pyod_iforest", "ensemble_od", _iforest),
        _spec("pyod_loda", "ensemble_od", _loda),
        _spec("pyod_feature_bagging", "ensemble_od", _feature_bagging, cost="medium"),
        _spec("pyod_suod", "ensemble_od", _suod, cost="medium"),
        _spec("pyod_lscp", "ensemble_od", _lscp, cost="medium"),
        _spec("pyod_dif", "ensemble_od", _dif, device="gpu", cost="medium"),
        _spec("pyod_autoencoder", "deep_od", _autoencoder, device="gpu", cost="medium"),
        _spec("pyod_vae", "deep_od", _vae, device="gpu", cost="medium"),
        _spec("pyod_deepsvdd", "deep_od", _deepsvdd, device="gpu", cost="medium"),
        _spec("pyod_alad", "deep_od", _alad, device="gpu", cost="medium"),
        _spec("pyod_anogan", "deep_od", _anogan, device="gpu", cost="slow", train_cap=slow),
        _spec("pyod_so_gaal", "deep_od", _so_gaal, device="gpu", cost="slow", train_cap=slow),
        _spec("pyod_mo_gaal", "deep_od", _mo_gaal, device="gpu", cost="slow", train_cap=slow),
    ]
