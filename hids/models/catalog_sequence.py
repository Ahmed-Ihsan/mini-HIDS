"""Sequence model catalog: 12 ModelSpec entries (SPEC sections 8.2-8.3)."""
from __future__ import annotations

from hids.config import Config
from hids.models.sequence_baselines import HmmDetector, MarkovChain, Stide, TStide
from hids.models.spec import ModelSpec

_SEQ_INPUTS = frozenset({"F4"})


def _seq_spec(name, family, paradigm, factory, *, device="cpu", cost="fast") -> ModelSpec:
    return ModelSpec(name=name, family=family, paradigm=paradigm, modality="sequence",
                     inputs=_SEQ_INPUTS, dense_only=False, needs_scaling=False, needs_pca=False,
                     supports_class_weight=paradigm == "supervised", device=device, cost=cost,
                     train_cap=None, factory=factory)


def sequence_specs(cfg: Config) -> list[ModelSpec]:
    d = cfg.deep
    epochs, bs, lr = int(d["epochs"]), int(d["batch_size"]), d["lr"]
    embed, hidden = int(d["embed_dim"]), int(d["hidden"])
    max_len = max(cfg.window_sizes)
    top_g = int(cfg.deeplog_top_g)

    def dl_factory(arch):
        def factory(seed, batch_size=None):
            from hids.models.deep import SeqClassifier
            return SeqClassifier(arch, epochs, batch_size or bs, lr, embed, hidden, seed,
                                 device="cuda", max_len=max_len)
        return factory

    def nc_factory(arch):
        def factory(seed, batch_size=None):
            from hids.models.deep import NextCallDetector
            return NextCallDetector(arch, top_g, epochs, batch_size or bs, lr, embed, hidden,
                                    seed, device="cuda", max_len=max_len)
        return factory

    def hmm_factory(seed):
        return HmmDetector(int(cfg.hmm_states), seed)

    return [
        _seq_spec("dl_cnn1d", "neural", "supervised", dl_factory("cnn1d"),
                  device="gpu", cost="medium"),
        _seq_spec("dl_lstm", "neural", "supervised", dl_factory("lstm"),
                  device="gpu", cost="medium"),
        _seq_spec("dl_gru", "neural", "supervised", dl_factory("gru"),
                  device="gpu", cost="medium"),
        _seq_spec("dl_bilstm", "neural", "supervised", dl_factory("bilstm"),
                  device="gpu", cost="medium"),
        _seq_spec("dl_tcn", "neural", "supervised", dl_factory("tcn"),
                  device="gpu", cost="medium"),
        _seq_spec("dl_transformer", "neural", "supervised", dl_factory("transformer"),
                  device="gpu", cost="medium"),
        _seq_spec("seq_stide", "hids_sequence", "unsupervised",
                  lambda seed: Stide(int(cfg.stide_k))),
        _seq_spec("seq_tstide", "hids_sequence", "unsupervised",
                  lambda seed: TStide(int(cfg.stide_k), cfg.tstide_rare_freq)),
        _seq_spec("seq_markov", "hids_sequence", "unsupervised", lambda seed: MarkovChain()),
        _seq_spec("seq_hmm", "hids_sequence", "unsupervised", hmm_factory, cost="medium"),
        _seq_spec("seq_deeplog", "hids_sequence", "unsupervised", nc_factory("lstm"),
                  device="gpu", cost="medium"),
        _seq_spec("seq_transformer_nc", "hids_sequence", "unsupervised", nc_factory("transformer"),
                  device="gpu", cost="medium"),
    ]
