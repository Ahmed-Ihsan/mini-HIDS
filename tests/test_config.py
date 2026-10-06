from hids.config import load_config
import pytest


def test_defaults_loaded():
    cfg = load_config()
    assert cfg.seed == 42 and cfg.window_sizes == [100, 250, 500, 1000]
    assert cfg.fpr_quantile == 0.99 and cfg.attack_split == (0.4, 0.2, 0.4)
    assert cfg.local_split == (0.6, 0.2, 0.2)
    assert cfg.timeouts_s == {"fast": 900, "medium": 3600, "slow": 10800}
    assert cfg.drop_warn_pct == 1.0 and cfg.profile == "workstation-default"
    assert cfg.capture_file_mb == 1000 and cfg.ingest_batch_lines == 5_000_000
    assert cfg.top_k_models == 10
    assert cfg.l1_folds == 5
    assert {"switch", "procexit", "signaldeliver"} <= cfg.non_syscall_events


def test_override():
    assert load_config(window_sizes=[100]).window_sizes == [100]


def test_unknown_override():
    with pytest.raises(TypeError):
        load_config(bogus=1)
