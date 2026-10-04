import numpy as np
import pytest

from hids.models.deep import NextCallDetector, SeqClassifier

ARCHS = ["cnn1d", "lstm", "gru", "bilstm", "tcn", "transformer"]


def _fit_classifier(arch, seed=0, n_epochs=1):
    rng = np.random.default_rng(1)
    X = rng.integers(2, 10, (20, 30)).astype(np.int32)
    y = np.r_[np.zeros(15), np.ones(5)].astype(np.int64)
    m = SeqClassifier(arch, n_epochs=n_epochs, batch_size=8, lr=1e-3, embed_dim=8, hidden=8,
                      seed=seed, device="cpu")
    return m.fit(X, y)


@pytest.mark.parametrize("arch", ARCHS)
def test_scores_ignore_padding(arch):                        # Review Focus 4
    m = _fit_classifier(arch)
    w = np.array([2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5], np.int32)
    a = m.score(np.pad(w, (0, 18))[None])                    # W=30
    b = m.score(np.pad(w, (0, 88))[None])                    # W=100
    assert a.shape == (1,) and a.dtype == np.float64
    assert a[0] == pytest.approx(b[0], abs=1e-5)


def test_deeplog_learns_cycle():
    rng = np.random.default_rng(2)
    starts = rng.integers(2, 10, 40)
    rows = [((np.arange(s, s + 30) - 2) % 8 + 2).astype(np.int32) for s in starts]
    X = np.vstack(rows)
    m = NextCallDetector("lstm", top_g=2, n_epochs=40, batch_size=8, lr=0.01, embed_dim=8,
                         hidden=8, seed=0, device="cpu")
    m.fit(X)
    in_cycle = np.array([[2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]], np.int32)
    shuffled = np.random.default_rng(0).permutation(in_cycle[0])[None].astype(np.int32)
    s_in, s_out = m.score(in_cycle), m.score(shuffled)
    assert s_in[0] < 0.2 and s_out[0] > 0.5


@pytest.mark.parametrize("arch", ARCHS)
def test_seed_reproducible_cpu(arch):
    a = _fit_classifier(arch, seed=7, n_epochs=2)
    b = _fit_classifier(arch, seed=7, n_epochs=2)
    w = np.tile(np.arange(2, 10, dtype=np.int32), (3, 4))
    np.testing.assert_allclose(a.score(w), b.score(w), rtol=0, atol=0)
