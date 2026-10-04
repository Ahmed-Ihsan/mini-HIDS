import numpy as np
import pytest

from hids.models.sequence_baselines import MarkovChain, HmmDetector, Stide, TStide


def test_stide_fraction():
    st = Stide(2).fit(np.array([[1,2,3,4]], np.int32))
    assert st.score(np.array([[1,2,4,4]], np.int32)).tolist() == [pytest.approx(2/3)]
    assert st.score(np.array([[1,2,3,0]], np.int32)).tolist() == [0.0]   # PAD k-grams ignored


def test_stide_short_and_all_pad():
    st = Stide(3).fit(np.array([[1,2,3,4]], np.int32))
    assert st.score(np.array([[1,2]], np.int32)).tolist() == [0.0]
    assert st.score(np.array([[0,0,0,0]], np.int32)).tolist() == [0.0]


def test_tstide_rare_counts_as_unseen():
    X = np.array([[2,3,2,3,2,3,2,3,4,5]], np.int32)          # (4,5) seen once among 9 2-grams
    assert TStide(2, rare_freq=0.2).fit(X).score(np.array([[4,5,0]], np.int32))[0] == 1.0
    assert TStide(2, rare_freq=0.01).fit(X).score(np.array([[4,5,0]], np.int32))[0] == 0.0


def test_markov_nll_hand_computed():                         # V=4, train [[2,3,2,3]] -> P(3|2) = (2+1)/(2+4)
    m = MarkovChain().fit(np.array([[2,3,2,3]], np.int32))
    assert m.score(np.array([[2,3]], np.int32))[0] == pytest.approx(-np.log(3/6))


def test_markov_unseen_symbol_finite():                      # id 9 above the training max maps to UNK
    m = MarkovChain().fit(np.array([[2,3,2,3,4,2]], np.int32))
    s = m.score(np.array([[2,9,3,0,0]], np.int32))
    assert np.isfinite(s).all() and s[0] > 0.0


def test_hmm_unseen_symbol_finite():
    h = HmmDetector(4, 0).fit(np.tile(np.array([2,3,4,5], np.int32), (20, 5)))
    s = h.score(np.array([[2,3,1,9,0,0]], np.int32)); assert np.isfinite(s).all()


def test_hmm_scores_anomaly_higher():
    train = np.tile(np.array([2, 3, 4, 5], np.int32), (20, 5))
    h = HmmDetector(4, 0).fit(train)
    base = np.array([2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5], np.int32)
    shuffled = np.random.default_rng(0).permutation(base)
    w = np.zeros((2, 12), np.int32)
    w[0], w[1] = base, shuffled
    s = h.score(w)
    assert s[1] > s[0] and np.isfinite(s).all()
