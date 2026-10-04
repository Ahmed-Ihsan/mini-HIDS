import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfTransformer

from hids.features.build import FEATURE_INPUT, FEATURE_SETS, build_features
from hids.features.ngram import NgramVectorizer, TfidfNgram
from hids.features.sequence import SequenceEncoder
from hids.features.tabular import FreqVectorizer
from hids.features.timing import TimingFeatures

A = [np.array([1, 1, 2], np.int32), np.array([2, 3], np.int32)]
TR = [np.array([1, 2, 1, 2], np.int32), np.array([1, 2, 3], np.int32),
      np.array([3, 3, 3], np.int32)]


def test_f1_relative_frequency_and_unk():
    v = FreqVectorizer().fit(A)
    assert v.vocab_.tolist() == [1, 2, 3]
    np.testing.assert_allclose(v.transform([np.array([1, 9], np.int32)]), [[0.5, 0, 0, 0.5]])
    np.testing.assert_allclose(v.transform(A).sum(axis=1), 1.0)
    assert v.transform(A).dtype == np.float32


def test_f1_zero_length_window_is_all_zero():
    v = FreqVectorizer().fit(A)
    out = v.transform([np.array([], np.int32)])
    assert out.shape == (1, 4)
    assert np.all(out == 0) and np.isfinite(out).all()


def test_f4_pad_and_unk():
    e = SequenceEncoder(4).fit(A)
    out = e.transform([np.array([2, 9], np.int32)])
    assert out.dtype == np.int32 and out[0, 1] == 1 and out[0, 2:].tolist() == [0, 0] and out[0, 0] >= 2


def test_f4_index_deterministic_ascending():
    e = SequenceEncoder(4).fit([np.array([3, 1], np.int32), np.array([2], np.int32)])
    assert e.index_ == {1: 2, 2: 3, 3: 4}


def test_f4_truncates_long_windows():
    e = SequenceEncoder(3).fit(A)
    long = np.array([1, 2, 3, 1, 1], np.int32)
    full = np.array([1, 2, 3], np.int32)
    out = e.transform([long, full, np.array([1], np.int32)])
    assert out.shape == (3, 3)
    np.testing.assert_array_equal(out[0], out[1])
    assert out[2].tolist()[1:] == [0, 0] and out[2, 0] >= 2


@pytest.mark.parametrize("cls,args", [(FreqVectorizer, ()), (SequenceEncoder, (4,)),
                                      (NgramVectorizer, (2,)), (TfidfNgram, (2,))])
def test_transform_before_fit_raises(cls, args):
    with pytest.raises(NotFittedError):
        cls(*args).transform(A)


@pytest.mark.parametrize("fs", ["F1", "F4"])
def test_train_only_fitting(fs):
    val1, val2 = [np.array([1, 2], np.int32)], [np.array([7, 8, 9], np.int32)]
    a = build_features(fs, 4, A, val1, val1)
    b = build_features(fs, 4, A, val2, val2)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1].shape[1] == b[1].shape[1]


@pytest.mark.parametrize("fs", ["F1", "F4"])
def test_fit_sees_train_only_and_once(fs, monkeypatch):
    calls = []
    cls = type(FEATURE_SETS[fs](4, 2000))
    orig = cls.fit

    def spy(self, X, y=None):
        calls.append([x.copy() for x in X])
        return orig(self, X, y)

    monkeypatch.setattr(cls, "fit", spy)
    val = [np.array([7, 8, 9], np.int32)]
    test = [np.array([5, 6], np.int32)]
    xtr, xva, xte, fitted = build_features(fs, 4, A, val, test)
    assert len(calls) == 1 and len(calls[0]) == len(A)
    for got, want in zip(calls[0], A):
        np.testing.assert_array_equal(got, want)
    assert isinstance(fitted, cls)


@pytest.mark.parametrize("fs", ["F1", "F4"])
def test_mutating_val_test_leaves_state_unchanged(fs):
    train = [x.copy() for x in A]
    val = [np.array([1, 2], np.int32)]
    test = [np.array([3, 3], np.int32)]
    xtr, _, _, fitted = build_features(fs, 4, train, val, test)
    state = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in vars(fitted).items()}
    xtr0 = xtr.copy()
    val[0][:] = 99
    test[0][:] = 98
    xtr2, _, _, fitted2 = build_features(fs, 4, train, val, test)
    np.testing.assert_array_equal(xtr, xtr0)
    np.testing.assert_array_equal(xtr2, xtr0)
    for k, v in state.items():
        np.testing.assert_array_equal(np.asarray(getattr(fitted, k), dtype=object) if isinstance(v, dict) else getattr(fitted, k),
                                      np.asarray(v, dtype=object) if isinstance(v, dict) else v)
        assert str(getattr(fitted2, k)) == str(v)


def test_f2_topk_by_document_frequency():
    tr = [np.array([1, 2, 1, 2]), np.array([1, 2, 3]), np.array([3, 3, 3])]
    v = NgramVectorizer(top_k=2).fit(tr)
    # DF: (1,2)=2 docs, (3,3)=1, (2,1)=1, (2,3)=1, (1,2,1)=1, ... -> top-2 = (1,2) then smallest key among DF=1
    X = v.transform(tr)
    assert sp.isspmatrix_csr(X) and X.dtype == np.float32 and X.shape == (3, 2)
    assert X[0, 0] == 2 and X[0, 1] == 1 and X[1, 0] == 1 and X[2, 0] == 0


def test_f2_train_only():
    train = [x.copy() for x in TR]
    val = [np.array([3, 3], np.int32)]
    test = [np.array([2, 3], np.int32)]
    xtr, _, _, fitted = build_features("F2", 4, train, val, test, top_k=5)
    vocab0 = fitted.vocab_.copy()
    xtr0 = xtr.toarray().copy()
    val[0][:] = 9
    test[0][:] = 8
    xtr2, _, _, fitted2 = build_features("F2", 4, train, val, test, top_k=5)
    np.testing.assert_array_equal(fitted2.vocab_, vocab0)
    np.testing.assert_array_equal(xtr2.toarray(), xtr0)
    np.testing.assert_array_equal(xtr.toarray(), xtr0)


def test_f3_matches_sklearn_tfidf():
    t = TfidfNgram(top_k=5).fit(TR)
    ref = TfidfTransformer(smooth_idf=True, norm="l2").fit_transform(
        NgramVectorizer(top_k=5).fit(TR).transform(TR))
    got = t.transform(TR)
    assert sp.isspmatrix_csr(got) and got.dtype == np.float32
    np.testing.assert_allclose(got.toarray(), ref.toarray(), rtol=1e-5, atol=1e-7)


def test_f3_train_only():
    train = [x.copy() for x in TR]
    val = [np.array([3, 3], np.int32)]
    test = [np.array([1, 2], np.int32)]
    xtr, _, _, fitted = build_features("F3", 4, train, val, test, top_k=5)
    idf0 = np.asarray(fitted.idf_).copy()
    xtr0 = xtr.toarray().copy()
    val[0][:] = 9
    test[0][:] = 8
    xtr2, _, _, fitted2 = build_features("F3", 4, train, val, test, top_k=5)
    np.testing.assert_array_equal(fitted2.idf_, idf0)
    np.testing.assert_array_equal(xtr2.toarray(), xtr0)
    np.testing.assert_array_equal(xtr.toarray(), xtr0)


def test_f3_unseen_row_is_zero():
    t = TfidfNgram(top_k=10).fit([np.array([1, 2, 3, 1, 2, 3])])
    row = t.transform([np.array([7, 8, 9, 7])]).toarray()
    assert np.all(row == 0) and np.isfinite(row).all()


def test_f5_values():
    ts = np.array([0, 1_000_000_000, 3_000_000_000], dtype=np.int64)    # gaps 1 s, 2 s
    f = TimingFeatures().fit([ts]).transform([ts])[0]
    assert f[0] == pytest.approx(np.log1p(1.5e9)) and f[2] == pytest.approx(np.log1p(1e9))
    assert f[7] == pytest.approx(2 / 3.0) and f[8] == pytest.approx(3.0)


def test_f5_zero_duration_is_finite():
    f = TimingFeatures().fit([]).transform([np.full(12, 5, np.int64)])
    assert np.isfinite(f).all() and f[0, 7] == 0.0


def test_feature_input_map():
    assert FEATURE_INPUT == {"F1": "codes", "F2": "codes", "F3": "codes", "F4": "codes",
                             "F5": "ts"}


def test_build_features_passes_top_k():
    val = [TR[0]]
    test = [TR[1]]
    a = build_features("F2", 4, TR, val, test, top_k=2)[0].toarray()
    b = NgramVectorizer(top_k=2).fit(TR).transform(TR).toarray()
    np.testing.assert_array_equal(a, b)
    c = build_features("F3", 4, TR, val, test, top_k=2)[0].toarray()
    d = TfidfNgram(top_k=2).fit(TR).transform(TR).toarray()
    np.testing.assert_array_equal(c, d)
