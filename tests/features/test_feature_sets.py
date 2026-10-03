import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from hids.features.build import FEATURE_SETS, build_features
from hids.features.sequence import SequenceEncoder
from hids.features.tabular import FreqVectorizer

A = [np.array([1, 1, 2], np.int32), np.array([2, 3], np.int32)]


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


@pytest.mark.parametrize("cls,args", [(FreqVectorizer, ()), (SequenceEncoder, (4,))])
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
    cls = type(FEATURE_SETS[fs](4))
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
