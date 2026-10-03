import numpy as np
import pytest

from hids.models.sequence_baselines import Stide


def test_stide_fraction():
    st = Stide(2).fit(np.array([[1,2,3,4]], np.int32))
    assert st.score(np.array([[1,2,4,4]], np.int32)).tolist() == [pytest.approx(2/3)]
    assert st.score(np.array([[1,2,3,0]], np.int32)).tolist() == [0.0]   # PAD k-grams ignored


def test_stide_short_and_all_pad():
    st = Stide(3).fit(np.array([[1,2,3,4]], np.int32))
    assert st.score(np.array([[1,2]], np.int32)).tolist() == [0.0]
    assert st.score(np.array([[0,0,0,0]], np.int32)).tolist() == [0.0]
