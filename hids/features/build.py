"""Feature-set registry. build_features fits on X_train ONLY (SPEC 13.5)."""
from __future__ import annotations

from typing import Callable

from sklearn.base import TransformerMixin

from hids.features.sequence import SequenceEncoder
from hids.features.tabular import FreqVectorizer

FEATURE_SETS: dict[str, Callable[[int], TransformerMixin]] = {
    "F1": lambda w: FreqVectorizer(),
    "F4": lambda w: SequenceEncoder(w),
}


def build_features(fs: str, w: int, X_train, X_val, X_test):
    t = FEATURE_SETS[fs](w)
    Xtr = t.fit(X_train).transform(X_train)
    return Xtr, t.transform(X_val), t.transform(X_test), t
