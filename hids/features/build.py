"""Feature-set registry. build_features fits on X_train ONLY (SPEC 13.5)."""
from __future__ import annotations

from typing import Callable

from sklearn.base import TransformerMixin

from hids.features.ngram import NgramVectorizer, TfidfNgram
from hids.features.sequence import SequenceEncoder
from hids.features.tabular import FreqVectorizer
from hids.features.timing import TimingFeatures

# factory(window_size, ngram_top_k) -> unfitted transformer
FEATURE_SETS: dict[str, Callable[[int, int], TransformerMixin]] = {
    "F1": lambda w, k: FreqVectorizer(),
    "F2": lambda w, k: NgramVectorizer(k),
    "F3": lambda w, k: TfidfNgram(k),
    "F4": lambda w, k: SequenceEncoder(w),
    "F5": lambda w, k: TimingFeatures(),
}

FEATURE_INPUT: dict[str, str] = {
    "F1": "codes", "F2": "codes", "F3": "codes", "F4": "codes", "F5": "ts",
}


def build_features(fs: str, w: int, X_train, X_val, X_test, top_k: int = 2000):
    t = FEATURE_SETS[fs](w, top_k)
    Xtr = t.fit(X_train).transform(X_train)
    return Xtr, t.transform(X_val), t.transform(X_test), t
