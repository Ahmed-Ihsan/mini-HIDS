"""Shared fixtures for the feature-layer tests."""
import numpy as np
import pytest

from hids.features.store import Seq, SequenceStore


def _seq(n, ts=True):
    return Seq(event_idx=np.arange(n, dtype=np.int64),
               codes=(np.arange(n) % 4).astype(np.int32),
               labels=np.zeros(n, dtype=np.int8),
               ts=np.arange(n, dtype=np.int64) * 100 if ts else None)


def _meta(src, sess):
    return {"source": src, "scenario": "sc", "session_id": sess, "attack_type": None,
            "label_source": "dataset_trace"}


@pytest.fixture
def small_store():
    """Three traces, one of them (T2) without timestamps."""
    return SequenceStore(
        codebook=["a", "b", "c", "d"],
        seqs={("T1", 1): _seq(10), ("T2", -1): _seq(6, ts=False), ("T3", 1): _seq(4)},
        trace_meta={"T1": _meta("lidds", "T1"), "T2": _meta("adfa", "T2"),
                    "T3": _meta("lidds", "T3")})
