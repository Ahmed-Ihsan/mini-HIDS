"""Top-level fake executors for the scheduler tests (spawn imports them by
qualified name, so they cannot live inside a test function). Behaviour that
varies per test is parameterised through environment variables."""
from __future__ import annotations

import os
import signal
import time
from datetime import datetime, timezone

from hids.bench.runner import _row


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ok(spec, ctx):
    return _row(spec, ctx, "ok", _now()), None


def ok(spec, ctx):
    return _ok(spec, ctx)


def sleep_forever(spec, ctx):
    time.sleep(600)


def raise_error(spec, ctx):
    if os.environ.get("FAKE_RAISE_MODEL") not in (None, spec.model):
        return _ok(spec, ctx)
    raise RuntimeError("fake executor failed")


def segfault(spec, ctx):
    os.kill(os.getpid(), signal.SIGSEGV)


def self_sigkill(spec, ctx):
    os.kill(os.getpid(), signal.SIGKILL)


def record_interval(spec, ctx):
    """Sleep FAKE_HOLD_S seconds, then append `model start end` to FAKE_RECORD_FILE."""
    hold = float(os.environ.get("FAKE_HOLD_S", "1"))
    start = time.time()
    time.sleep(hold)
    with open(os.environ["FAKE_RECORD_FILE"], "a") as f:
        f.write(f"{spec.model} {start:.6f} {time.time():.6f}\n")
    return _ok(spec, ctx)


ok.needs_context = False
sleep_forever.needs_context = False
raise_error.needs_context = False
segfault.needs_context = False
self_sigkill.needs_context = False
record_interval.needs_context = False
