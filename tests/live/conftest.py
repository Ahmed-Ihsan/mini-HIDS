from datetime import datetime, timedelta, timezone

import pytest

from hids.live.identity import Container
from hids.live.normalize import ProfileKey
from hids.live.profile import Profiles
from hids.live.store import Store

T0 = datetime(2026, 12, 22, tzinfo=timezone.utc)
H = timedelta(hours=1)
WEB = Container("web", "sha256:1")
A = ProfileKey("exec", ("/bin/a", "<runtime>"))
B = ProfileKey("write", ("/bin/b", "/tmp"))


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "live.db")


@pytest.fixture
def profiles(store):
    return Profiles(store)


def watching(profiles, *learned):
    """A profile of WEB that knows `learned` and has been approved."""
    for key in learned or (A,):
        profiles.observe(WEB, key, T0)
    profiles.approve(WEB, T0 + 73 * H)
