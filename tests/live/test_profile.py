import pytest

from hids.live.identity import Container
from hids.live.profile import Profiles
from hids.live.store import Store

from tests.live.conftest import A, B, H, T0, WEB, watching


def test_lifecycle(profiles):
    assert profiles.observe(WEB, A, T0) == "learned"
    assert profiles.observe(WEB, A, T0 + H) == "known"
    assert profiles.state(WEB, T0 + 72 * H) == "review"
    assert profiles.observe(WEB, B, T0 + 73 * H) == "pending"
    assert profiles.observe(WEB, B, T0 + 73 * H) == "pending"
    assert profiles.approve(WEB, T0 + 74 * H) == [B]
    assert profiles.state(WEB, T0 + 74 * H) == "watching"
    assert profiles.observe(WEB, B, T0 + 75 * H) == "new"
    profiles.accept(WEB, B)
    assert profiles.observe(WEB, B, T0 + 76 * H) == "known"
    assert profiles.keys(WEB) == [A, B]


def test_approve_while_learning_raises(profiles):
    profiles.observe(WEB, A, T0)
    with pytest.raises(ValueError, match="still learning"):
        profiles.approve(WEB, T0 + H)


def test_approve_unknown_container_raises(profiles):
    with pytest.raises(ValueError, match="no profile"):
        profiles.approve(WEB, T0)


def test_new_image_starts_learning(profiles):
    watching(profiles)
    other = Container("web", "sha256:2")
    assert profiles.observe(other, A, T0 + 80 * H) == "learned"
    assert profiles.list(T0 + 80 * H) == [(WEB, "watching"), (other, "learning")]


def test_survives_restart(tmp_path):
    first = Profiles(Store(tmp_path / "live.db"))
    first.observe(WEB, A, T0)
    again = Profiles(Store(tmp_path / "live.db"))
    assert again.keys(WEB) == [A]
    assert again.observe(WEB, B, T0 + 71 * H) == "learned"
    assert again.state(WEB, T0 + 72 * H) == "review"


def test_removed_key_alerts_again(profiles):
    watching(profiles, A, B)
    profiles.remove(WEB, A)
    assert profiles.keys(WEB) == [B]
    assert profiles.observe(WEB, A, T0 + 80 * H) == "new"
