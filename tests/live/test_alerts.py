import pytest

from hids.live.alerts import Alerts

from tests.live.conftest import B, H, T0, WEB, watching


@pytest.fixture
def alerts(store, profiles):
    return Alerts(store, profiles)


def add(alerts, source="profile", key=B, now=T0, reason="new write: /bin/b /tmp"):
    return alerts.add(source, "warning", WEB, reason, "evidence", now, key=key)


def test_repeat_merges(alerts):
    first, is_new = add(alerts)
    again, repeated_new = add(alerts, now=T0 + H)
    assert (is_new, repeated_new) == (True, False)
    assert (again.id, again.count, again.first_seen, again.last_seen) == (
        first.id, 2, T0, T0 + H)
    assert (again.container, again.key, again.status) == (WEB, B, "open")
    assert [a.id for a in alerts.list()] == [first.id]


def test_normal_on_profile_alert_accepts_key(alerts, profiles):
    watching(profiles)
    assert profiles.observe(WEB, B, T0 + 80 * H) == "new"
    alert, _ = add(alerts)
    alerts.mark(alert.id, "normal")
    assert profiles.observe(WEB, B, T0 + 81 * H) == "known"
    assert alerts.list("open") == []
    assert [a.status for a in alerts.list("normal")] == ["normal"]


def test_normal_on_falco_alert_only_closes(alerts):
    first, _ = add(alerts, source="falco", key=None, reason="shell")
    alerts.mark(first.id, "normal")
    second, is_new = add(alerts, source="falco", key=None, reason="shell")
    assert is_new and second.id != first.id and second.key is None


def test_dangerous_keeps_key_out(alerts, profiles):
    watching(profiles)
    profiles.observe(WEB, B, T0 + 80 * H)
    alert, _ = add(alerts)
    alerts.mark(alert.id, "dangerous")
    assert profiles.observe(WEB, B, T0 + 81 * H) == "new"
    repeat, is_new = add(alerts)
    assert (repeat.id, is_new, repeat.status, repeat.count) == (alert.id, False, "dangerous", 2)


@pytest.mark.parametrize("alert_id,status", [(1, "fine"), (99, "normal")])
def test_bad_mark_raises(alerts, alert_id, status):
    add(alerts)
    with pytest.raises(ValueError):
        alerts.mark(alert_id, status)
