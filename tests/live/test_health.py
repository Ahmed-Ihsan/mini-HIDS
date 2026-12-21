from datetime import timedelta

from hids.live.health import Health

from tests.live.conftest import H, T0

M = timedelta(minutes=1)


def test_silent_sensor_reported():
    health = Health()
    health.seen("tetragon", T0)
    assert health.problems(T0 + 9 * M) == []
    problem, = health.problems(T0 + 11 * M)
    assert "tetragon" in problem
    health.seen("tetragon", T0 + 12 * M)
    assert health.problems(T0 + 12 * M) == []


def test_reported_problem_until_cleared():
    health = Health()
    health.report("falco", "falco health check failed")
    assert health.problems(T0) == ["falco health check failed"]
    health.report("falco", None)
    assert health.problems(T0) == []


def test_lost_events_expire():
    health = Health()
    health.lost("falco", T0)
    assert "falco" in health.problems(T0 + M)[0]
    assert health.problems(T0 + H) == []


def test_counters():
    health = Health()
    health.count("unparsed")
    health.count("unparsed")
    assert health.counters == {"unparsed": 2}
