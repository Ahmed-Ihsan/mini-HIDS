import pytest

from hids.live.identity import Container, DockerResolver

from tests.live.fakes import FakeDocker

ID = "abc123abc123"


@pytest.fixture
def docker():
    fake = FakeDocker({ID: {"Name": "/web", "Image": "sha256:1"}})
    yield fake
    fake.close()


def test_resolve_and_cache(docker):
    resolver = DockerResolver(docker.path)
    assert resolver.resolve(ID) == resolver.resolve(ID) == Container("web", "sha256:1")
    assert docker.requests == [f"/containers/{ID}/json"]


def test_compose_recreate_prefix_dropped(docker):
    docker.containers[ID]["Name"] = "/f7cf5438c07d_web"
    assert DockerResolver(docker.path).resolve(ID).name == "web"


def test_gone_container_retried_after_a_minute(docker):
    clock = [0.0]
    resolver = DockerResolver(docker.path, clock=lambda: clock[0])
    assert resolver.resolve("ffffffffffff") is None
    docker.containers["ffffffffffff"] = {"Name": "/late", "Image": "sha256:2"}
    clock[0] = 59
    assert resolver.resolve("ffffffffffff") is None
    clock[0] = 61
    assert resolver.resolve("ffffffffffff") == Container("late", "sha256:2")


@pytest.mark.parametrize("bad", ["../x", "", "abc123abc123/json?x", "host"])
def test_bad_id_makes_no_request(docker, bad):
    assert DockerResolver(docker.path).resolve(bad) is None
    assert docker.requests == []


def test_no_docker_socket():
    assert DockerResolver("/nonexistent/docker.sock").resolve(ID) is None
