import json
import stat
import tempfile
import threading
from pathlib import Path

import pytest

from hids.live.identity import Container, DockerResolver, _UnixConnection
from hids.live.proxy import make_proxy

from tests.live.fakes import FakeDocker

ID = "abc123abc123"


@pytest.fixture
def docker():
    fake = FakeDocker({ID: {
        "Name": "/web", "Image": "sha256:1", "State": {"Running": True},
        "Config": {"Env": ["DB_PASSWORD=hunter2"], "Cmd": ["serve"],
                   "Labels": {"owner": "bob", "io.minihids.component": "core"}}}})
    yield fake
    fake.close()


@pytest.fixture
def proxy(docker):
    with tempfile.TemporaryDirectory() as directory:       # unix socket paths are short
        path = str(Path(directory) / "proxy.sock")
        server = make_proxy(path, docker.path)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield path
        server.shutdown()
        server.server_close()


def ask(path, url, method="GET"):
    connection = _UnixConnection(path)
    connection.request(method, url)
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response.status, body


def test_only_name_image_and_own_label(proxy):
    status, body = ask(proxy, f"/containers/{ID}/json")
    assert status == 200
    assert json.loads(body) == {"Name": "/web", "Image": "sha256:1",
                                "Config": {"Labels": {"io.minihids.component": "core"}}}


@pytest.mark.parametrize("url", [
    "/containers/json", f"/containers/{ID}/logs", "/info", "/", "/containers/web/json",
    f"/containers/{ID}/json/../x", f"/containers/{ID}/json?size=1"])
def test_everything_else_is_404(proxy, docker, url):
    assert ask(proxy, url)[0] == 404
    assert docker.requests == []


@pytest.mark.parametrize("method", ["POST", "DELETE", "PUT", "HEAD"])
def test_other_methods_refused(proxy, docker, method):
    assert ask(proxy, f"/containers/{ID}/json", method)[0] >= 400
    assert docker.requests == []


def test_gone_container_is_404(proxy):
    assert ask(proxy, "/containers/ffffffffffff/json")[0] == 404


def test_docker_down_is_not_gone(proxy, docker):
    docker.close()
    resolver = DockerResolver(proxy)
    assert resolver.resolve(ID) is None
    assert resolver.problem.startswith("cannot reach Docker")


def test_resolver_through_proxy(proxy):
    found = DockerResolver(proxy).resolve(ID)
    assert found == Container("web", "sha256:1") and found.ignored


def test_socket_is_reachable_by_the_unprivileged_core(proxy):
    assert stat.S_IMODE(Path(proxy).stat().st_mode) == 0o666


def test_stale_socket_replaced(docker):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "proxy.sock"
        path.write_text("left over from before a restart")
        make_proxy(str(path), docker.path).server_close()


def test_label_baked_into_the_image_does_not_exempt_it(docker, proxy):
    docker.containers["sha256:1"] = {"Config": {"Labels": {"io.minihids.component": "x"}}}
    assert not DockerResolver(proxy).resolve(ID).ignored
    assert not DockerResolver(docker.path).resolve(ID).ignored     # asked directly, too


def test_image_without_the_label_keeps_it(docker, proxy):
    docker.containers["sha256:1"] = {"Config": {"Labels": {"maintainer": "x"}}}
    assert DockerResolver(proxy).resolve(ID).ignored
    assert DockerResolver(docker.path).resolve(ID).ignored
