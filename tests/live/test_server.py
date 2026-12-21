import http.client
import json
import threading

import pytest

from hids.live.server import make_ingest_server


class Recorder:
    def __init__(self):
        self.alerts, self.unparsed = [], 0

    def handle_falco(self, alert, now):
        self.alerts.append(alert)

    def count(self, name):
        self.unparsed += 1


@pytest.fixture
def server():
    engine = Recorder()
    server = make_ingest_server(engine, "s3cret", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield engine, server.server_address[1]
    server.shutdown()
    server.server_close()


def post(port, path, body):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("POST", path, body)
    status = connection.getresponse().status
    connection.close()
    return status


BODY = json.dumps({"rule": "r", "priority": "Notice", "output": "o",
                   "time": "2026-12-22T10:00:00Z", "output_fields": {}})


def test_ingest(server):
    engine, port = server
    assert post(port, "/ingest/falco/s3cret", BODY) == 200
    assert [a.rule for a in engine.alerts] == ["r"]


@pytest.mark.parametrize("path", ["/ingest/falco/wrong", "/ingest/falco/", "/", "/ingest/falco/%C3%A9"])
def test_token_required(server, path):
    engine, port = server
    assert post(port, path, BODY) == 404
    assert engine.alerts == []


def test_too_large(server):
    engine, port = server
    assert post(port, "/ingest/falco/s3cret", "x" * 65 * 1024) == 413


def test_bad_body_counted(server):
    engine, port = server
    assert post(port, "/ingest/falco/s3cret", "{nope") == 400
    assert engine.unparsed == 1


def test_binds_loopback_by_default():
    server = make_ingest_server(Recorder(), "t", port=0)
    assert server.server_address[0] == "127.0.0.1"
    server.server_close()
