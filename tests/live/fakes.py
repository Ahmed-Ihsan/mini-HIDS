"""Small real servers standing in for Docker and for a notification receiver."""
import json
import socketserver
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class FakeDocker:
    """The one Docker API call used, on a unix socket."""

    def __init__(self, containers: dict):
        self.containers, self.requests = containers, []
        self._dir = tempfile.TemporaryDirectory()   # unix socket paths must be short
        self.path = str(Path(self._dir.name) / "docker.sock")
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def address_string(self):
                return "unix"

            def do_GET(self):  # noqa: N802
                fake.requests.append(self.path)
                found = fake.containers.get(self.path.split("/")[-2])
                body = json.dumps(found or {"message": "no such container"}).encode()
                self.send_response(200 if found else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = socketserver.ThreadingUnixStreamServer(self.path, Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._dir.cleanup()


class Receiver:
    def __init__(self, status=200, delay=0.0):
        self.bodies = []
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):  # noqa: N802
                time.sleep(delay)
                body = self.rfile.read(int(self.headers["Content-Length"]))
                receiver.bodies.append(json.loads(body))
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/"

    def close(self):
        self._server.shutdown()
        self._server.server_close()
