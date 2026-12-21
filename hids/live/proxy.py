"""The only holder of the Docker socket in the packaged install.

The socket is root on the host, and an inspect shows every environment variable a container
was given, passwords included. This answers one question and nothing else: a container's
name, image ID, and whether it is one of our own."""
from __future__ import annotations

import http.client
import json
import os
import re
import socketserver
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from hids.live.identity import OWN_LABEL, _UnixConnection

_INSPECT = re.compile(r"/containers/[0-9a-f]{12,64}/json")


def make_proxy(listen_path: str,
               docker_socket: str) -> socketserver.ThreadingUnixStreamServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, fmt, *args):
            pass

        def address_string(self):  # a unix peer has no address
            return "unix"

        def do_GET(self):  # noqa: N802 (http.server API)
            if not _INSPECT.fullmatch(self.path):
                return self._answer(404)
            connection = _UnixConnection(docker_socket)
            try:
                connection.request("GET", self.path)
                response = connection.getresponse()
                if response.status != 200:
                    return self._answer(404 if response.status == 404 else 502)
                found = json.load(response)
                labels = (found.get("Config") or {}).get("Labels") or {}
                body = {"Name": found["Name"], "Image": found["Image"], "Config": {"Labels": {
                    name: value for name, value in labels.items() if name == OWN_LABEL}}}
            except (OSError, http.client.HTTPException, ValueError, KeyError):
                return self._answer(502)  # not "gone": the watcher must hear that we failed
            finally:
                connection.close()
            self._answer(200, json.dumps(body).encode())

        def _answer(self, status: int, body: bytes = b"") -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    Path(listen_path).unlink(missing_ok=True)
    server = socketserver.ThreadingUnixStreamServer(listen_path, Handler)
    server.daemon_threads = True
    os.chmod(listen_path, 0o666)  # the private volume it sits in is the boundary
    return server
