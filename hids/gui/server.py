"""Local, read-only HTTP server for the results dashboard.

Binds to loopback only and checks the Host header, so another web page in the
browser cannot read the (private) results through a DNS-rebinding trick."""
from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

from hids.gui.state import build_state, read_log
from hids.paths import Paths

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": ("default-src 'self'; img-src 'self' data:; "
                                "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"),
}


def _static(name: str) -> bytes:
    return resources.files("hids.gui").joinpath("static", name).read_bytes()


def make_server(paths: Paths, host: str = "127.0.0.1", port: int = 8731) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in _HEADERS.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj, allow_nan=False).encode(),
                       "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            port = self.server.server_address[1]
            return self.headers.get("Host", "") in {
                f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

        def do_GET(self):  # noqa: N802 (http.server API)
            if not self._host_ok():
                self._send(HTTPStatus.FORBIDDEN, b"forbidden host", "text/plain")
                return
            path = self.path.split("?", 1)[0]
            if path in STATIC:
                name, ctype = STATIC[path]
                self._send(HTTPStatus.OK, _static(name), ctype)
            elif path == "/api/state":
                try:
                    self._json(HTTPStatus.OK, build_state(paths))
                except Exception as e:  # surfaced in the page, not a dropped connection
                    self._json(HTTPStatus.INTERNAL_SERVER_ERROR,
                               {"error": f"{type(e).__name__}: {e}"})
            elif path.startswith("/api/log/"):
                log = read_log(paths, path.removeprefix("/api/log/"))
                if log is None:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "no log for this run"})
                else:
                    self._json(HTTPStatus.OK, {"log": log})
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    return ThreadingHTTPServer((host, port), Handler)
