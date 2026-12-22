"""The dashboard's HTTP server.

It is published on the host's loopback only. That is not enough by itself: every other user of
the host and every web page in the browser can reach loopback. So the data and the actions need
a token, the Host header is checked (DNS rebinding), and changes need a same-origin JSON request.
"""
from __future__ import annotations

import hmac
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlsplit

from hids.live.dashboard.state import container, overview
from hids.live.engine import Engine

MAX_BODY = 4 * 1024
_STATIC = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
           "/app.js": ("app.js", "text/javascript")}
_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self'; "
                                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
                                "form-action 'none'"),
}


def make_dashboard_server(engine: Engine, token: str, host: str = "127.0.0.1", port: int = 8733,
                          public_port: int | None = None,
                          learn_hours: float = 72) -> ThreadingHTTPServer:
    wanted = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):  # noqa: N802 (http.server API)
            if not self._host_ok():
                return self._error(403, "forbidden host")
            url = urlsplit(self.path)
            if url.path in _STATIC:
                name, kind = _STATIC[url.path]
                body = resources.files("hids.live.dashboard").joinpath("static", name)
                return self._send(200, body.read_bytes(), kind)
            if not url.path.startswith("/api/"):
                return self._error(404, "not found")
            if not self._token_ok():
                return self._error(401, "token required")
            now = datetime.now(timezone.utc)
            if url.path == "/api/state":
                return self._json(200, overview(engine, now, learn_hours))
            if url.path == "/api/container":
                try:
                    name = parse_qs(url.query).get("name", [""])[0]
                    return self._json(200, container(engine, name, now))
                except ValueError as e:
                    return self._error(404, str(e))
            self._error(404, "not found")

        def do_POST(self):  # noqa: N802 (http.server API)
            if not self._host_ok():
                return self._error(403, "forbidden host")
            if not self._token_ok():
                return self._error(401, "token required")
            origin = self.headers.get("Origin")
            if (self.headers.get("Content-Type") != "application/json"
                    or origin is not None and origin not in self._origins()):
                return self._error(403, "cross-site request")
            action = {"/api/mark": _mark, "/api/approve": _approve,
                      "/api/forget": _forget}.get(self.path)
            if action is None:
                return self._error(404, "not found")
            try:
                length = int(self.headers["Content-Length"])
            except (TypeError, ValueError):
                return self._error(411, "length required")
            if not 0 <= length <= MAX_BODY:
                return self._error(413, "too large")
            try:
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("expected an object")
                result = action(engine, body, datetime.now(timezone.utc))
            except (ValueError, RecursionError) as e:
                return self._error(400, str(e))
            self._json(200, result)

        def _port(self) -> int:
            return public_port or self.server.server_address[1]

        def _hosts(self) -> set[str]:
            return {f"{name}:{self._port()}" for name in ("127.0.0.1", "localhost", "[::1]")}

        def _origins(self) -> set[str]:
            return {f"http://{host}" for host in self._hosts()}

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in self._hosts()

        def _token_ok(self) -> bool:
            given = self.headers.get("Authorization", "").encode("utf-8", "replace")
            return hmac.compare_digest(given, wanted)

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for name, value in _HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value) -> None:
            self._send(status, json.dumps(value).encode(), "application/json")

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

    return ThreadingHTTPServer((host, port), Handler)


def _mark(engine: Engine, body: dict, now: datetime) -> dict:
    ids, status = body.get("ids"), body.get("status")
    if not isinstance(ids, list) or not all(type(i) is int for i in ids):
        raise ValueError("ids must be a list of numbers")
    if status not in ("normal", "dangerous"):
        raise ValueError("status must be normal or dangerous")
    for alert_id in ids:
        engine.alerts.mark(alert_id, status)
    return {"marked": len(ids)}


def _approve(engine: Engine, body: dict, now: datetime) -> dict:
    if body.get("all") is True:
        return {"approved": [name for name, _ in engine.approve_all(now)]}
    name = body.get("name")
    if not isinstance(name, str):
        raise ValueError("give a container name or all")
    engine.approve(name, now)
    return {"approved": [name]}


def _forget(engine: Engine, body: dict, now: datetime) -> dict:
    name, number = body.get("name"), body.get("number")
    if not isinstance(name, str) or type(number) is not int:
        raise ValueError("give a container name and a key number")
    engine.forget(name, number)
    return {"removed": number}
