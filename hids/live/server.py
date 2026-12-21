"""The endpoint Falco posts its alerts to.

The token is in the path because Falco's HTTP output cannot be relied on to add headers."""
from __future__ import annotations

import hmac
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from hids.live.events import ParseError
from hids.live.sources.falco import parse_message

MAX_BODY = 64 * 1024


def make_ingest_server(engine, token: str, host: str = "127.0.0.1",
                       port: int = 8732) -> ThreadingHTTPServer:
    wanted = f"/ingest/falco/{token}".encode()

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, fmt, *args):  # the path holds the token
            pass

        def do_POST(self):  # noqa: N802 (http.server API)
            if not hmac.compare_digest(self.path.encode(), wanted):
                return self._answer(404)
            try:
                length = int(self.headers["Content-Length"])
            except (TypeError, ValueError):
                return self._answer(411)
            if not 0 <= length <= MAX_BODY:
                return self._answer(413)
            try:
                alert = parse_message(self.rfile.read(length))
            except ParseError:
                engine.count("unparsed")
                return self._answer(400)
            engine.handle_falco(alert, datetime.now(timezone.utc))
            self._answer(200)

        def _answer(self, status: int) -> None:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

    return ThreadingHTTPServer((host, port), Handler)
