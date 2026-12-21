"""New alerts to Falcosidekick, in Falco's JSON format, without ever blocking the watcher."""
from __future__ import annotations

import http.client
import json
import queue
import threading
import time
import urllib.request

from hids.live.alerts import Alert

_PRIORITY = {"info": "Informational", "warning": "Warning"}
_ATTEMPTS = 4


class Notifier:
    def __init__(self, url: str | None, retry_delay: float = 1.0, queue_size: int = 1000):
        self.dropped = 0
        self._url = url
        self._retry_delay = retry_delay
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._worker = threading.Thread(target=self._run, daemon=True) if url else None
        if self._worker:
            self._worker.start()

    def send(self, alert: Alert) -> None:
        if not self._url:
            return
        try:
            self._queue.put_nowait(_falco_json(alert))
        except queue.Full:
            self.dropped += 1

    def close(self, timeout: float = 10) -> None:
        """Send what is queued, then stop."""
        if self._worker:
            self._queue.put(None)
            self._worker.join(timeout)

    def _run(self) -> None:
        while (body := self._queue.get()) is not None:
            if not self._post(body):
                self.dropped += 1

    def _post(self, body: bytes) -> bool:
        for attempt in range(_ATTEMPTS):
            request = urllib.request.Request(self._url, body,
                                             {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=5):
                    return True
            except (OSError, http.client.HTTPException):
                if attempt < _ATTEMPTS - 1:
                    time.sleep(self._retry_delay * 2 ** attempt)
        return False


def _falco_json(alert: Alert) -> bytes:
    name = alert.container.name
    return json.dumps({
        "rule": alert.reason,
        "priority": _PRIORITY.get(alert.severity.lower(), alert.severity.title()),
        "output": f"{name}: {alert.reason} | {alert.evidence}",
        "time": alert.last_seen.isoformat(),
        "source": "minihids",
        "output_fields": {"container.name": name, "minihids.source": alert.source,
                          "minihids.alert_id": alert.id},
    }).encode()
