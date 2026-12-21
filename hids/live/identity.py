"""Which container an event came from.

Sensors report an ID; a profile needs the name and image, which only Docker knows. The
Docker socket is root-equivalent: the packaged install must put a read-only proxy in front."""
from __future__ import annotations

import http.client
import json
import re
import socket
import time
from dataclasses import dataclass

_ID = re.compile(r"[0-9a-f]{12,64}")
_RECREATE_PREFIX = re.compile(r"^[0-9a-f]{12}_")  # Compose renames while replacing
_RETRY_S = 60


@dataclass(frozen=True)
class Container:
    name: str
    image_id: str


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str) -> None:
        super().__init__("localhost", timeout=2)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


class DockerResolver:
    def __init__(self, socket_path: str = "/var/run/docker.sock",
                 clock=time.monotonic) -> None:
        self._socket_path = socket_path
        self._clock = clock
        self._found: dict[str, Container] = {}
        self._failed: dict[str, float] = {}

    def resolve(self, container_id: str) -> Container | None:
        if not _ID.fullmatch(container_id):
            return None
        if container_id in self._found:
            return self._found[container_id]
        now = self._clock()
        if now - self._failed.get(container_id, -_RETRY_S) < _RETRY_S:
            return None
        container = self._inspect(container_id)
        if container is None:
            self._failed[container_id] = now
        else:
            self._found[container_id] = container
        return container

    def _inspect(self, container_id: str) -> Container | None:
        connection = _UnixConnection(self._socket_path)
        try:
            connection.request("GET", f"/containers/{container_id}/json")
            response = connection.getresponse()
            if response.status != 200:
                return None
            data = json.load(response)
            name = _RECREATE_PREFIX.sub("", data["Name"].lstrip("/"))
            return Container(name, data["Image"])
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            return None
        finally:
            connection.close()
