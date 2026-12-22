"""Which container an event came from.

Sensors report an ID; a profile needs the name and image, which only Docker knows. The
Docker socket is root-equivalent: the packaged install must put a read-only proxy in front."""
from __future__ import annotations

import http.client
import json
import re
import socket
import time
from dataclasses import dataclass, field

OWN_LABEL = "io.minihids.component"  # set on every service we install
_ID = re.compile(r"[0-9a-f]{12,64}")
_RECREATE_PREFIX = re.compile(r"^[0-9a-f]{12}_")  # Compose renames while replacing
_RETRY_GONE_S = 60
_RETRY_ERROR_S = 5


@dataclass(frozen=True)
class Container:
    name: str
    image_id: str
    ignored: bool = field(default=False, compare=False)  # one of our own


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
        self._retry_at: dict[str, float] = {}
        self.problem: str | None = None  # set while Docker cannot be asked at all

    def resolve(self, container_id: str) -> Container | None:
        if not _ID.fullmatch(container_id):
            return None
        if container_id in self._found:
            return self._found[container_id]
        now = self._clock()
        if now < self._retry_at.get(container_id, now):
            return None
        try:
            container = self._inspect(container_id)
            self.problem = None
        except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
            self.problem = f"cannot reach Docker: {type(e).__name__}"
            self._retry_at[container_id] = now + _RETRY_ERROR_S
            return None
        if container is None:
            self._retry_at[container_id] = now + _RETRY_GONE_S
        else:
            self._found[container_id] = container
        return container

    def _inspect(self, container_id: str) -> Container | None:
        """`None` if there is no such container; raises if Docker cannot answer."""
        data = self._get(f"/containers/{container_id}/json")
        if data is None:
            return None
        name = _RECREATE_PREFIX.sub("", data["Name"].lstrip("/"))
        own = has_own_label(data)
        if own:  # a container inherits its image's labels: one baked in exempts nothing
            image = self._get(f"/images/{data['Image']}/json")
            own = image is None or not has_own_label(image)  # the proxy has no /images
        return Container(name, data["Image"], ignored=own)

    def _get(self, path: str) -> dict | None:
        connection = _UnixConnection(self._socket_path)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            if response.status == 404:
                return None
            if response.status != 200:
                raise http.client.HTTPException(f"status {response.status}")
            return json.load(response)
        finally:
            connection.close()


def has_own_label(inspected: dict) -> bool:
    """Of a container's or an image's inspect."""
    return OWN_LABEL in ((inspected.get("Config") or {}).get("Labels") or {})
