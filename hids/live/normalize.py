"""From events to profile keys, and secrets out of anything shown to people.

The key rules are the main lever against false alarms: too specific and every run looks
new, too general and an attack hides inside normal behaviour."""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from hids.live.events import Event

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
_HEX = re.compile(r"(?=[a-f]*\d)[0-9a-f]{8,}", re.I)  # with a digit, so not a word

_NAME = r"[\w-]*(?:password|passwd|pwd|token|secret|api[_-]?key)[\w-]*"
_VALUE = r"""(?:"[^"]*"|'[^']*'|[^\s"']+)"""
_SECRETS = [re.compile(p, re.I) for p in (
    r"(authorization:\s*(?:bearer|basic|token)\s+)" + _VALUE,
    r"(://[^/\s:@]+:)[^\s/@]+(?=@)",                  # user:password@host
    rf"({_NAME}=){_VALUE}",
    rf"((?<![\w/])--?{_NAME}\s+){_VALUE}",            # --token x
    rf"({_NAME}:[ \t]+){_VALUE}",                     # X-Api-Key: x
    r"(\b(?:mysql|mariadb)\S*\s[^\n]*?\s-p)[^\s]+",   # mysql -pSECRET
)]


@dataclass(frozen=True)
class ProfileKey:
    kind: str
    parts: tuple[str, ...]


def profile_key(e: Event) -> ProfileKey:
    if e.kind == "exec":
        return ProfileKey("exec", (e.binary, _parent(e.parent)))
    if e.kind == "connect":
        return ProfileKey("connect", (e.binary, _network(e.ip), str(e.port)))
    if e.kind == "listen":
        return ProfileKey("listen", (e.binary, e.proto, str(e.port)))
    return ProfileKey("write", (e.binary, generalize_dir(e.path)))


def _parent(path: str) -> str:
    """`docker exec` records runc or the shim as the parent, seemingly at random."""
    name = PurePosixPath(path).name
    return "<runtime>" if name == "runc" or name.startswith("containerd-shim") else path


def _network(ip: str) -> str:
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    address = getattr(address, "ipv4_mapped", None) or address
    prefix = 24 if address.version == 4 else 64
    return str(ipaddress.ip_network(f"{address}/{prefix}", strict=False))


def generalize_dir(path: str) -> str:
    """The directory of `path`, with generated-looking names replaced by `*`."""
    parts = PurePosixPath(path).parent.parts
    return str(PurePosixPath(*("*" if _generated(p) else p for p in parts))) if parts else "."


def _generated(name: str) -> bool:
    return name.isdigit() or bool(_UUID.fullmatch(name) or _HEX.fullmatch(name))


def mask_secrets(text: str) -> str:
    for pattern in _SECRETS:
        text = pattern.sub(r"\1***", text)
    return text
