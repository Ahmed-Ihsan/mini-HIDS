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

# These run on attacker-controlled text, so none may backtrack: a name is scanned once
# for a keyword, then consumed possessively.
_KEYED = r"(?=[\w-]*?(?:password|passwd|pwd|token|secret|api[_-]?key))[\w-]++"
_NAME = r"(?<![\w-])" + _KEYED
_VALUE = r"""(?:"[^"]*"|'[^']*'|[^\s"']+)"""
_SECRETS = [re.compile(p, re.I) for p in (
    r"(authorization:\s*(?:bearer|basic|token)\s+)" + _VALUE,
    r"(://[^/\s:@]+:)[^\s/@]+(?=@)",                  # user:password@host
    rf"({_NAME}=){_VALUE}",
    rf"((?<![\w/-])--?{_KEYED}\s+){_VALUE}",           # --token x
    rf"({_NAME}:[ \t]+){_VALUE}",                      # X-Api-Key: x
)]
_MYSQL = re.compile(r"\b(?:mysql|mariadb)", re.I)
_MYSQL_PASSWORD = re.compile(r"(\s-p)[^\s]+")            # mysql -pSECRET


@dataclass(frozen=True)
class ProfileKey:
    kind: str
    parts: tuple[str, ...]


def visible(text: str) -> str:
    """Names, paths and command lines are chosen by whoever runs in the container: show control
    and direction-changing characters instead of obeying them."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def profile_key(e: Event) -> ProfileKey:
    if e.kind == "exec":
        # `docker exec` records runc or the shim as the parent, seemingly at random
        return ProfileKey("exec", (e.binary, "<runtime>" if e.runtime_parent else e.parent))
    if e.kind == "connect":
        return ProfileKey("connect", (e.binary, _network(e.ip), str(e.port)))
    if e.kind == "listen":
        return ProfileKey("listen", (e.binary, e.proto, str(e.port)))
    return ProfileKey("write", (e.binary, generalize_dir(e.path)))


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
    patterns = [*_SECRETS, _MYSQL_PASSWORD] if _MYSQL.search(text) else _SECRETS
    for pattern in patterns:
        text = pattern.sub(r"\1***", text)
    return text
