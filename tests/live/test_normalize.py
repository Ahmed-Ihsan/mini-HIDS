import time
from datetime import datetime, timezone

import pytest

from hids.live.events import Event
from hids.live.normalize import ProfileKey, generalize_dir, mask_secrets, profile_key

T = datetime(2026, 12, 22, tzinfo=timezone.utc)


def event(kind, **over):
    return Event(kind, "abc123", over.pop("binary", "/usr/bin/x"), T, **over)


@pytest.mark.parametrize("path,want", [
    ("/tmp/probe", "/tmp"),
    ("/var/run/1234/x", "/var/run/*"),
    ("/c/550e8400-e29b-41d4-a716-446655440000/f", "/c/*"),
    ("/c/deadbeef01/f", "/c/*"),
    ("/usr/share/cafe/f", "/usr/share/cafe"),
    ("/var/lib/deadbeef/f", "/var/lib/deadbeef"),   # hex letters only: a word, not an id
    ("/f", "/"),
])
def test_generalize_dir(path, want):
    assert generalize_dir(path) == want


def test_exec_key():
    assert profile_key(event("exec", parent="/bin/sh")) == ProfileKey(
        "exec", ("/usr/bin/x", "/bin/sh"))


@pytest.mark.parametrize("parent", ["/usr/bin/runc", "/usr/bin/containerd-shim-runc-v2"])
def test_runtime_parents_are_one(parent):
    key = profile_key(event("exec", parent=parent, runtime_parent=True))
    assert key.parts[1] == "<runtime>"


def test_parent_merely_named_like_the_runtime_is_kept():
    assert profile_key(event("exec", parent="/tmp/runc")).parts[1] == "/tmp/runc"


@pytest.mark.parametrize("ip,network", [
    ("203.0.113.77", "203.0.113.0/24"),
    ("2001:db8:1:2::9", "2001:db8:1:2::/64"),
    ("::ffff:10.0.0.5", "10.0.0.0/24"),
    ("not-an-ip", "not-an-ip"),
])
def test_connect_key(ip, network):
    assert profile_key(event("connect", ip=ip, port=443)).parts == ("/usr/bin/x", network, "443")


def test_listen_and_write_keys():
    assert profile_key(event("listen", proto="tcp", port=80)).parts == ("/usr/bin/x", "tcp", "80")
    assert profile_key(event("write", path="/tmp/123/f")).parts == ("/usr/bin/x", "/tmp/*")


@pytest.mark.parametrize("raw", [
    "--password=hunter2", "--token hunter2", "API_KEY=hunter2", 'DB_PASSWORD="hunter2 x"',
    "https://bob:hunter2@host/x", "Authorization: Bearer hunter2", "X-Api-Key: hunter2",
    "mysql -u root -phunter2 db",
])
def test_masked(raw):
    masked = mask_secrets(raw)
    assert "hunter2" not in masked and "***" in masked


@pytest.mark.parametrize("raw", ["cat /etc/passwd /etc/group", "mkdir -p /tmp/x",
                                 "-s -o /dev/null https://example.com:8080/a@b"])
def test_ordinary_text_untouched(raw):
    assert mask_secrets(raw) == raw


@pytest.mark.parametrize("text", [
    "a" * 4096, "-" * 4096, "token" * 800, "--" + "token" * 800, "mysql " * 680,
    "mysql-" * 680, "://a:" * 800, "password:" * 450, "authorization:" * 290,
])
def test_masking_attacker_text_is_fast(text):
    started = time.perf_counter()
    mask_secrets(text)
    assert time.perf_counter() - started < 0.1
