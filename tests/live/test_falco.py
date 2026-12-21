import json
from pathlib import Path

import pytest

from hids.live.events import ParseError
from hids.live.sources.falco import parse_message

FIXTURE = Path(__file__).parent / "fixtures" / "falco.jsonl"


def message(**over):
    body = {"rule": "Terminal shell in container", "priority": "Notice", "output": "shell",
            "time": "2026-12-22T10:00:00.5Z",
            "output_fields": {"container.id": "abc123", "container.name": "web"}}
    body.update(over)
    return json.dumps({k: v for k, v in body.items() if v is not None}).encode()


def test_container_alert():
    a = parse_message(message())
    assert (a.rule, a.priority, a.output, a.container_id, a.container_name) == (
        "Terminal shell in container", "Notice", "shell", "abc123", "web")


@pytest.mark.parametrize("fields", [{"container.id": "host", "container.name": "host"}, {}, None])
def test_host_alert_has_no_container(fields):
    a = parse_message(message(output_fields=fields))
    assert (a.container_id, a.container_name) == (None, "")


@pytest.mark.parametrize("body", [message(rule=None), message(time="yesterday"), b"{no", b"[]",
                                  message(output_fields="x")])
def test_bad_message_raises(body):
    with pytest.raises(ParseError):
        parse_message(body)


def test_long_output_truncated():
    assert len(parse_message(message(output="a" * 10_000)).output) == 4096


def test_real_fixtures_parse():
    alerts = [parse_message(line) for line in FIXTURE.read_bytes().splitlines()]
    assert {a.rule for a in alerts} == {"Terminal shell in container",
                                        "Read sensitive file untrusted"}
    assert all(a.container_id for a in alerts)
