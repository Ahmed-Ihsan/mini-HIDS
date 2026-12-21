"""Falco's JSON alerts, as posted by its HTTP output."""
from __future__ import annotations

import json

from hids.live.events import FalcoAlert, ParseError, clip, parse_time


def parse_message(body: bytes) -> FalcoAlert:
    try:
        message = json.loads(body)
        fields = message.get("output_fields") or {}
        container = fields.get("container.id")
        if not container or container == "host":
            container, name = None, ""
        else:
            name = clip(fields.get("container.name"))
        return FalcoAlert(container, clip(message["rule"]), clip(message.get("priority")),
                          clip(message.get("output")), parse_time(message["time"]), name)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise ParseError(f"bad Falco message: {e!r}") from e
