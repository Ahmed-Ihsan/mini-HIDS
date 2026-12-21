"""Keep only the sensor lines that belong to the probe containers.

The raw logs also describe every other process on the host, so nothing else
may leave data/."""
import json
import sys


def container_id(event: dict) -> str:
    if "output_fields" in event:  # Falco
        return event["output_fields"].get("container.id") or ""
    for value in event.values():  # Tetragon: {"process_exec": {"process": ...}}
        if isinstance(value, dict) and "process" in value:
            return value["process"].get("docker") or ""
    return ""


def main(ids: list[str]) -> None:
    for line in sys.stdin:
        try:
            found = container_id(json.loads(line))
        except (ValueError, AttributeError):
            continue
        if len(found) >= 12 and any(full.startswith(found) for full in ids):
            sys.stdout.write(line)


if __name__ == "__main__":
    main(sys.argv[1:])
