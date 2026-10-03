"""Builders for synthetic LID-DS 2021 recordings (zip with .sc/.json/.res/.pcap)."""
import json
import zipfile
from pathlib import Path


def make_recording(
    dir: Path, name: str, sc_lines: list[str], meta: dict, literal: bool = False,
    omit: tuple[str, ...] = (),
) -> Path:
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    path = dir / f"{name}.zip"
    meta_txt = repr(meta) if literal else json.dumps(meta)
    members = {
        f"{name}.sc": "\n".join(sc_lines) + "\n",
        f"{name}.json": meta_txt,
        f"{name}.res": "",
        f"{name}.pcap": "",
    }
    with zipfile.ZipFile(path, "w") as z:
        for member, content in members.items():
            if member.rsplit(".", 1)[1] not in omit:
                z.writestr(member, content)
    return path
