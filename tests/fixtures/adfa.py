from __future__ import annotations

from pathlib import Path


def make_adfa(root: Path) -> Path:
    files = {
        "Training_Data_Master/UTD-0001.txt": "3 4 6 \n",
        "Training_Data_Master/UTD-0002.txt": "  \n",
        "Validation_Data_Master/UVD-0001.txt": "5 6",
        "Attack_Data_Master/Adduser_1/UAD-Adduser-1-1.txt": "11 213 9999",
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return root
