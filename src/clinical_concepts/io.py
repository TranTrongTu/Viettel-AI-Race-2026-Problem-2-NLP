"""Input and output helpers that preserve original offsets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_input_text(path: str | Path) -> str:
    """Read a clinical note without stripping or normalizing it."""

    return Path(path).read_text(encoding="utf-8")


def iter_input_files(input_dir: str | Path) -> list[Path]:
    """Return `.txt` files sorted by numeric stem when possible."""

    paths = list(Path(input_dir).glob("*.txt"))

    def sort_key(path: Path) -> tuple[int, int | str]:
        try:
            return (0, int(path.stem))
        except ValueError:
            return (1, path.name)

    return sorted(paths, key=sort_key)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

