"""Reading raw sources and writing the pool."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def read_jsonl(path: Path, *, double_encoded: bool = False) -> Iterator[tuple[int, Any]]:
    """Yield (1-based line number, decoded object).

    CLAMBER wraps each object in a JSON string, so it needs `double_encoded=True`.
    """
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if double_encoded:
                obj = json.loads(obj)
            yield lineno, obj


def write_jsonl(path: Path, rows: Iterable[Any]) -> int:
    """Write rows atomically; returns the count. `rows` may be dicts or BaseModels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    written = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                payload = row.model_dump() if hasattr(row, "model_dump") else row
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                written += 1
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return written
