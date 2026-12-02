"""Canonical JSON, checksums, safe paths and atomic immutable artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_path(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symlink escapes on every platform."""
    if not relative or "\\" in relative or ":" in relative:
        raise ValueError("Unsafe relative path")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes artifact root")
    return path


def atomic_write(path: Path, content: bytes, *, immutable: bool = False) -> None:
    """Publish only complete files; immutable output refuses different bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Immutable artifact differs: {path}")
        return
    fd, temporary = tempfile.mkstemp(prefix=".tv1-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            # Hard link publishes without overwriting even if another writer wins.
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise
        else:
            os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    atomic_write(path, canonical(value) + b"\n", immutable=immutable)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]], *, immutable: bool = False) -> None:
    atomic_write(path, b"".join(canonical(row) + b"\n" for row in rows), immutable=immutable)


def append_event(path: Path, event: dict[str, Any]) -> None:
    """Single-writer job history; do not run two acquisition jobs on one root."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(canonical({**event, "event_at": utc_now()}) + b"\n")
