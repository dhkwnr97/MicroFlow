"""Content-hash helpers used across the package.

These mirror the canonicalization that :func:`microflow.concepts.CacheKey.from_payload`
uses, so any hash computed here can be cross-checked against a cache key.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

__all__ = [
    "canonical_json_hash",
    "sha256_of_bytes",
    "sha256_of_file",
]


def canonical_json_hash(payload: BaseModel | dict[str, Any]) -> str:
    """SHA-256 of the canonical-JSON serialization of ``payload``."""
    if isinstance(payload, BaseModel):
        data: Any = payload.model_dump(mode="json")
    else:
        data = payload
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_of_bytes(data: bytes) -> str:
    """SHA-256 of an in-memory byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_of_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of an entire file, streamed in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()
