"""Provider-agnostic content-hashed cache for Analyst calls.

Cache key is

    key = sha256(prompt_template_version | input_payload_canonical_json)

so the same call with the same template returns from cache regardless
of which provider produced the original result. This is the only way to
stay under the $10 Anthropic budget across a multi-month research
program.

Storage is a directory of JSON files. The on-disk format is intentionally
plain JSON (not pickle, not parquet) so a human can inspect a cached
output and so the cache survives package upgrades.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["AnalystCache"]


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )


def _hash(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class AnalystCache:
    """Filesystem-backed content-hashed cache.

    Args:
        cache_dir: Directory where cached entries live. Created on first
            write.
        prompt_template_version: Version string that contributes to the
            cache key. Changing this invalidates all existing entries.
    """

    def __init__(
        self,
        *,
        cache_dir: str | Path,
        prompt_template_version: str,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.prompt_template_version = prompt_template_version

    def _key(self, payload: dict[str, Any]) -> str:
        return _hash(self.prompt_template_version, _canonical_json(payload))

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key[:16]}-{key[16:]}.json"

    def get(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Return the cached entry for ``payload`` or ``None`` if missing."""
        key = self._key(payload)
        path = self._path(key)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                entry = json.load(fh)
        except (json.JSONDecodeError, OSError):
            # Corrupted cache entry - treat as miss and rewrite on next put.
            return None
        return entry  # type: ignore[no-any-return]

    def put(
        self,
        payload: dict[str, Any],
        *,
        response: dict[str, Any],
        provider_id: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
    ) -> str:
        """Store an entry. Returns the key for downstream provenance."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self._key(payload)
        entry = {
            "key": key,
            "prompt_template_version": self.prompt_template_version,
            "provider_id": provider_id,
            "model_name": model_name,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_at": datetime.now(tz=UTC).isoformat(),
            "payload_hash": _hash(_canonical_json(payload)),
            "response": response,
        }
        path = self._path(key)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(entry, fh, indent=2, sort_keys=True, ensure_ascii=False)
        return key
