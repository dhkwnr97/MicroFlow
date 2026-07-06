from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def get_env_int(
    key: str,
    default: int,
) -> int:
    """Read integer environment variable safely.
    """
    raw = os.getenv(key)

    if raw is None or raw.strip() == "":
        return default

    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable '{key}' must be an integer.") from exc


MAX_TOKENS: int = get_env_int(
    "MAX_TOKENS",
    32768,
)
