r"""Lazy download of bundled / pretrained checkpoints with SHA-256 verification.

Used by:
* :mod:`microflow.embedding.mgm` for the MGM ONNX weights.
* (Future) The A5 production checkpoint when MicroFlow ships a pretrained model.

Convention: every downloadable artifact has a :class:`ManifestRecord` in
``microflow/assets/manifest.toml``. The checkpoint loader looks the
record up, downloads if the file is missing locally, and hash-verifies
on every read. A hash mismatch quarantines the file.
"""

from __future__ import annotations

import hashlib
import shutil
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import urlopen

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from collections.abc import Iterable
# ===================================================================

from microflow.concepts.provenance import ManifestRecord

__all__ = [
    "ensure_mgm_checkpoint",
    "load_manifest_entries",
    "verify_sha256",
]


def _hash_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> bool:
    r"""Return True if ``path`` matches the expected SHA-256 hex digest."""
    return _hash_file(path).lower() == expected.lower()


def load_manifest_entries(manifest_path: Path) -> dict[str, ManifestRecord]:
    r"""Parse ``assets/manifest.toml`` into a dict keyed by artifact name."""
    if not manifest_path.exists():
        return {}
    with manifest_path.open("rb") as fh:
        data = tomllib.load(fh)
    artifacts = data.get("artifacts", {})
    out: dict[str, ManifestRecord] = {}
    for name, raw in artifacts.items():
        out[str(name)] = ManifestRecord.model_validate({**raw, "name": name})
    return out


def _download_to(url: str, dest: Path) -> None:
    r"""Download ``url`` to ``dest`` atomically via a ``.tmp`` rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urlopen(url) as resp, tmp.open("wb") as out:  # noqa: S310 - we validate the hash post-download.
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(dest)


def ensure_mgm_checkpoint(
    *,
    cache_root: Path,
    manifest_path: Path,
    artifact_name: str = "mgm_onnx",
) -> Path:
    r"""Ensure the MGM ONNX checkpoint exists in the cache; return its path.

    Args:
        cache_root: Directory where checkpoints are stored. Created if missing.
        manifest_path: Path to ``microflow/assets/manifest.toml``.
        artifact_name: Key in ``[artifacts]`` to look up.

    Returns:
        Path to the verified checkpoint.

    Raises:
        FileNotFoundError: Manifest does not contain the artifact.
        RuntimeError: Downloaded file fails SHA-256 verification.
    """
    entries = load_manifest_entries(manifest_path)
    if artifact_name not in entries:
        raise FileNotFoundError(
            f"Manifest {manifest_path} has no artifact named {artifact_name!r}. "
            f"Known: {list(entries)}"
        )
    record = entries[artifact_name]

    cache_root = cache_root.expanduser().resolve()
    dest = cache_root / f"{record.name}-{record.version}"
    if dest.exists() and verify_sha256(dest, record.digest):
        return dest

    if dest.exists():
        quarantine = dest.with_suffix(dest.suffix + ".quarantine")
        dest.rename(quarantine)

    _download_to(str(record.url), dest)
    if not verify_sha256(dest, record.digest):
        quarantine = dest.with_suffix(dest.suffix + ".quarantine")
        dest.rename(quarantine)
        raise RuntimeError(
            f"SHA-256 mismatch for {record.name}; downloaded file moved to {quarantine}."
        )
    return dest


def iter_artifacts(manifest_path: Path) -> Iterable[ManifestRecord]:
    r"""Iterate every artifact recorded in the manifest."""
    return iter(load_manifest_entries(manifest_path).values())
