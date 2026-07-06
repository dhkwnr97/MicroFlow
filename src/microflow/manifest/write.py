r"""Write content-hashed reproducibility manifests (v6 fields).

Never hand-edit a ``manifest.toml`` — only this module writes them (project
prohibition). ``[NEEDS CHECK]`` reconcile the SHA helper with the existing
``microflow/utils/hashing.py`` to avoid two implementations.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tomli_w


def sha256_file(path: str | Path, *, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file (hex)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_manifest(
    manifest_path: str | Path,
    *,
    artifact_path: str | Path,
    tree_identity: str,
    debiasm_training_cohorts: Sequence[str],
    held_out_cohort: str | None = None,
    unifrac_alpha: float = 1.0,
    normalized: bool = False,
    autogluon_preset: str | None = None,
    conformal_method: str | None = None,
    gw_distortion: float | None = None,
    seeds: Mapping[str, int] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    r"""Write a v6 ``manifest.toml`` recording how ``artifact_path`` was produced.

    The leakage safeguard is encoded here: ``debiasm_training_cohorts`` must
    exclude ``held_out_cohort`` (verified by :mod:`microflow.manifest.verify_all`).

    Returns the written dict.
    """
    training = sorted({str(c) for c in debiasm_training_cohorts})
    if held_out_cohort is not None and held_out_cohort in training:
        raise ValueError(
            f"write_manifest: LEAKAGE — held_out_cohort '{held_out_cohort}' is in "
            f"debiasm_training_cohorts {training}. Bias factors must be fit on training cohorts only."
        )
    record: dict[str, Any] = {
        "artifact_path": str(artifact_path),
        "artifact_sha256": sha256_file(artifact_path),
        "tree_identity": tree_identity,
        "unifrac_alpha": float(unifrac_alpha),
        "normalized": bool(normalized),
        "debiasm_training_cohorts": training,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    if held_out_cohort is not None:
        record["held_out_cohort"] = held_out_cohort
    if autogluon_preset is not None:
        record["autogluon_preset"] = autogluon_preset
    if conformal_method is not None:
        record["conformal_method"] = conformal_method
    if gw_distortion is not None:
        record["gw_distortion"] = float(gw_distortion)
    if seeds:
        record["seeds"] = dict(seeds)
    if extra:
        record["extra"] = dict(extra)

    Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "wb") as fh:
        tomli_w.dump(record, fh)
    return record
