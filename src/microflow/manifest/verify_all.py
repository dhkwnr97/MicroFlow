r"""Verify every reproducibility manifest: SHA integrity + the leakage check.

Run by the ``verify-pipeline`` skill (step 6):

    uv run python -m microflow.manifest.verify_all

For every ``manifest.toml`` under the root it confirms:
  1. the recorded ``artifact_sha256`` matches the artifact on disk, and
  2. ``debiasm_training_cohorts`` does NOT include the artifact's own
     ``held_out_cohort`` (the cross-cohort leakage safeguard).

Exits 0 if all pass; non-zero (listing every problem) otherwise.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from microflow.manifest.write import sha256_file


def verify_manifest(manifest_path: str | Path) -> list[str]:
    """Return a list of problems for one manifest (empty == clean)."""
    manifest_path = Path(manifest_path)
    problems: list[str] = []
    with open(manifest_path, "rb") as fh:
        rec = tomllib.load(fh)

    artifact = rec.get("artifact_path")
    recorded = rec.get("artifact_sha256")
    if artifact and recorded:
        artifact_path = Path(artifact)
        if not artifact_path.is_absolute():
            artifact_path = manifest_path.parent / artifact_path
        if not artifact_path.exists():
            problems.append(f"{manifest_path}: artifact missing on disk ({artifact_path}).")
        elif sha256_file(artifact_path) != recorded:
            problems.append(
                f"{manifest_path}: artifact_sha256 mismatch (artifact changed since recorded)."
            )

    held_out = rec.get("held_out_cohort")
    training = set(rec.get("debiasm_training_cohorts", []))
    if held_out is not None and held_out in training:
        problems.append(
            f"{manifest_path}: LEAKAGE — held_out_cohort '{held_out}' is in "
            f"debiasm_training_cohorts {sorted(training)}."
        )
    return problems


def verify_all(root: str | Path = "data/processed") -> list[str]:
    """Verify all manifests under ``root``; return the aggregated problem list."""
    problems: list[str] = []
    for manifest_path in sorted(Path(root).rglob("manifest.toml")):
        problems.extend(verify_manifest(manifest_path))
    return problems


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    root = argv[0] if argv else "data/processed"
    problems = verify_all(root)
    if problems:
        print(f"[manifest.verify_all] FAIL ({len(problems)} problem(s)):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"[manifest.verify_all] PASS: all manifests under '{root}' verified (SHA + leakage).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
