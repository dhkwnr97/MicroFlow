"""FASTQ -> species profile via MetaPhlAn4 (Linux subprocess wrapper).

MetaPhlAn is invoked per sample. The user is expected to have installed
MetaPhlAn 4.x and downloaded the marker database (``metaphlan
--install`` once). This module's responsibility is to orchestrate the
subprocess calls and merge the per-sample profiles into a long-format
:class:`OTUTable` keyed by species name.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from microflow.concepts.tables import OTUTable
from microflow.errors import MCPToolError

__all__ = ["MetaPhlAnResult", "run_metaphlan"]


@dataclass(frozen=True)
class MetaPhlAnResult:
    """Outcome of a multi-sample MetaPhlAn4 run."""

    species_table: OTUTable
    profile_paths: dict[str, Path]


def _run_one_sample(
    sample_id: str,
    fastq_path: Path,
    out_dir: Path,
    *,
    metaphlan_executable: str,
    threads: int,
) -> Path:
    out_profile = out_dir / f"{sample_id}_profile.tsv"
    if out_profile.exists() and out_profile.stat().st_size > 0:
        return out_profile
    cmd = [
        metaphlan_executable,
        str(fastq_path),
        "--input_type",
        "fastq",
        "--nproc",
        str(threads),
        "--output_file",
        str(out_profile),
    ]
    proc = subprocess.run(  # noqa: S603
        cmd, check=False, capture_output=True, text=True, timeout=60 * 60 * 4
    )
    if proc.returncode != 0:
        raise MCPToolError(
            f"MetaPhlAn4 failed for sample {sample_id} "
            f"(exit={proc.returncode}). stderr tail:\n{proc.stderr[-2000:]}",
            recoverable=True,
            tool_name="run_metaphlan",
        )
    return out_profile


def _parse_metaphlan_profile(path: Path) -> dict[str, float]:
    """Return a dict ``species -> relative_abundance_percent``.

    MetaPhlAn4 outputs values as relative abundance in [0, 100]. We
    convert to *pseudo-counts* by multiplying by 10000 and rounding so
    the downstream Pandera schema (integer counts) accepts the table.
    """
    table: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            clade = parts[0]
            # Pick species-level rows only.
            if "|s__" not in clade or "|t__" in clade:
                continue
            try:
                rel_abund = float(parts[2])
            except ValueError:
                continue
            species = clade.split("|s__")[-1]
            table[species] = rel_abund
    return table


def run_metaphlan(
    *,
    samples: dict[str, str | Path],
    output_dir: str | Path,
    metaphlan_executable: str = "metaphlan",
    threads: int = 4,
) -> MetaPhlAnResult:
    """Run MetaPhlAn4 on a set of samples and return the merged species table.

    Args:
        samples: Map ``sample_id -> fastq_path``. Single-end or interleaved.
        output_dir: Directory for per-sample profile TSVs.
        metaphlan_executable: Name of the ``metaphlan`` executable on PATH.
        threads: ``--nproc`` value per sample.

    Returns:
        :class:`MetaPhlAnResult`.

    Raises:
        MCPToolError: MetaPhlAn4 is missing or fails for any sample.
    """
    if shutil.which(metaphlan_executable) is None:
        raise MCPToolError(
            f"Cannot find {metaphlan_executable} on PATH. Install MetaPhlAn4 first.",
            recoverable=False,
            tool_name="run_metaphlan",
        )

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_paths: dict[str, Path] = {}

    long_rows: list[dict[str, object]] = []
    for sample_id, fq in samples.items():
        path = _run_one_sample(
            sample_id,
            Path(fq).expanduser().resolve(),
            out_dir,
            metaphlan_executable=metaphlan_executable,
            threads=threads,
        )
        profile_paths[sample_id] = path
        prof = _parse_metaphlan_profile(path)
        for species, rel_abund_pct in prof.items():
            # Convert percentage to integer pseudo-counts on a 10^4 scale.
            count = int(rel_abund_pct * 100.0)
            if count > 0:
                long_rows.append(
                    {
                        "sample_id": sample_id,
                        "feature_id": species,
                        "count": count,
                    }
                )

    table = OTUTable(counts=pd.DataFrame(long_rows))
    return MetaPhlAnResult(species_table=table, profile_paths=profile_paths)
