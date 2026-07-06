r"""``db_gmrepo`` MCP sub-server: typed wrapper around downloaded GMrepo v3 data.

Exposes read-only tools backed by ``data/raw/gmrepo/`` (the static snapshot
Han downloaded and verified against `data/raw/gmrepo/checksums`). No live
REST calls go through this server - per CLAUDE.md, network-bound retrievals
are long-running and live in ``intfiles/long_running.md``; the MCP layer only
serves what is already on disk.

Tools:
    list_cohorts        - return all (project_id, disease) pairs in the
                          microflow_ibd_control_mapping table.
    fetch_genus_abundance - given a list of run_ids, return a long-format
                          ``OTUTable`` of genus-level pseudo-counts.

Both tools enforce the conventions in
``.claude/rules/mcp-server-conventions.md``: Pydantic input/output models,
no ``dict[str, Any]`` at the boundary.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from microflow.concepts.tables import OTUTable

__all__ = ["register"]


_DEFAULT_RAW_ROOT = Path("data/raw/gmrepo")
_DEFAULT_PSEUDOCOUNT_SCALE = 100_000


class ListCohortsInput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    raw_root: str = Field(
        default=str(_DEFAULT_RAW_ROOT),
        description="Local GMrepo data root (default data/raw/gmrepo).",
    )
    experiment_type: str = Field(
        default="AMPLICON",
        description="'AMPLICON', 'Metagenomics', or 'both'.",
    )


class CohortRow(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    project_id: str
    n_ibd: int = Field(..., ge=0)
    n_healthy: int = Field(..., ge=0)
    country: str | None = None


class ListCohortsOutput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    cohorts: tuple[CohortRow, ...]
    n_runs_total: int = Field(..., ge=0)


class FetchGenusAbundanceInput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    raw_root: str = Field(default=str(_DEFAULT_RAW_ROOT))
    run_ids: tuple[str, ...] = Field(
        ..., min_length=1, description="GMrepo run identifiers to retrieve."
    )
    pseudocount_scale: int = Field(
        default=_DEFAULT_PSEUDOCOUNT_SCALE,
        gt=0,
        description="Scaling factor when converting relative abundance to int.",
    )


class FetchGenusAbundanceOutput(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )
    otu_table: OTUTable = Field(..., description="Long-format genus-level pseudo-count table.")
    n_runs_matched: int = Field(..., ge=0)


def _load_mapping(raw_root: Path, experiment_type: str) -> pd.DataFrame:
    path = raw_root / "metadata" / "gmrepo_microflow_ibd_control_mapping.tsv"
    if not path.exists():
        raise FileNotFoundError(
            f"GMrepo mapping not found: {path}. Download via the project's "
            "data acquisition steps before invoking this MCP tool."
        )
    mp = pd.read_csv(path, sep="\t", dtype=str)
    if experiment_type != "both":
        mp = mp[mp["experiment_type"] == experiment_type]
    return mp


def register(app: Any) -> None:
    r"""Register ``db_gmrepo`` tools onto a FastMCP app."""

    @app.tool(
        name="list_cohorts",
        description=(
            "List IBD vs HC cohorts in the GMrepo v3 static snapshot. "
            "Returns one row per project with per-label counts and country."
        ),
    )
    def _list_cohorts(input: ListCohortsInput) -> ListCohortsOutput:
        mp = _load_mapping(Path(input.raw_root), input.experiment_type)
        ibd = mp["microflow_label"].isin(("CD", "UC")).astype(int)
        healthy = (mp["microflow_label"] == "HealthyControl").astype(int)
        grouped = (
            mp.assign(_ibd=ibd, _hc=healthy)
            .groupby("project_id", as_index=False)
            .agg(n_ibd=("_ibd", "sum"), n_hc=("_hc", "sum"), country=("country", "first"))
        )
        rows = tuple(
            CohortRow(
                project_id=str(r.project_id),
                n_ibd=int(r.n_ibd),
                n_healthy=int(r.n_hc),
                country=(str(r.country) if pd.notna(r.country) else None),
            )
            for r in grouped.itertuples(index=False)
        )
        return ListCohortsOutput(cohorts=rows, n_runs_total=len(mp))

    @app.tool(
        name="fetch_genus_abundance",
        description=(
            "Fetch GMrepo genus-level abundance as a long-format OTUTable. "
            "Relative abundance is converted to integer pseudo-counts via "
            "the scale-invariant CLR trick (see scripts/_common.py)."
        ),
    )
    def _fetch_genus_abundance(
        input: FetchGenusAbundanceInput,
    ) -> FetchGenusAbundanceOutput:
        raw_root = Path(input.raw_root)
        abundance_path = raw_root / "abundance" / "species_abundance.txt.gz"
        if not abundance_path.exists():
            raise FileNotFoundError(f"GMrepo abundance not found: {abundance_path}.")

        keep = set(input.run_ids)
        rows: list[pd.DataFrame] = []
        with gzip.open(abundance_path, "rt", encoding="utf-8") as fh:
            for chunk in pd.read_csv(
                fh,
                sep="\t",
                chunksize=1_000_000,
                quotechar='"',
                dtype={
                    "ncbi_taxon_id": "Int64",
                    "taxon_rank_level": "string",
                    "relative_abundance": "float64",
                    "accession_id": "string",
                },
                usecols=[
                    "ncbi_taxon_id",
                    "taxon_rank_level",
                    "relative_abundance",
                    "accession_id",
                ],
            ):
                m = (
                    (chunk["taxon_rank_level"] == "genus")
                    & (chunk["accession_id"].isin(keep))
                    & (chunk["ncbi_taxon_id"].notna())
                    & (chunk["ncbi_taxon_id"] > 0)
                )
                if m.any():
                    rows.append(chunk.loc[m].copy())

        if not rows:
            raise ValueError(
                "No genus-rank rows matched the requested run_ids. Verify the "
                "run_ids appear in the GMrepo static snapshot."
            )
        df = pd.concat(rows, ignore_index=True)
        long = pd.DataFrame(
            {
                "sample_id": df["accession_id"].astype(str),
                "feature_id": "ncbi:" + df["ncbi_taxon_id"].astype(int).astype(str),
                "count": (df["relative_abundance"].fillna(0.0) * input.pseudocount_scale)
                .round()
                .astype("int64"),
            }
        )
        long = (
            long[long["count"] > 0]
            .groupby(["sample_id", "feature_id"], as_index=False)["count"]
            .sum()
        )
        return FetchGenusAbundanceOutput(
            otu_table=OTUTable(counts=long),
            n_runs_matched=int(long["sample_id"].nunique()),
        )
