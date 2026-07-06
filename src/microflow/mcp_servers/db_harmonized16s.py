r"""``db_harmonized16s`` MCP sub-server: typed wrapper around HMC + MicrobeAtlas.

Per v5_04 section 6.3, MicrobeAtlas is folded into the Human Microbiome
Compendium under a single ``DB-Harmonized16S`` interface. This file serves
the *Compendium* portion (HMC zenodo v1.1.1); the MicrobeAtlas-specific
index is left out because v5 dropped its index files from the data manifest.

Tools:
    list_compendium_projects - project-level metadata with disease labels
                               inferred via classify_project_condition().
    fetch_compendium_genus   - genus-level long OTUTable for a set of
                               project_ids + region filter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from microflow.concepts.tables import OTUTable

__all__ = ["register"]


_DEFAULT_RAW_ROOT = Path("data/raw/hmc/zenodo_v1.1.1")


class ListProjectsInput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    raw_root: str = Field(default=str(_DEFAULT_RAW_ROOT))
    region_filter: str | None = Field(
        default=None,
        description=(
            "Optional region filter (substring match on sample_metadata.region; "
            "e.g., 'Eastern and South-Eastern Asia' for the Korean/Chinese subset)."
        ),
    )


class CompendiumProjectRow(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    project: str
    condition: str | None
    n_samples: int = Field(..., ge=0)


class ListProjectsOutput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    projects: tuple[CompendiumProjectRow, ...]


class FetchGenusInput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    raw_root: str = Field(default=str(_DEFAULT_RAW_ROOT))
    project_ids: tuple[str, ...] = Field(..., min_length=1)
    pseudocount_scale: int = Field(default=100_000, gt=0)


class FetchGenusOutput(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )
    otu_table: OTUTable
    n_samples: int = Field(..., ge=0)
    n_genera: int = Field(..., ge=0)


def register(app: Any) -> None:
    r"""Register ``db_harmonized16s`` tools onto a FastMCP app."""

    @app.tool(
        name="list_compendium_projects",
        description=(
            "List HMC projects with their condition string and sample counts, "
            "optionally filtered by geographic region."
        ),
    )
    def _list_projects(input: ListProjectsInput) -> ListProjectsOutput:
        raw_root = Path(input.raw_root)
        projects_csv = raw_root / "metadata" / "projects.csv"
        sample_tsv = raw_root / "metadata" / "sample_metadata.tsv"
        if not projects_csv.exists() or not sample_tsv.exists():
            raise FileNotFoundError(f"HMC metadata not found under {raw_root}/metadata.")
        pj = pd.read_csv(projects_csv)
        pj.columns = [c.lstrip("﻿") for c in pj.columns]
        sm = pd.read_csv(sample_tsv, sep="\t", dtype=str)
        if input.region_filter:
            sm = sm[
                sm["region"]
                .fillna("")
                .str.contains(input.region_filter, case=False, na=False, regex=False)
            ]
        counts = sm.groupby("project").size().rename("n_samples").reset_index()
        merged = pj.merge(counts, left_on="project", right_on="project", how="inner")
        rows = tuple(
            CompendiumProjectRow(
                project=str(r.project),
                condition=(str(r.condition) if pd.notna(r.condition) else None),
                n_samples=int(r.n_samples),
            )
            for r in merged.itertuples(index=False)
        )
        return ListProjectsOutput(projects=rows)

    @app.tool(
        name="fetch_compendium_genus",
        description=(
            "Fetch genus-level abundance for the given HMC project_ids as a "
            "long-format OTUTable (sample_id = '{project}_{srr}')."
        ),
    )
    def _fetch_genus(input: FetchGenusInput) -> FetchGenusOutput:
        raw_root = Path(input.raw_root)
        sample_tsv = raw_root / "metadata" / "sample_metadata.tsv"
        tax_gz = raw_root / "taxonomy" / "taxonomic_table.csv.gz"
        if not (sample_tsv.exists() and tax_gz.exists()):
            raise FileNotFoundError(
                f"HMC assets missing under {raw_root}; expected sample_metadata "
                "and taxonomic_table."
            )

        sm = pd.read_csv(sample_tsv, sep="\t", dtype=str)
        sm = sm[sm["project"].isin(input.project_ids)].copy()
        sm["sample_id"] = sm["project"] + "_" + sm["srr"]
        keep_ids = set(sm["sample_id"])
        if not keep_ids:
            raise ValueError("No samples matched the supplied project_ids.")

        df = pd.read_csv(tax_gz, compression="gzip", index_col=0)
        if "sample" in df.columns:
            df = df.set_index("sample")
        df = df.loc[df.index.intersection(list(keep_ids))]
        if df.empty:
            raise ValueError("No abundance rows survived the project filter.")

        # Parse last segment (genus) from each column header; sum duplicates.
        def _genus(col: str) -> str | None:
            parts = col.split(".")
            if len(parts) < 6:
                return None
            g = parts[5].strip()
            if not g or g.lower() in {"na", "incertae sedis"}:
                return None
            return g

        col_to_genus = {c: _genus(c) for c in df.columns}
        df = df.drop(columns=[c for c, g in col_to_genus.items() if g is None])
        df.columns = [col_to_genus[c] for c in df.columns]
        df = df.groupby(df.columns, axis=1).sum().astype("float64")
        counts_wide = (df * input.pseudocount_scale).round().astype("int64")
        long = counts_wide.stack(future_stack=True).rename("count").reset_index()
        long.columns = ["sample_id", "feature_id", "count"]
        long = long[long["count"] > 0].reset_index(drop=True)
        return FetchGenusOutput(
            otu_table=OTUTable(counts=long),
            n_samples=int(long["sample_id"].nunique()),
            n_genera=int(long["feature_id"].nunique()),
        )
