r"""v6 Pred-Interpret MCP tools: the microbiome-GPS map + the G2-gated generator.

Registered onto the FastMCP app alongside the existing predict/explain tools.

  * ``population_map``       : UMAP-on-UniFrac map (core, exploratory).
  * ``generate_conditional`` : the OPTIONAL phylogenetic OT-CFM generator — a
    G2-gated extension that refuses until the [generative] extra is installed
    AND the G2 gate has passed. The closed-form engine never depends on it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from microflow.engine.distance import tree_wasserstein_matrix
from microflow.engine.ingest import align_to_tree
from microflow.map.gps import population_map

__all__ = ["GeneratorGatedError", "register"]

_CFG = ConfigDict(strict=True, frozen=True, extra="forbid")


class GeneratorGatedError(RuntimeError):
    """Raised when the optional OT-CFM generator is invoked before it is enabled."""


class PopulationMapInput(BaseModel):
    model_config = _CFG
    abundance_path: str
    tree_newick_path: str
    tree_identity: str
    output_dir: str
    metadata_path: str | None = Field(default=None, description="Optional; for population labels.")
    population_column: str = Field(default="population")
    sample_id_column: str = Field(default="sample_id")
    n_neighbors: int = Field(default=80, ge=2)
    min_dist: float = Field(default=1.0, ge=0.0)


class PopulationMapOutput(BaseModel):
    model_config = _CFG
    n_samples: int
    trustworthiness: float
    n_out_of_map: int
    artifact_parquet: str


class GenerateConditionalInput(BaseModel):
    model_config = _CFG
    abundance_path: str
    tree_newick_path: str
    condition: str = Field(..., description="Target (disease x population) cell to augment.")
    n_samples: int = Field(default=100, ge=1)


def register(app: Any) -> None:
    r"""Register the v6 Pred-Interpret tools onto a FastMCP app."""

    @app.tool(
        name="population_map",
        description="UMAP-on-UniFrac 'microbiome GPS' map; writes per-sample coordinates parquet.",
    )
    def _population_map(input: PopulationMapInput) -> PopulationMapOutput:
        ab = (
            pd.read_csv(input.abundance_path).set_index(input.sample_id_column)
            if not input.abundance_path.endswith(".parquet")
            else pd.read_parquet(input.abundance_path).set_index(input.sample_id_column)
        )
        newick = Path(input.tree_newick_path).read_text()
        aligned = align_to_tree(ab, newick, tree_identity=input.tree_identity)
        dist = tree_wasserstein_matrix(
            aligned.abundance, aligned.tree, sample_ids=aligned.sample_ids
        )

        pop_labels: dict[str, str] | None = None
        if input.metadata_path is not None:
            meta = pd.read_csv(input.metadata_path).set_index(input.sample_id_column)
            pop_labels = {str(s): str(v) for s, v in meta[input.population_column].items()}

        mmap = population_map(
            dist,
            population_labels=pop_labels,
            n_neighbors=min(input.n_neighbors, len(aligned.sample_ids) - 1),
            min_dist=input.min_dist,
        )
        out_dir = Path(input.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = out_dir / "population_map.parquet"
        pd.DataFrame(
            {
                "sample_id": [c.sample_id for c in mmap.coordinates],
                "x": [c.coordinates[0] for c in mmap.coordinates],
                "y": [c.coordinates[1] for c in mmap.coordinates],
                "nearest_population": [c.nearest_reference_population for c in mmap.coordinates],
                "out_of_map": [c.out_of_map for c in mmap.coordinates],
            }
        ).to_parquet(parquet_path)
        return PopulationMapOutput(
            n_samples=len(mmap.coordinates),
            trustworthiness=mmap.trustworthiness,
            n_out_of_map=sum(c.out_of_map for c in mmap.coordinates),
            artifact_parquet=str(parquet_path),
        )

    @app.tool(
        name="generate_conditional",
        description="OPTIONAL phylogenetic OT-CFM augmentation (G2-gated; requires [generative]). "
        "Refuses until the generator passes its gate — the closed-form engine never depends on it.",
    )
    def _generate_conditional(input: GenerateConditionalInput) -> dict[str, str]:
        try:
            import torch  # noqa: F401  (the [generative] extra)
        except ImportError as exc:
            raise GeneratorGatedError(
                "generate_conditional is the OPTIONAL OT-CFM extension: install the "
                "[generative] extra (`uv sync --extra generative`) and clear gate G2. "
                "The closed-form transport_flow engine runs without it."
            ) from exc
        raise GeneratorGatedError(
            "generate_conditional is fenced until gate G2 passes (stable training + beats "
            "plain-CFM on NFE + beats AugCoDa on fairness). See microflow.generative."
        )
