r"""v6 Pipe-Process MCP tools: the closed-form transport-plan engine + PhILR.

Registered onto the FastMCP app alongside the FASTQ/Greengenes2 tools. Each tool
wraps the CPU, closed-form engine (``microflow.engine`` / ``microflow.features``)
and returns a JSON-friendly summary while writing the full numeric artifact
(parquet) + a content-hashed ``manifest.toml`` to disk — NumPy-backed concepts
do not cross the MCP wire, so the summary is the digest and the parquet is the
reproducible artifact (mirrors the ``transport-biomarkers`` skill contract).

Tools:
    * ``transport_flow``  : per-edge flow f_e + within-cohort permutation + BH.
    * ``philr_balances``  : tree-induced ilr balances (classifier features).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from microflow.engine.biomarkers import transport_biomarkers
from microflow.engine.ingest import align_to_tree
from microflow.features.philr import philr_balances
from microflow.manifest.write import write_manifest

__all__ = ["register"]

_CFG = ConfigDict(strict=True, frozen=True, extra="forbid")


def _read_wide(path: str, sample_id_col: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    return df.set_index(sample_id_col)


class TransportFlowInput(BaseModel):
    model_config = _CFG
    abundance_path: str = Field(..., description="Wide samples x features table (csv/parquet).")
    metadata_path: str = Field(..., description="Table with sample_id, group, and cohort columns.")
    tree_newick_path: str = Field(
        ..., description="Newick of the reference tree (GTDB / Greengenes2)."
    )
    tree_identity: str = Field(..., description="Tree version/release (e.g. 'GTDB r220').")
    output_dir: str = Field(
        ..., description="Where to write transport_flow.parquet + manifest.toml."
    )
    group_column: str = Field(default="disease")
    positive_label: str = Field(..., description="Case label (the source community P).")
    cohort_column: str = Field(default="cohort")
    sample_id_column: str = Field(default="sample_id")
    n_perm: int = Field(default=999, ge=99)
    seed: int = Field(default=20260514)
    debiasm_training_cohorts: tuple[str, ...] = Field(
        default=(), description="Cohorts that informed DEBIAS-M (recorded in the manifest)."
    )
    held_out_cohort: str | None = Field(default=None, description="For the manifest leakage check.")


class TopClade(BaseModel):
    model_config = _CFG
    edge_id: str
    clade_name: str
    f_e: float
    direction: str
    w_e: float
    perm_p: float
    bh_q: float


class TransportFlowOutput(BaseModel):
    model_config = _CFG
    tree_identity: str
    total_w1: float
    conservation_residual: float = Field(..., description="|sum_root-children f_e|; ~0 if correct.")
    n_edges: int
    n_significant: int = Field(..., description="Edges with BH q < 0.05.")
    placement_failure_rate: float
    source_label: str
    target_label: str
    top_clades: tuple[TopClade, ...]
    artifact_parquet: str
    manifest_path: str


class PhilrInput(BaseModel):
    model_config = _CFG
    abundance_path: str
    tree_newick_path: str
    output_dir: str
    sample_id_column: str = Field(default="sample_id")
    tree_identity: str = Field(
        default="unknown",
        description="Tree version/release tag (e.g. 'GTDB r232'). Used to prune the reference "
        "tree to observed features before computing balances — prevents OOM when the full "
        "reference tree (45k+ leaves) is supplied.",
    )


class PhilrOutput(BaseModel):
    model_config = _CFG
    n_samples: int
    n_balances: int
    mean_zero_fraction: float
    artifact_parquet: str


def register(app: Any) -> None:
    r"""Register the v6 transport-engine tools onto a FastMCP app."""

    @app.tool(
        name="transport_flow",
        description="Closed-form per-edge transport flow f_e between case/control with "
        "within-cohort permutation FDR; returns ranked clades + writes the parquet artifact.",
    )
    def _transport_flow(input: TransportFlowInput) -> TransportFlowOutput:
        ab = _read_wide(input.abundance_path, input.sample_id_column)
        meta = _read_wide(input.metadata_path, input.sample_id_column)
        newick = Path(input.tree_newick_path).read_text()
        aligned = align_to_tree(ab, newick, tree_identity=input.tree_identity)

        meta = meta.reindex(list(aligned.sample_ids))
        case_mask = (meta[input.group_column].astype(str) == input.positive_label).to_numpy()
        cohorts = meta[input.cohort_column].astype(str).to_numpy()

        res = transport_biomarkers(
            aligned.abundance,
            case_mask,
            cohorts,
            aligned.tree,
            n_perm=input.n_perm,
            seed=input.seed,
            source_label=input.positive_label,
            target_label="other",
        )
        frame = res.to_frame()
        out_dir = Path(input.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = out_dir / "transport_flow.parquet"
        frame.to_parquet(parquet_path)
        manifest_path = out_dir / "manifest.toml"
        write_manifest(
            manifest_path,
            artifact_path=parquet_path,
            tree_identity=input.tree_identity,
            debiasm_training_cohorts=input.debiasm_training_cohorts,
            held_out_cohort=input.held_out_cohort,
            unifrac_alpha=1.0,
            normalized=False,
            seeds={"permutation": input.seed},
        )
        top = tuple(
            TopClade(
                edge_id=str(r.edge_id),
                clade_name=str(r.clade_name),
                f_e=float(r.f_e),
                direction=str(r.direction),
                w_e=float(r.w_e),
                perm_p=float(r.perm_p),
                bh_q=float(r.bh_q),
            )
            for r in frame.head(20).itertuples()
        )
        return TransportFlowOutput(
            tree_identity=input.tree_identity,
            total_w1=res.plan.total_w1,
            conservation_residual=res.plan.conservation_residual,
            n_edges=res.plan.n_edges,
            n_significant=int((res.bh_q < 0.05).sum()),
            placement_failure_rate=aligned.qc.placement_failure_rate,
            source_label=res.plan.source_label,
            target_label=res.plan.target_label,
            top_clades=top,
            artifact_parquet=str(parquet_path),
            manifest_path=str(manifest_path),
        )

    @app.tool(
        name="philr_balances",
        description="Tree-induced PhILR balances (the single classifier feature coordinate); "
        "writes a samples x balances parquet.",
    )
    def _philr(input: PhilrInput) -> PhilrOutput:
        ab = _read_wide(input.abundance_path, input.sample_id_column)
        newick = Path(input.tree_newick_path).read_text()
        # Prune the reference tree to observed features first; otherwise multi_replace
        # operates on a (n_samples x n_full_tree_leaves) nearly-all-zero matrix → OOM.
        aligned = align_to_tree(ab, newick, tree_identity=input.tree_identity)
        ab_pruned = pd.DataFrame(
            aligned.abundance,
            index=list(aligned.sample_ids),
            columns=list(aligned.tree.leaf_ids),
        )
        result = philr_balances(ab_pruned, aligned.pruned_newick)
        out_dir = Path(input.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = out_dir / "philr_balances.parquet"
        result.to_frame().to_parquet(parquet_path)
        return PhilrOutput(
            n_samples=len(result.sample_ids),
            n_balances=len(result.node_ids),
            mean_zero_fraction=float(result.zero_fraction_per_node.mean())
            if len(result.node_ids)
            else 0.0,
            artifact_parquet=str(parquet_path),
        )
