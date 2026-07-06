r"""``pipe_process`` MCP sub-server: FASTQ -> ASV and Greengenes2 alignment.

Tools:
    * ``process_fastq``: invoke DADA2 on a FASTQ directory.
    * ``align_to_greengenes2``: SEPP placement against the Greengenes2 backbone.

All tool functions accept Pydantic input models and return Pydantic output
models per the rules in ``.claude/rules/mcp-server-conventions.md``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from microflow.concepts.tables import ASVTable
# ===================================================================

from microflow.preprocessing.dada2 import run_dada2
from microflow.preprocessing.greengenes2 import align_to_greengenes2

__all__ = ["register"]


class ProcessFastqInput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    fastq_dir: str = Field(..., description="Directory of paired-end FASTQ files.")
    output_dir: str | None = Field(default=None, description="Output directory; None = temp.")


class ProcessFastqOutput(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )
    asv_table: ASVTable = Field(..., description="Long-format ASV count table.")
    n_reads_out: int = Field(..., description="Total post-filter, post-dechimera read count.")


class AlignGreengenes2Input(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    sequences_fasta: str = Field(..., description="FASTA of ASV sequences.")
    reference_artifact: str = Field(..., description="Greengenes2 SEPP reference .qza path.")
    output_dir: str = Field(..., description="Output directory for SEPP artifacts.")


class AlignGreengenes2Output(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    placed_node_ids: dict[str, str] = Field(..., description="ASV -> Greengenes2 node id.")
    n_asvs_in: int
    n_asvs_placed: int
    placement_failure_rate: float = Field(..., ge=0.0, le=1.0)


def register(app: Any) -> None:  # FastMCP application object.
    r"""Register ``pipe_process`` tools onto a FastMCP app."""

    @app.tool(
        name="process_fastq",
        description="Run DADA2 on a paired-end FASTQ directory to produce an ASV count table.",
    )
    def _process_fastq(input: ProcessFastqInput) -> ProcessFastqOutput:
        result = run_dada2(
            fastq_dir=input.fastq_dir,
            output_dir=Path(input.output_dir) if input.output_dir else None,
        )
        return ProcessFastqOutput(asv_table=result.asv_table, n_reads_out=result.n_reads_out)

    @app.tool(
        name="align_to_greengenes2",
        description="Place ASV sequences onto the Greengenes2 backbone via QIIME 2 SEPP.",
    )
    def _align_gg2(input: AlignGreengenes2Input) -> AlignGreengenes2Output:
        result = align_to_greengenes2(
            sequences_fasta=input.sequences_fasta,
            reference_artifact=input.reference_artifact,
            output_dir=input.output_dir,
        )
        return AlignGreengenes2Output(
            placed_node_ids=result.placed_node_ids,
            n_asvs_in=result.n_asvs_in,
            n_asvs_placed=result.n_asvs_placed,
            placement_failure_rate=result.placement_failure_rate,
        )
