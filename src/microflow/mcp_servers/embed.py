r"""``embed`` MCP sub-server: MGM foundation-model embedding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# ====================== TYPE CHECKING IMPORTS ======================
# ===================================================================
from microflow.concepts.learning import EmbeddingVector
from microflow.embedding.mgm import MGMEmbedder

__all__ = ["register"]


class EmbedInput(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )
    features_wide_csv: str = Field(
        ..., description="Path to a CSV of wide-format features (sample x feature)."
    )
    sample_id_column: str = Field(default="sample_id")
    checkpoint_path: str = Field(..., description="Path to MGM ONNX checkpoint.")
    model_version: str = Field(default="unspecified")


class EmbedOutput(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )
    embedding: EmbeddingVector


def register(app: Any) -> None:
    @app.tool(
        name="embed_with_mgm",
        description="Embed a sample-feature matrix with the MGM foundation model (256-dim).",
    )
    def _embed(input: EmbedInput) -> EmbedOutput:
        df = pd.read_csv(input.features_wide_csv)
        if input.sample_id_column not in df.columns:
            raise ValueError(f"Column {input.sample_id_column!r} not in {input.features_wide_csv}.")
        df = df.set_index(input.sample_id_column)
        embedder = MGMEmbedder(
            checkpoint_path=Path(input.checkpoint_path),
            model_version=input.model_version,
        )
        emb = embedder.embed(df)
        return EmbedOutput(embedding=emb)
