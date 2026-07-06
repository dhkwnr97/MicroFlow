"""MGM foundation-model embedding (256-dim).

Optional. The LightGBM baseline path works without MGM embeddings; the
research path uses them as one of the modalities into the encoder.

Submodules:
    mgm: ONNX runtime wrapper.
    checkpoint: Lazy download of MGM weights from HuggingFace + SHA-256.
"""

from __future__ import annotations

from microflow.embedding.checkpoint import (
    ensure_mgm_checkpoint,
)
from microflow.embedding.mgm import (
    DEFAULT_MGM_EMBEDDING_DIM,
    MGMEmbedder,
)

__all__ = [
    "DEFAULT_MGM_EMBEDDING_DIM",
    "MGMEmbedder",
    "ensure_mgm_checkpoint",
]
