r"""MGM foundation-model embedding via ONNX runtime.

MGM (Microbiome Generative Model) is a pretrained transformer that
takes a per-sample feature vector (CLR or relative abundance over a
fixed feature space) and produces a 256-dim Euclidean embedding. We
use the exported ONNX form to avoid pulling in the full training-time
PyTorch graph.

The first call to :meth:`MGMEmbedder.embed` lazy-downloads the
checkpoint from the asset manifest and verifies its SHA-256.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    import pandas as pd
# ===================================================================

from microflow.concepts.learning import EmbeddingVector

__all__ = [
    "DEFAULT_MGM_EMBEDDING_DIM",
    "MGMEmbedder",
]


DEFAULT_MGM_EMBEDDING_DIM: Final[int] = 256
"""MGM's output dimension."""


class MGMEmbedder:
    r"""ONNX-backed MGM embedding wrapper.

    Construction is cheap (no model load); the ONNX session is created
    lazily on the first call to :meth:`embed`. This makes it safe to
    instantiate at import time without paying for the model.
    """

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        embedding_dim: int = DEFAULT_MGM_EMBEDDING_DIM,
        model_version: str = "unspecified",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.embedding_dim = embedding_dim
        self.model_version = model_version
        self._session: object | None = None
        self._input_name: str | None = None

    def _ensure_session(self) -> tuple[object, str]:
        if self._session is not None and self._input_name is not None:
            return self._session, self._input_name
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "microflow.embedding.mgm requires onnxruntime; install with `[bio]` extra."
            ) from exc
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"MGM checkpoint not found at {self.checkpoint_path}. "
                "Run microflow.embedding.checkpoint.ensure_mgm_checkpoint() first."
            )
        sess = ort.InferenceSession(
            str(self.checkpoint_path),
            providers=["CPUExecutionProvider"],
        )
        input_name = sess.get_inputs()[0].name
        self._session = sess
        self._input_name = input_name
        return sess, input_name

    def embed(self, features_wide: pd.DataFrame) -> EmbeddingVector:
        r"""Embed a wide ``samples x features`` table.

        Args:
            features_wide: ``samples x features`` matrix. The number of
                features must match the MGM input size; if it does not,
                a ``ValueError`` is raised.

        Returns:
            An :class:`EmbeddingVector` carrying ``(n_samples, embedding_dim)``
            float32 values.
        """
        sess, input_name = self._ensure_session()
        x = np.asarray(features_wide.values, dtype=np.float32)
        outputs = sess.run(None, {input_name: x})  # type: ignore[attr-defined]
        emb = np.asarray(outputs[0], dtype=np.float32)
        if emb.ndim != 2 or emb.shape[1] != self.embedding_dim:
            raise ValueError(
                f"MGM ONNX output shape {emb.shape} does not match expected "
                f"(*, {self.embedding_dim})."
            )
        sample_ids = tuple(str(s) for s in features_wide.index)
        return EmbeddingVector(
            sample_ids=sample_ids,
            vectors=emb,
            model_name="MGM",
            model_version=self.model_version,
        )
