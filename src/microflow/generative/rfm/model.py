r"""Vector-field network and conditioning encoder for Riemannian CFM.

Per FINAL_03 section 1 and FINAL_04 section 2.3:

* **Vector field**. A 4-layer GELU MLP, hidden width 256, ~500K parameters.
  Inputs are concatenated:

  - ``logmap_0(z)``: pull the current point back to the tangent space at
    origin (giving us a Euclidean representation).
  - ``t``: scalar time in ``[0, 1]``.
  - ``c``: 64-dim conditioning vector (see :class:`ConditioningEncoder`).

  The output is treated as a tangent vector at ``z`` in :math:`T_z M = \\mathbb{R}^d`.

* **Conditioning**. Four categorical fields - ``disease``, ``cohort_id``,
  ``modality``, ``population`` - each embedded into 16 dimensions and
  concatenated into a 64-dim vector. During training the entire
  conditioning is dropped with probability ``cfg_drop_prob`` (default 0.1)
  by routing through a special ``NULL`` token.

The network is float32 internally (compute efficiency); inputs are
promoted to float64 only at the manifold boundary (logmap, expmap).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from torch import nn

__all__ = [
    "DEFAULT_COND_DIM",
    "DEFAULT_FIELD_EMBED_DIM",
    "DEFAULT_HIDDEN_WIDTH",
    "DEFAULT_NUM_LAYERS",
    "NULL_TOKEN",
    "ConditioningEncoder",
    "VectorFieldNet",
]


DEFAULT_HIDDEN_WIDTH: Final[int] = 256
DEFAULT_NUM_LAYERS: Final[int] = 4
DEFAULT_FIELD_EMBED_DIM: Final[int] = 16
DEFAULT_COND_DIM: Final[int] = 4 * DEFAULT_FIELD_EMBED_DIM  # 64
NULL_TOKEN: Final[str] = "__NULL__"  # nosec B105  # sentinel token for CFG dropout
"""Special token routed through the embedding when the conditioning is dropped."""


def _import_torch() -> tuple[object, object]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.generative.rfm.model requires torch; install with `[train]` extra."
        ) from exc
    return torch, nn


# ---------------------------------------------------------------------------
# ConditioningEncoder
# ---------------------------------------------------------------------------


def _build_conditioning_encoder(
    disease_vocab: tuple[str, ...],
    cohort_vocab: tuple[str, ...],
    modality_vocab: tuple[str, ...],
    population_vocab: tuple[str, ...],
    field_embed_dim: int = DEFAULT_FIELD_EMBED_DIM,
) -> nn.Module:  # type: ignore[name-defined]
    """Factory for the conditioning encoder.

    Each vocabulary has a special ``__NULL__`` token *prepended* so the
    classifier-free-guidance drop is a simple index-0 lookup.
    """
    _, nn = _import_torch()

    class _Encoder(nn.Module):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.field_embed_dim = field_embed_dim

            # Each vocab gets ``NULL_TOKEN`` prepended so index 0 is always the drop token.
            self._disease_vocab = (NULL_TOKEN, *disease_vocab)
            self._cohort_vocab = (NULL_TOKEN, *cohort_vocab)
            self._modality_vocab = (NULL_TOKEN, *modality_vocab)
            self._population_vocab = (NULL_TOKEN, *population_vocab)

            self._disease_idx = {tok: i for i, tok in enumerate(self._disease_vocab)}
            self._cohort_idx = {tok: i for i, tok in enumerate(self._cohort_vocab)}
            self._modality_idx = {tok: i for i, tok in enumerate(self._modality_vocab)}
            self._population_idx = {tok: i for i, tok in enumerate(self._population_vocab)}

            self.emb_disease = nn.Embedding(len(self._disease_vocab), field_embed_dim)
            self.emb_cohort = nn.Embedding(len(self._cohort_vocab), field_embed_dim)
            self.emb_modality = nn.Embedding(len(self._modality_vocab), field_embed_dim)
            self.emb_population = nn.Embedding(len(self._population_vocab), field_embed_dim)

        def encode_tokens(
            self,
            disease: list[str],
            cohort: list[str],
            modality: list[str],
            population: list[str],
        ) -> torch.Tensor:  # type: ignore[name-defined]
            """Encode a batch of label tuples into a (batch, 64) tensor."""
            import torch as _torch

            device = self.emb_disease.weight.device

            def lookup(vocab_idx: dict[str, int], tokens: list[str]) -> torch.Tensor:  # type: ignore[name-defined]
                ids = [vocab_idx.get(t, 0) for t in tokens]  # unknown -> NULL.
                return _torch.tensor(ids, dtype=_torch.long, device=device)

            d_idx = lookup(self._disease_idx, disease)
            c_idx = lookup(self._cohort_idx, cohort)
            m_idx = lookup(self._modality_idx, modality)
            p_idx = lookup(self._population_idx, population)
            parts = [
                self.emb_disease(d_idx),
                self.emb_cohort(c_idx),
                self.emb_modality(m_idx),
                self.emb_population(p_idx),
            ]
            return _torch.cat(parts, dim=-1)

        def drop_conditioning(
            self,
            cond: torch.Tensor,  # type: ignore[name-defined]
            drop_prob: float,
            generator: torch.Generator | None = None,  # type: ignore[name-defined]
        ) -> torch.Tensor:  # type: ignore[name-defined]
            """Apply classifier-free-guidance dropout to a batch of conditionings.

            With probability ``drop_prob`` per sample, replace the entire
            conditioning vector with the NULL-token concatenation (index 0
            of each field embedding).
            """
            if not (0.0 <= drop_prob <= 1.0):
                raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
            if drop_prob == 0.0:
                return cond
            import torch as _torch

            batch = cond.shape[0]
            mask = _torch.rand(batch, device=cond.device, generator=generator) < drop_prob
            null_emb = self.null_embedding().to(device=cond.device, dtype=cond.dtype)
            return _torch.where(mask.unsqueeze(-1), null_emb.expand_as(cond), cond)

        def null_embedding(self) -> torch.Tensor:  # type: ignore[name-defined]
            """Concat of the four index-0 (NULL-token) embeddings: shape (64,)."""
            import torch as _torch

            zero = _torch.zeros(1, dtype=_torch.long, device=self.emb_disease.weight.device)
            return _torch.cat(
                [
                    self.emb_disease(zero).squeeze(0),
                    self.emb_cohort(zero).squeeze(0),
                    self.emb_modality(zero).squeeze(0),
                    self.emb_population(zero).squeeze(0),
                ]
            )

    return _Encoder()


def ConditioningEncoder(  # noqa: N802 - factory function used as a class.
    disease_vocab: tuple[str, ...],
    cohort_vocab: tuple[str, ...],
    modality_vocab: tuple[str, ...],
    population_vocab: tuple[str, ...],
    *,
    field_embed_dim: int = DEFAULT_FIELD_EMBED_DIM,
) -> nn.Module:  # type: ignore[name-defined]
    """Construct the four-field conditioning encoder.

    Args:
        disease_vocab: Closed vocabulary of disease labels seen during training.
        cohort_vocab: Closed vocabulary of cohort identifiers.
        modality_vocab: Closed vocabulary of omics modalities.
        population_vocab: Closed vocabulary of population strata.
        field_embed_dim: Dimensionality of each per-field embedding (default 16).
            The total conditioning vector has dimension ``4 * field_embed_dim``.

    Returns:
        An :class:`nn.Module` with ``encode_tokens(...)`` and
        ``drop_conditioning(...)`` methods.
    """
    return _build_conditioning_encoder(
        disease_vocab=disease_vocab,
        cohort_vocab=cohort_vocab,
        modality_vocab=modality_vocab,
        population_vocab=population_vocab,
        field_embed_dim=field_embed_dim,
    )


# ---------------------------------------------------------------------------
# VectorFieldNet
# ---------------------------------------------------------------------------


def _build_vector_field(
    latent_dim: int,
    cond_dim: int,
    hidden_width: int,
    num_layers: int,
) -> nn.Module:  # type: ignore[name-defined]
    _, nn = _import_torch()

    class _VFNet(nn.Module):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.latent_dim = latent_dim
            self.cond_dim = cond_dim
            in_dim = latent_dim + 1 + cond_dim  # logmap_0(z) + t + c

            layers: list[nn.Module] = [nn.Linear(in_dim, hidden_width), nn.GELU()]  # type: ignore[name-defined]
            for _ in range(num_layers - 1):
                layers += [nn.Linear(hidden_width, hidden_width), nn.GELU()]
            layers += [nn.Linear(hidden_width, latent_dim)]
            self.mlp = nn.Sequential(*layers)

        def forward(
            self,
            z: torch.Tensor,  # type: ignore[name-defined]
            t: torch.Tensor,  # type: ignore[name-defined]
            cond: torch.Tensor,  # type: ignore[name-defined]
        ) -> torch.Tensor:  # type: ignore[name-defined]
            """Predict the tangent-space velocity at point ``z`` at time ``t``.

            Inputs:
                z:    (batch, latent_dim) point on the Poincare ball.
                t:    (batch,) or (batch, 1) scalar time in [0, 1].
                cond: (batch, cond_dim) conditioning vector.

            Returns:
                (batch, latent_dim) tangent vector at ``z``. The output is
                a Euclidean vector interpreted as living in T_z M.
            """
            import torch as _torch

            from microflow.generative.manifold.ops import logmap_0

            # Pull z to the tangent space at the origin (Euclidean rep) and
            # cast to float32 for the MLP. The expmap path back to the ball
            # promotes to float64.
            z_tangent = logmap_0(z).to(dtype=_torch.float32)

            if t.dim() == 1:
                t = t.unsqueeze(-1)
            t = t.to(dtype=_torch.float32)
            cond_f32 = cond.to(dtype=_torch.float32)

            inputs = _torch.cat([z_tangent, t, cond_f32], dim=-1)
            return self.mlp(inputs)

    return _VFNet()


def VectorFieldNet(  # noqa: N802 - factory used as a class.
    latent_dim: int = 32,
    cond_dim: int = DEFAULT_COND_DIM,
    hidden_width: int = DEFAULT_HIDDEN_WIDTH,
    num_layers: int = DEFAULT_NUM_LAYERS,
) -> nn.Module:  # type: ignore[name-defined]
    """Build the conditional vector-field network.

    Args:
        latent_dim: Poincare-ball dimension (default 32).
        cond_dim: Dimension of the conditioning vector (default 64).
        hidden_width: Width of each hidden layer (default 256).
        num_layers: Number of hidden layers (default 4 - this is FINAL_03's
            ~500K-param target for d=32).

    Returns:
        An :class:`nn.Module` whose ``forward(z, t, cond)`` returns the
        tangent vector at ``z``.
    """
    if latent_dim <= 0:
        raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
    if cond_dim <= 0:
        raise ValueError(f"cond_dim must be positive, got {cond_dim}.")
    if hidden_width <= 0:
        raise ValueError(f"hidden_width must be positive, got {hidden_width}.")
    if num_layers < 2:
        raise ValueError(f"num_layers must be >= 2, got {num_layers}.")
    return _build_vector_field(
        latent_dim=latent_dim,
        cond_dim=cond_dim,
        hidden_width=hidden_width,
        num_layers=num_layers,
    )
