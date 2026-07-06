"""Per-modality encoders from Euclidean inputs to the Poincare ball.

Per FINAL_03 section 1 and DEPP 2022, MicroFlow uses a **split encoder**
architecture: a Euclidean MLP processes the modality-specific input, then
its output is pushed onto the ball with a single ``expmap_0`` call.
Fully-hyperbolic layers (HNN++) are ~10x slower and saturate at the same
quality - the split architecture is the right tradeoff.

Three encoders:

* :class:`Encoder16S` consumes CLR-transformed 16S abundance vectors.
* :class:`EncoderShotgun` consumes MetaPhlAn4 species profile concatenated
  with a 256-dim MGM foundation-model embedding.
* :class:`EncoderLongRead` consumes HLRMDB MAG feature vectors.

All three produce :class:`torch.Tensor` in the Poincare ball with shape
``(batch_size, dim)`` where ``dim`` defaults to 32. The Euclidean MLP is
float32 for compute efficiency; the promotion to float64 happens at the
``expmap_0`` boundary (see FINAL_04 section 1.4).

Architectural decisions:
    * Activation: GELU (smooth, well-behaved in low-data regimes).
    * Hidden width: 256 (matches the vector field's hidden width).
    * Depth: 3 hidden layers.
    * Output projection scales the pre-expmap output by ``1 / sqrt(d)`` so
      that random initialization produces points that comfortably satisfy
      the boundary buffer (Sangwoo & Cho 2024 initialization recipe).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from torch import nn

from microflow.generative.manifold.numerics import (
    POINCARE_CURVATURE,
    projx_safe,
)

__all__ = [
    "DEFAULT_ENCODER_DEPTH",
    "DEFAULT_ENCODER_HIDDEN",
    "DEFAULT_LATENT_DIM",
    "Encoder16S",
    "EncoderLongRead",
    "EncoderShotgun",
]


DEFAULT_LATENT_DIM: Final[int] = 32
"""Output dimension on the Poincare ball. FINAL_03 section 1 / DEPP 2022."""

DEFAULT_ENCODER_HIDDEN: Final[int] = 256
"""Width of each hidden layer."""

DEFAULT_ENCODER_DEPTH: Final[int] = 3
"""Number of hidden layers (Linear-GELU-...-Linear)."""


def _import_torch() -> tuple[object, object]:
    """Lazy import: returns ``(torch, torch.nn)``."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.generative.manifold.encoders requires torch; install with `[train]` extra."
        ) from exc
    return torch, nn


def _build_mlp(
    in_dim: int,
    out_dim: int,
    hidden: int = DEFAULT_ENCODER_HIDDEN,
    depth: int = DEFAULT_ENCODER_DEPTH,
) -> nn.Sequential:  # type: ignore[name-defined]
    """Construct a depth-``depth`` Euclidean MLP with GELU activations."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}.")
    _, nn = _import_torch()

    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]  # type: ignore[name-defined]
    for _ in range(depth - 1):
        layers += [nn.Linear(hidden, hidden), nn.GELU()]
    layers += [nn.Linear(hidden, out_dim)]
    return nn.Sequential(*layers)


def _expmap_0_from_logits(v: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    """Push pre-expmap logits onto the Poincare ball.

    The logits are scaled by ``1 / sqrt(d)`` so that ``randn``-initialized
    outputs sit comfortably inside the boundary (norm around 1 in the
    tangent space maps to ``tanh(1) approx 0.76`` on the ball).
    """
    import torch as _torch

    from microflow.generative.manifold.poincare import get_poincare_ball

    v64 = v.to(dtype=_torch.float64)
    scale = float(v64.shape[-1]) ** -0.5
    v_scaled = v64 * scale
    ball = get_poincare_ball(POINCARE_CURVATURE)
    z = ball.expmap0(v_scaled)
    return projx_safe(z)


class _SplitEncoderBase:
    """Shared init logic for the three modality encoders.

    Subclasses must call :meth:`_init_split` from their own ``__init__``
    after the ``nn.Module`` parent has been constructed.
    """

    def _init_split(
        self,
        input_dim: int,
        latent_dim: int,
        hidden: int,
        depth: int,
    ) -> None:
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.mlp = _build_mlp(input_dim, latent_dim, hidden=hidden, depth=depth)


def _make_encoder_class(
    name: str,
    docstring: str,
) -> type:
    """Build a concrete encoder class with shared ``forward``.

    The factory pattern avoids touching torch at import time of this
    module - we only import ``torch.nn`` when a concrete encoder is
    instantiated.
    """
    _, nn = _import_torch()

    class _Encoder(nn.Module, _SplitEncoderBase):  # type: ignore[misc, name-defined]
        __doc__ = docstring

        def __init__(
            self,
            input_dim: int,
            latent_dim: int = DEFAULT_LATENT_DIM,
            hidden: int = DEFAULT_ENCODER_HIDDEN,
            depth: int = DEFAULT_ENCODER_DEPTH,
        ) -> None:
            super().__init__()  # nn.Module init.
            self._init_split(input_dim, latent_dim, hidden, depth)

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
            """Run the Euclidean MLP and expmap to the Poincare ball."""
            if x.dim() != 2:
                raise ValueError(
                    f"Encoder input must be 2D (batch, features); got shape {tuple(x.shape)}."
                )
            v = self.mlp(x)
            return _expmap_0_from_logits(v)

    _Encoder.__name__ = name
    _Encoder.__qualname__ = name
    return _Encoder


# Concrete classes are constructed lazily on first attribute access to keep
# import-time torch overhead off the critical path.


def __getattr__(name: str) -> type:
    """Lazy attribute creation for the three encoder classes."""
    if name == "Encoder16S":
        cls = _make_encoder_class(
            "Encoder16S",
            (
                "Encoder for 16S rRNA CLR-transformed features.\n\n"
                "Input: ``(batch, n_features)`` tensor of CLR values.\n"
                "Output: ``(batch, latent_dim)`` Poincare-ball points (float64)."
            ),
        )
        globals()[name] = cls
        return cls
    if name == "EncoderShotgun":
        cls = _make_encoder_class(
            "EncoderShotgun",
            (
                "Encoder for shotgun-metagenomic features.\n\n"
                "Typical input: concatenation of CLR-transformed MetaPhlAn4 "
                "species profile and the 256-dim MGM foundation-model "
                "embedding.\n"
                "Output: ``(batch, latent_dim)`` Poincare-ball points (float64)."
            ),
        )
        globals()[name] = cls
        return cls
    if name == "EncoderLongRead":
        cls = _make_encoder_class(
            "EncoderLongRead",
            (
                "Encoder for HLRMDB MAG feature vectors.\n\n"
                "Input: ``(batch, n_mag_features)`` per-sample MAG feature "
                "summary (length, GC, completeness, contamination, ARG/BGC "
                "presence indicators).\n"
                "Output: ``(batch, latent_dim)`` Poincare-ball points (float64)."
            ),
        )
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
