r"""OT-native concepts (the v6 15 -> 17 ontology delta).

Three types let the closed-form transport-plan engine's outputs cross MCP-server
boundaries with type safety:

* :class:`TreeOTDistance` - a pairwise tree-Wasserstein (= weighted-UniFrac,
  alpha=1, **unnormalized**) distance matrix, tagged with the tree identity.
* :class:`TransportPlan` - the uniquely-determined per-edge net mass flow
  ``f_e = p_e - q_e`` between two communities, its branch lengths ``b_e`` and
  W1-contributions ``w_e = b_e * |f_e|``, plus the source/target labels that fix
  the *direction* of every flow (so a downstream LLM cannot invert it).
* :class:`PopulationCoordinate` - a sample's position in the UMAP "microbiome
  GPS" map + nearest reference population + an out-of-map flag.

Math invariants encoded here (``v6_03 §2``, ``.claude/rules/transport-engine.md``):
    decomposition:  ``W1 = sum_e b_e*|f_e|``  (so ``w_e`` sums to the distance).
    conservation:   ``sum_{root-children} f_e = 0``  (compositional closure -
                    "all clades increased" is impossible).

The full transport *coupling* ``pi`` is **non-unique** on a tree; only the net
edge flow ``f_e`` is well-defined. We store and report ``f_e``, never ``pi``
(``v6_03 §2.4`` A2.3).
"""

from __future__ import annotations

from typing import Final, Literal, Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

__all__ = [
    "PopulationCoordinate",
    "TransportPlan",
    "TreeOTDistance",
]


_NUMPY_CONCEPT_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)

_MODEL_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
)

# Numerical tolerance for the conservation invariant. float64 sums of O(10^4)
# edge masses each in [0, 1] accumulate ~1e-12 error; 1e-8 is a safe ceiling
# that still catches a genuinely non-conserving (buggy) flow.
_CONSERVATION_ATOL: Final[float] = 1e-8
# Tolerance for w_e == b_e * |f_e|.
_CONTRIB_ATOL: Final[float] = 1e-9
_SYMMETRY_ATOL: Final[float] = 1e-10
_DIAGONAL_ATOL: Final[float] = 1e-10


# ---------------------------------------------------------------------------
# TreeOTDistance
# ---------------------------------------------------------------------------


class TreeOTDistance(BaseModel):
    r"""Pairwise tree-Wasserstein (= weighted-UniFrac, alpha=1) distance matrix.

    This is :math:`W_1^T` on the phylogenetic tree (Evans & Matsen 2012). It is
    the **unnormalized** weighted UniFrac so that the per-edge decomposition
    ``W1 = sum_e b_e*|p_e - q_e|`` holds exactly; the *normalized* generalized
    UniFrac (with the ``sum_e b_e*(p_e+q_e)`` denominator) does **not** satisfy
    that identity, so ``normalized`` defaults to ``False`` and is recorded.
    """

    model_config = _NUMPY_CONCEPT_CONFIG

    sample_ids: tuple[str, ...] = Field(
        ...,
        description="Sample identifiers, ordered to match rows/columns of ``distances``.",
    )
    distances: np.ndarray = Field(
        ...,
        description="Symmetric (n, n) tree-Wasserstein matrix; non-negative, zero diagonal.",
    )
    tree_identity: str = Field(
        ...,
        min_length=1,
        description="Tree version/release (e.g. 'GTDB r220' or 'Greengenes2 2024.09').",
    )
    unifrac_alpha: float = Field(
        default=1.0,
        description="Generalized-UniFrac exponent. The engine uses 1.0 everywhere.",
    )
    normalized: bool = Field(
        default=False,
        description="Whether the weighted UniFrac was normalized. The engine uses False.",
    )

    @field_validator("distances", mode="after")
    @classmethod
    def _distances_well_formed(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            raise ValueError(f"TreeOTDistance.distances must be ndarray, got {type(v).__name__}.")
        if v.ndim != 2 or v.shape[0] != v.shape[1]:
            raise ValueError(f"TreeOTDistance.distances must be square 2D, got shape {v.shape}.")
        v64 = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v64).all():
            raise ValueError("TreeOTDistance.distances must be finite.")
        if (v64 < 0.0).any():
            raise ValueError("TreeOTDistance.distances must be non-negative.")
        return v64

    @model_validator(mode="after")
    def _shape_symmetry_diag(self) -> Self:
        n = len(self.sample_ids)
        if self.distances.shape != (n, n):
            raise ValueError(
                f"TreeOTDistance.distances shape {self.distances.shape} != len(sample_ids)={n}."
            )
        if float(np.abs(np.diag(self.distances)).max(initial=0.0)) > _DIAGONAL_ATOL:
            raise ValueError("TreeOTDistance.distances diagonal must be ~0.")
        if float(np.abs(self.distances - self.distances.T).max(initial=0.0)) > _SYMMETRY_ATOL:
            raise ValueError("TreeOTDistance.distances must be symmetric.")
        if self.unifrac_alpha != 1.0:
            # Not an error, but the engine's decomposition only holds at alpha=1.
            pass
        return self

    @property
    def n_samples(self) -> int:
        return len(self.sample_ids)


# ---------------------------------------------------------------------------
# TransportPlan
# ---------------------------------------------------------------------------


class TransportPlan(BaseModel):
    r"""The closed-form per-edge transport flow between two communities.

    For source community ``P`` (``source_label``, e.g. "case") and target ``Q``
    (``target_label``, e.g. "control"), the net signed mass that must cross each
    tree edge is uniquely determined:

    .. math::

        f_e = p_e - q_e, \qquad p_e = \sum_{j \in \Gamma(e)} p_j,

    with ``f_e > 0`` meaning the lineage below edge ``e`` is *enriched* in the
    source relative to the target, ``f_e < 0`` *depleted*. The W1-contribution
    is ``w_e = b_e * |f_e|`` and ``sum_e w_e = W_1^T(P, Q)``.

    Direction matters: ``source_label`` / ``target_label`` fix the sign meaning,
    so a downstream consumer cannot invert a flow. The disease->health flow is an
    intervention *design target*, never a validated or causal result.
    """

    model_config = _NUMPY_CONCEPT_CONFIG

    edge_ids: tuple[str, ...] = Field(
        ..., description="Edge identifiers (internal-node / clade names where available)."
    )
    f_e: np.ndarray = Field(..., description="(|E|,) net signed flow p_e - q_e per edge.")
    b_e: np.ndarray = Field(..., description="(|E|,) branch lengths; non-negative.")
    w_e: np.ndarray = Field(..., description="(|E|,) W1-contribution b_e*|f_e|.")
    root_child_mask: np.ndarray = Field(
        ...,
        description="(|E|,) bool; True for edges descending directly from the root.",
    )
    source_label: str = Field(..., min_length=1, description="Label of community P (sign +).")
    target_label: str = Field(..., min_length=1, description="Label of community Q (sign -).")
    tree_identity: str = Field(..., min_length=1, description="Tree version/release.")
    unifrac_alpha: float = Field(
        default=1.0, description="Generalized-UniFrac exponent (engine uses 1.0)."
    )
    normalized: bool = Field(
        default=False, description="Engine uses unnormalized weighted UniFrac."
    )
    clade_names: tuple[str | None, ...] | None = Field(
        default=None,
        description="Optional named clade per edge (Latin name of the internal node).",
    )
    descendant_genera: tuple[tuple[str, ...], ...] | None = Field(
        default=None,
        description="Optional descendant genera per edge (the actionable taxonomic content).",
    )

    @field_validator("f_e", "b_e", "w_e", mode="after")
    @classmethod
    def _finite_1d(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            raise ValueError(f"TransportPlan flow array must be ndarray, got {type(v).__name__}.")
        if v.ndim != 1:
            raise ValueError(f"TransportPlan flow arrays must be 1D, got ndim={v.ndim}.")
        v64 = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v64).all():
            raise ValueError("TransportPlan flow arrays must be finite.")
        return v64

    @field_validator("b_e", mode="after")
    @classmethod
    def _branches_non_negative(cls, v: np.ndarray) -> np.ndarray:
        if (np.asarray(v, dtype=np.float64) < 0.0).any():
            raise ValueError("TransportPlan.b_e (branch lengths) must be non-negative.")
        return v

    @model_validator(mode="after")
    def _shapes_and_contribution(self) -> Self:
        n = self.f_e.shape[0]
        for name, arr in (
            ("b_e", self.b_e),
            ("w_e", self.w_e),
            ("root_child_mask", self.root_child_mask),
        ):
            if arr.shape[0] != n:
                raise ValueError(f"TransportPlan.{name} length {arr.shape[0]} != len(f_e)={n}.")
        if len(self.edge_ids) != n:
            raise ValueError(f"TransportPlan.edge_ids length {len(self.edge_ids)} != len(f_e)={n}.")
        # w_e == b_e * |f_e| (definitional).
        expected_w = self.b_e * np.abs(self.f_e)
        if float(np.abs(self.w_e - expected_w).max(initial=0.0)) > _CONTRIB_ATOL:
            raise ValueError(
                "TransportPlan: w_e must equal b_e*|f_e| (the W1-decomposition contribution)."
            )
        return self

    @property
    def total_w1(self) -> float:
        """The tree-Wasserstein distance W_1^T = sum_e w_e (the decomposition total)."""
        return float(np.sum(self.w_e))

    @property
    def conservation_residual(self) -> float:
        """|sum_{root-children} f_e|; must be ~0 by compositional closure."""
        return float(abs(np.sum(self.f_e[self.root_child_mask])))

    @property
    def n_edges(self) -> int:
        return int(self.f_e.shape[0])


# ---------------------------------------------------------------------------
# PopulationCoordinate
# ---------------------------------------------------------------------------


class PopulationCoordinate(BaseModel):
    r"""A sample's location in the UMAP-on-UniFrac "microbiome GPS" map.

    Exploratory only (mGPS 2024 caveat): the map uses feature selection and a
    trustworthiness score, and is **not** a classifier. ``out_of_map`` flags a
    query that lies far from every reference population (extrapolation).
    """

    model_config = _MODEL_CONFIG

    sample_id: str = Field(..., min_length=1)
    coordinates: tuple[float, ...] = Field(..., description="2- or 3-D embedding coordinates.")
    nearest_reference_population: str | None = Field(
        default=None,
        description="Nearest reference population label, or None when out of map.",
    )
    out_of_map: bool = Field(
        default=False,
        description="True when the query is far from all reference populations.",
    )
    embedding_method: Literal["umap_unifrac"] = Field(
        default="umap_unifrac",
        description="Map embedding method. UMAP-on-UniFrac only (no hyperbolic route).",
    )

    @field_validator("coordinates", mode="after")
    @classmethod
    def _coords_2_or_3d(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if len(v) not in (2, 3):
            raise ValueError(f"PopulationCoordinate.coordinates must be 2- or 3-D, got {len(v)}.")
        if not all(np.isfinite(v)):
            raise ValueError("PopulationCoordinate.coordinates must be finite.")
        return v
