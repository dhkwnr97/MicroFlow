r"""Compositional-data transforms: relative abundance, CLR, beta diversity.

Microbiome compositions live on the simplex - they sum to a constant per
sample and individual proportions are bounded in ``[0, 1]``. Naively passing
them through Euclidean ML pipelines produces invalid inferences because the
simplex is *not* a Euclidean vector space (Aitchison 1986). The transforms
defined here are the standard tools for getting compositional data into a
form where ratios and differences are meaningful.

* :class:`RelativeAbundance` - per-sample proportions in ``[0, 1]``. Sum to 1
  per sample (within ``atol = 1e-4`` to tolerate float32 accumulation).
* :class:`CLRTransformed` - the centered log-ratio transform of Aitchison.
  Maps the open simplex into Euclidean space. The CLR of a composition
  :math:`(p_1, \\dots, p_K)` is

  .. math::

      \\operatorname{clr}_k(p) = \\ln\\!\\left( \\frac{p_k}{g(p)} \\right), \\quad
      g(p) = \\left( \\prod_{k=1}^{K} p_k \\right)^{1/K}.

  By construction :math:`\\sum_k \\operatorname{clr}_k(p) = 0`. Strict
  positivity is required - a small additive ``pseudocount`` is stored on the
  concept so downstream code can audit which zero-handling convention was
  used.
* :class:`BetaDiversity` - pairwise sample-to-sample distance matrix.
  Symmetric, zero diagonal, non-negative.

References:
    Aitchison, J. (1986). *The Statistical Analysis of Compositional Data.*
    Lozupone, C. and Knight, R. (2005). UniFrac: a new phylogenetic method
    for comparing microbial communities.
"""

from __future__ import annotations

from typing import ClassVar, Final, Literal, Self

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

__all__ = [
    "BetaDiversity",
    "BetaDiversityMetric",
    "CLRTransformed",
    "RelativeAbundance",
]


# Tolerance for per-sample sum invariants.
#
# Justification:
#   - float32 IEEE-754 has ~7 decimal digits of precision; summing
#     O(10^3) proportions in (0, 1) accumulates roughly ~1e-4 error in the
#     worst case (Kahan summation would reduce this but pandas does not use it).
#   - float64 has ~15 decimal digits; the same sum accumulates ~1e-12.
#   - We pick 1e-4 to be safe for either dtype. Tighter checks belong in
#     individual algorithm tests, not at the concept boundary.
_SUM_INVARIANT_ATOL: Final[float] = 1e-4


# ---------------------------------------------------------------------------
# Shared config (reused across this module's DataFrame-backed concepts)
# ---------------------------------------------------------------------------


_DATAFRAME_CONCEPT_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)


_NUMPY_CONCEPT_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)


# ---------------------------------------------------------------------------
# RelativeAbundance
# ---------------------------------------------------------------------------


class _RelativeAbundanceSchema(pa.DataFrameModel):
    r"""Long-format relative-abundance table.

    Column constraints:
        sample_id: non-null str, no whitespace.
        feature_id: non-null str, no whitespace.
        relative_abundance: float in ``[0, 1]``, non-null.

    Composite primary key: ``(sample_id, feature_id)``.

    The per-sample-sum-to-1 constraint is *not* expressible at the column
    level; it is enforced by ``RelativeAbundance._sums_to_one`` after this
    schema passes.
    """

    sample_id: Series[str] = pa.Field(
        nullable=False,
        str_matches=r"^\S+$",
        description="Sample identifier; non-empty, no whitespace.",
    )
    feature_id: Series[str] = pa.Field(
        nullable=False,
        str_matches=r"^\S+$",
        description="Feature identifier; non-empty, no whitespace.",
    )
    relative_abundance: Series[float] = pa.Field(
        ge=0.0,
        le=1.0,
        nullable=False,
        description="Per-feature proportion in [0, 1].",
    )

    class Config:
        strict = True
        coerce = False
        unique: ClassVar[list[str]] = ["sample_id", "feature_id"]


def _validate_relative_abundance(df: pd.DataFrame) -> pd.DataFrame:
    r"""Run schema validation and the per-sample sum-to-1 invariant."""
    try:
        validated = _RelativeAbundanceSchema.validate(df, lazy=True)
    except (pa.errors.SchemaError, pa.errors.SchemaErrors) as exc:
        raise ValueError(f"RelativeAbundance schema violation:\n{exc!s}") from exc

    # Per-sample sum-to-1 invariant. Computed in float64 regardless of input
    # dtype to keep the tolerance check meaningful.
    per_sample_sum = validated.groupby("sample_id")["relative_abundance"].sum().astype(np.float64)
    deviations = (per_sample_sum - 1.0).abs()
    bad = deviations[deviations > _SUM_INVARIANT_ATOL]
    if len(bad) > 0:
        sample_report = {sid: float(per_sample_sum[sid]) for sid in bad.index}
        raise ValueError(
            "RelativeAbundance: per-sample relative_abundance must sum to 1.0 "
            f"(atol={_SUM_INVARIANT_ATOL}). Offending sample sums: {sample_report}."
        )
    return validated.copy(deep=True)


class RelativeAbundance(BaseModel):
    r"""Per-sample relative abundance, summing to 1 per sample.

    Long format with columns ``(sample_id, feature_id, relative_abundance)``.
    Sum-to-1 is enforced within ``atol = 1e-4``.

    Construct from raw counts via the helper in :mod:`microflow.io.normalize`
    rather than computing proportions ad hoc - the helper handles zero-sample
    edge cases (sample with all zeros, which has no defined proportion) and
    records the pseudocount used so the result can round-trip through CLR.
    """

    model_config = _DATAFRAME_CONCEPT_CONFIG

    abundance: pd.DataFrame = Field(
        ...,
        description=(
            "Long-format relative abundance: columns "
            "(sample_id, feature_id, relative_abundance in [0, 1]). "
            "Sum to 1 per sample within atol=1e-4."
        ),
    )

    @field_validator("abundance", mode="after")
    @classmethod
    def _validate(cls, v: pd.DataFrame) -> pd.DataFrame:
        return _validate_relative_abundance(v)

    def to_wide(self) -> pd.DataFrame:
        r"""Pivot to a deterministic ``samples x features`` matrix (float).

        Missing ``(sample_id, feature_id)`` rows fill with ``0.0``. Index
        and columns are sorted for deterministic hashing.
        """
        wide = self.abundance.pivot_table(
            index="sample_id",
            columns="feature_id",
            values="relative_abundance",
            fill_value=0.0,
            aggfunc="sum",
        )
        return wide.sort_index().sort_index(axis=1).astype(float)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.abundance["sample_id"].unique()))

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.abundance["feature_id"].unique()))

    @property
    def n_samples(self) -> int:
        return int(self.abundance["sample_id"].nunique())

    @property
    def n_features(self) -> int:
        return int(self.abundance["feature_id"].nunique())


# ---------------------------------------------------------------------------
# CLRTransformed
# ---------------------------------------------------------------------------


class _CLRSchema(pa.DataFrameModel):
    r"""Long-format CLR table.

    Unlike :class:`_RelativeAbundanceSchema`, CLR values are unbounded reals -
    a strongly informative feature can produce a large positive or negative
    value. So we do not constrain the value range; we only require finite,
    non-null floats. The per-sample sum-to-zero invariant is checked
    separately.
    """

    sample_id: Series[str] = pa.Field(
        nullable=False,
        str_matches=r"^\S+$",
    )
    feature_id: Series[str] = pa.Field(
        nullable=False,
        str_matches=r"^\S+$",
    )
    clr_value: Series[float] = pa.Field(nullable=False)

    class Config:
        strict = True
        coerce = False
        unique: ClassVar[list[str]] = ["sample_id", "feature_id"]


def _validate_clr(df: pd.DataFrame) -> pd.DataFrame:
    try:
        validated = _CLRSchema.validate(df, lazy=True)
    except (pa.errors.SchemaError, pa.errors.SchemaErrors) as exc:
        raise ValueError(f"CLRTransformed schema violation:\n{exc!s}") from exc

    # Reject non-finite values up-front - they will not be caught by Pandera's
    # column type check.
    if not np.isfinite(validated["clr_value"].values).all():
        raise ValueError(
            "CLRTransformed.values must contain only finite reals "
            "(no NaN, no inf). Did you forget to add a pseudocount before "
            "taking the log?"
        )

    # Per-sample sum-to-0 invariant (definitional property of CLR).
    per_sample_sum = validated.groupby("sample_id")["clr_value"].sum().astype(np.float64)
    deviations = per_sample_sum.abs()
    bad = deviations[deviations > _SUM_INVARIANT_ATOL]
    if len(bad) > 0:
        sample_report = {sid: float(per_sample_sum[sid]) for sid in bad.index}
        raise ValueError(
            "CLRTransformed: per-sample clr_value must sum to 0.0 by definition "
            f"(atol={_SUM_INVARIANT_ATOL}). Offending sample sums: {sample_report}."
        )
    return validated.copy(deep=True)


class CLRTransformed(BaseModel):
    r"""Centered Log-Ratio transformed compositional data (Aitchison 1986).

    The CLR is the standard map from the simplex to Euclidean space for
    compositional data analysis. Downstream Euclidean ML methods (LightGBM,
    PCA, neural networks) become valid on CLR-transformed compositions in a
    way they are not on raw proportions.

    Mathematical definition. For a strictly positive composition
    :math:`(p_1, \\dots, p_K)`,

    .. math::

        \\operatorname{clr}_k(p) = \\ln\\!\\left( \\frac{p_k}{g(p)} \\right),
        \\quad
        g(p) = \\left( \\prod_{j=1}^{K} p_j \\right)^{1/K}.

    Properties:
        - :math:`\\sum_k \\operatorname{clr}_k(p) = 0` per sample (definitional).
        - The map is *not* invertible from CLR alone (information about the
          total counts is lost). Round-trip CLR -> proportions requires
          knowing :math:`g(p)`.

    Zero handling. The log is undefined at zero, so a small pseudocount
    must be added to every count before normalization. The choice of
    pseudocount is biologically meaningful (Lubbe et al. 2021 review
    Bayesian-multiplicative replacement; we default to additive 0.5). The
    actual value used is stored on the concept so audits can recover it.
    """

    model_config = _DATAFRAME_CONCEPT_CONFIG

    values: pd.DataFrame = Field(
        ...,
        description=(
            "Long-format CLR values: columns (sample_id, feature_id, "
            "clr_value as float). Sum to 0 per sample within atol=1e-4."
        ),
    )
    pseudocount: float = Field(
        default=0.5,
        gt=0.0,
        description=(
            "Additive pseudocount applied to raw counts before CLR. "
            "Default 0.5 is the standard Aitchison-multiplicative choice."
        ),
    )

    @field_validator("values", mode="after")
    @classmethod
    def _validate(cls, v: pd.DataFrame) -> pd.DataFrame:
        return _validate_clr(v)

    def to_wide(self) -> pd.DataFrame:
        r"""Pivot to a deterministic ``samples x features`` matrix (float)."""
        # Missing pairs fill with 0.0 (CLR neutral value). This is the right
        # choice if downstream code treats absent features as "uninformative",
        # not "absent" - because absent in CLR is undefined.
        wide = self.values.pivot_table(
            index="sample_id",
            columns="feature_id",
            values="clr_value",
            fill_value=0.0,
            aggfunc="sum",
        )
        return wide.sort_index().sort_index(axis=1).astype(float)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.values["sample_id"].unique()))

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.values["feature_id"].unique()))

    @property
    def n_samples(self) -> int:
        return int(self.values["sample_id"].nunique())

    @property
    def n_features(self) -> int:
        return int(self.values["feature_id"].nunique())


# ---------------------------------------------------------------------------
# BetaDiversity
# ---------------------------------------------------------------------------


BetaDiversityMetric = Literal[
    "bray_curtis",
    "jaccard",
    "weighted_unifrac",
    "unweighted_unifrac",
    "jensen_shannon",
    "euclidean",
    "aitchison",
    "poincare",
]
"""Sample-to-sample distance metric. Names follow QIIME 2 / scikit-bio.

* ``bray_curtis``: classic ecological dissimilarity in ``[0, 1]``.
* ``jaccard``: presence/absence Jaccard.
* ``weighted_unifrac``, ``unweighted_unifrac``: phylogenetically aware,
  the standard for 16S.
* ``jensen_shannon``: information-theoretic (symmetric KL).
* ``euclidean``: in CLR or embedding space.
* ``aitchison``: Euclidean in CLR space, by another name.
* ``poincare``: hyperbolic distance in the Poincare-ball embedding.
"""

_SYMMETRY_ATOL: Final[float] = 1e-10  # essentially exact for float64
_DIAGONAL_ATOL: Final[float] = 1e-10


class BetaDiversity(BaseModel):
    r"""Pairwise sample-to-sample distance matrix.

    Stored as a dense ``(n, n)`` float64 array alongside the sample IDs. The
    matrix is enforced symmetric, non-negative, and zero on the diagonal.

    Why not a long-format DataFrame? Because beta-diversity matrices are
    consumed by sklearn-style methods (PCoA, MDS, persistent homology on
    co-occurrence networks) that expect a dense square array. Storing it
    densely avoids a O(n^2) round-trip on every consumption.
    """

    model_config = _NUMPY_CONCEPT_CONFIG

    sample_ids: tuple[str, ...] = Field(
        ...,
        description="Sample identifiers, ordered to match the rows/columns of ``distances``.",
    )
    distances: np.ndarray = Field(
        ...,
        description=(
            "Symmetric (n, n) distance matrix. Non-negative; zero diagonal; "
            "finite. float64 enforced for downstream numerical stability."
        ),
    )
    metric: BetaDiversityMetric = Field(
        ...,
        description="Name of the distance metric the matrix was computed under.",
    )

    @field_validator("sample_ids", mode="after")
    @classmethod
    def _ids_non_empty_and_unique(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(v) == 0:
            raise ValueError("BetaDiversity.sample_ids must be non-empty.")
        if len(set(v)) != len(v):
            raise ValueError("BetaDiversity.sample_ids must be unique.")
        for sid in v:
            if not sid or any(ch.isspace() for ch in sid):
                raise ValueError(
                    f"BetaDiversity.sample_ids: invalid id {sid!r} (empty or contains whitespace)."
                )
        return v

    @field_validator("distances", mode="after")
    @classmethod
    def _distances_well_formed(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            raise ValueError(
                f"BetaDiversity.distances must be a numpy.ndarray, got {type(v).__name__}."
            )
        if v.ndim != 2 or v.shape[0] != v.shape[1]:
            raise ValueError(
                f"BetaDiversity.distances must be a square 2D matrix, got shape {v.shape}."
            )
        # Promote to float64 for numerically robust downstream arithmetic.
        v64 = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v64).all():
            raise ValueError("BetaDiversity.distances must contain only finite values.")
        if (v64 < 0.0).any():
            raise ValueError("BetaDiversity.distances must be non-negative.")
        return v64

    @model_validator(mode="after")
    def _shape_diag_and_symmetry(self) -> Self:
        n = len(self.sample_ids)
        if self.distances.shape != (n, n):
            raise ValueError(
                f"BetaDiversity.distances shape {self.distances.shape} does not match "
                f"len(sample_ids)={n}."
            )
        diag_max = float(np.abs(np.diag(self.distances)).max())
        if diag_max > _DIAGONAL_ATOL:
            raise ValueError(
                f"BetaDiversity.distances diagonal must be ~0; got max|diag|={diag_max:.3e}."
            )
        asym_max = float(np.abs(self.distances - self.distances.T).max())
        if asym_max > _SYMMETRY_ATOL:
            raise ValueError(
                f"BetaDiversity.distances must be symmetric; got max|D - D.T|={asym_max:.3e}."
            )
        return self

    @property
    def n_samples(self) -> int:
        return len(self.sample_ids)

    def as_dataframe(self) -> pd.DataFrame:
        r"""Return the distance matrix wrapped as a ``pd.DataFrame`` for inspection."""
        return pd.DataFrame(
            self.distances,
            index=list(self.sample_ids),
            columns=list(self.sample_ids),
        )
