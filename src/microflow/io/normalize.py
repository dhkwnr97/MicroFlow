r"""Compositional-data normalization: counts -> relative abundance -> CLR.

These are the *mathematical* transforms between the raw counts that a
sequencing pipeline emits and the representations that downstream models
expect. They are deliberately separated from the I/O readers so they can
be unit-tested as pure functions of typed concepts.

Mathematical conventions follow Aitchison (1986):

* Relative abundance is the simplex projection:

  .. math::

      p_i = \\frac{c_i + \\delta}{\\sum_j (c_j + \\delta)},

  where :math:`\\delta > 0` is a small additive pseudocount that handles
  exact zeros. Default ``delta = 0.5`` is the Aitchison-multiplicative
  replacement convention.

* Centered log-ratio is computed in the numerically stable form

  .. math::

      \\operatorname{clr}_i = \\ln(c_i + \\delta) - \\frac{1}{K}
      \\sum_j \\ln(c_j + \\delta),

  which avoids the double-precision-stressing ``log(sum(exp(...)))``
  formulation and gives bit-identical results across cohorts of any size.

* The relation between the two transforms is

  .. math::

      \\operatorname{clr}_i = \\ln p_i - \\frac{1}{K}\\sum_j \\ln p_j,

  i.e., CLR can be computed from relative abundances by subtracting the
  per-sample log-mean. We expose :func:`relative_abundance_to_clr` as a
  separate entry point for the case where the caller already has
  proportions and does not want to re-introduce a pseudocount.

A subtle correctness note. The CLR is defined over the *full* feature
space - including features that happen to have count zero in a given
sample. Long-format tables are sparse by convention (missing rows mean
zero count), so we pivot to wide for the computation and back to long
afterward. This avoids a silent bug where per-sample log-mean is taken
over only the observed features rather than the full space.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from microflow.concepts.transforms import CLRTransformed, RelativeAbundance

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from microflow.concepts.tables import ASVTable, OTUTable
# ===================================================================

__all__ = [
    "counts_to_clr",
    "counts_to_relative_abundance",
    "relative_abundance_to_clr",
]


_DEFAULT_PSEUDOCOUNT: Final[float] = 0.5
r"""Aitchison-multiplicative replacement default. See Lubbe et al. 2021 review."""


# ---------------------------------------------------------------------------
# Pseudocount validation (shared)
# ---------------------------------------------------------------------------


def _validate_pseudocount(pseudocount: float) -> float:
    r"""Validate the pseudocount as a strictly positive finite float."""
    if not np.isfinite(pseudocount):
        raise ValueError(f"pseudocount must be a finite positive float, got {pseudocount!r}.")
    if pseudocount <= 0.0:
        raise ValueError(
            f"pseudocount must be strictly positive, got {pseudocount!r}. "
            "A non-positive pseudocount does not handle the log(0) problem."
        )
    return float(pseudocount)


# ---------------------------------------------------------------------------
# counts -> relative abundance
# ---------------------------------------------------------------------------


def counts_to_relative_abundance(
    counts_concept: OTUTable | ASVTable,
    *,
    pseudocount: float = _DEFAULT_PSEUDOCOUNT,
) -> RelativeAbundance:
    r"""Compute per-sample relative abundance from raw counts.

    Applies :math:`p_i = (c_i + \\delta) / \\sum_j (c_j + \\delta)` per sample,
    over the full feature space.

    Args:
        counts_concept: An ``OTUTable`` or ``ASVTable`` of non-negative integer
            counts in long format.
        pseudocount: Additive constant :math:`\\delta` (default 0.5). Must be
            strictly positive.

    Returns:
        A :class:`RelativeAbundance` concept. The validator on that concept
        enforces sum-to-1 within ``atol = 1e-4``; this function is
        guaranteed to produce values that pass that check by construction.

    Raises:
        ValueError: If ``pseudocount`` is non-positive or non-finite.

    Numerical note:
        Computed in float64 regardless of input dtype. Pivoting to wide
        before normalization ensures sparse zero entries are included in the
        denominator (otherwise an all-zero sample would normalize to NaN).
    """
    delta = _validate_pseudocount(pseudocount)

    # Pivot to a dense (n_samples, n_features) matrix with zeros where the
    # long-format input had no row.
    wide_counts = counts_concept.to_wide().astype(np.float64)
    pseudo = wide_counts + delta
    per_sample_sum = pseudo.sum(axis=1)
    # ``per_sample_sum`` is strictly positive because pseudo > 0 everywhere.
    ra_wide = pseudo.div(per_sample_sum, axis=0)

    # Melt back to long format.
    ra_long = ra_wide.stack(future_stack=True).rename("relative_abundance").reset_index()
    ra_long.columns = ["sample_id", "feature_id", "relative_abundance"]
    return RelativeAbundance(abundance=ra_long)


# ---------------------------------------------------------------------------
# counts -> CLR
# ---------------------------------------------------------------------------


def counts_to_clr(
    counts_concept: OTUTable | ASVTable,
    *,
    pseudocount: float = _DEFAULT_PSEUDOCOUNT,
) -> CLRTransformed:
    r"""Compute centered log-ratio transform of raw counts.

    Uses the numerically stable formulation

    .. math::

        \\operatorname{clr}_i = \\ln(c_i + \\delta)
                                - \\frac{1}{K} \\sum_j \\ln(c_j + \\delta).

    Per-sample sum-to-zero of the output follows mathematically by
    construction and is also enforced by the
    :class:`microflow.concepts.transforms.CLRTransformed` validator with
    ``atol = 1e-4``.

    Args:
        counts_concept: An ``OTUTable`` or ``ASVTable`` of non-negative integer
            counts in long format.
        pseudocount: Additive constant :math:`\\delta` (default 0.5). Must be
            strictly positive.

    Returns:
        A :class:`CLRTransformed` concept carrying both the values and the
        pseudocount used (for downstream audits).

    Raises:
        ValueError: If ``pseudocount`` is non-positive or non-finite.
    """
    delta = _validate_pseudocount(pseudocount)

    wide_counts = counts_concept.to_wide().astype(np.float64)
    log_pseudo = np.log(wide_counts + delta)
    # Per-sample (per-row) mean of log-pseudo.
    log_geo_mean = log_pseudo.mean(axis=1)
    clr_wide = log_pseudo.sub(log_geo_mean, axis=0)

    clr_long = clr_wide.stack(future_stack=True).rename("clr_value").reset_index()
    clr_long.columns = ["sample_id", "feature_id", "clr_value"]
    return CLRTransformed(values=clr_long, pseudocount=delta)


# ---------------------------------------------------------------------------
# relative_abundance -> CLR (no re-pseudocount)
# ---------------------------------------------------------------------------


def relative_abundance_to_clr(
    relative_abundance: RelativeAbundance,
    *,
    pseudocount_for_zeros: float = 1e-9,
) -> CLRTransformed:
    r"""Compute CLR from an existing relative-abundance table.

    Distinct from :func:`counts_to_clr` because the input already lives on
    the simplex - we should not re-introduce a count-scale pseudocount.
    Instead, exact zeros (which the CLR is undefined for) are replaced by
    ``pseudocount_for_zeros`` *before* taking the log. The resulting
    distribution is then re-normalized to ensure it still sums to 1.

    The CLR formula simplifies to

    .. math::

        \\operatorname{clr}_i = \\ln p_i - \\frac{1}{K} \\sum_j \\ln p_j.

    Args:
        relative_abundance: An existing :class:`RelativeAbundance` concept.
        pseudocount_for_zeros: Replacement value for exact zeros (must be a
            small strictly-positive float; default 1e-9).

    Returns:
        A :class:`CLRTransformed` concept whose ``pseudocount`` field
        records the value used to replace zeros.

    Notes:
        The output is *not* a perfect round-trip of :func:`counts_to_clr`
        in general - the two paths use different zero-handling conventions
        (count-scale pseudocount vs. simplex-scale replacement). For
        round-trip-stable pipelines, prefer :func:`counts_to_clr` end-to-end.
    """
    eps = _validate_pseudocount(pseudocount_for_zeros)
    if eps >= 0.1:
        raise ValueError(
            f"pseudocount_for_zeros={eps} is unusually large for a simplex-scale "
            "replacement; expected something like 1e-6 to 1e-9. Cross-check the call."
        )

    wide = relative_abundance.to_wide()  # already float
    # Replace zeros with eps, then re-normalize so rows sum to 1.
    wide_safe = wide.where(wide > 0.0, eps)
    row_sums = wide_safe.sum(axis=1)
    wide_safe = wide_safe.div(row_sums, axis=0)

    log_p = np.log(wide_safe)
    log_geo_mean = log_p.mean(axis=1)
    clr_wide = log_p.sub(log_geo_mean, axis=0)

    clr_long = clr_wide.stack(future_stack=True).rename("clr_value").reset_index()
    clr_long.columns = ["sample_id", "feature_id", "clr_value"]
    return CLRTransformed(values=clr_long, pseudocount=eps)
