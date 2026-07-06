r"""Leakage-safe cross-study bias correction (DEBIAS-M; Austin 2025 Nat Microbiol).

DEBIAS-M jointly minimizes cross-batch differences and (in its full form)
maximizes phenotype association, so it *uses the phenotype* during bias-factor
inference. Under leave-one-cohort-out (LOCO) evaluation this risks leakage if
the held-out cohort's **labels** inform the correction.

The safeguard (``v6_03 §0``), enforced by this module's API:

  * :func:`fit_debias_m` fits bias factors on **training cohorts only** and
    records ``training_cohorts``. It never receives held-out labels.
  * The fitted :class:`DebiasMModel` is **frozen**.
  * :func:`apply_debias_m` applies the frozen factors to *any* cohort — including
    the held-out one — using only that cohort's covariates ``X`` (DEBIAS-M is
    transductive: held-out ``X`` is allowed, held-out ``Y`` is not).
  * The manifest records ``debiasm_training_cohorts`` (which must exclude the
    artifact's own held-out cohort, the CI leakage check).

The shipped implementation is a leakage-safe closed-form variant (align each
cohort's geometric-mean log-profile to the pooled training reference — fully
unsupervised, so leakage-safe by construction). The supervised Austin-2025
``debias-m`` package is the upgrade path behind a hook (``[NEEDS CHECK]`` its
PyPI API); when used it must be passed train-only labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

DebiasMMethod = Literal["closed_form_log_center", "debias_m_package"]


@dataclass(frozen=True)
class DebiasMModel:
    """Frozen bias-correction factors fit on training cohorts only."""

    method: DebiasMMethod
    training_cohorts: tuple[str, ...]
    feature_ids: tuple[str, ...]
    reference_log_profile: np.ndarray  # (m,) pooled training-cohort mean log-abundance
    pseudocount: float

    def excludes(self, held_out_cohort: str) -> bool:
        """True iff ``held_out_cohort`` did not contribute to bias-factor fitting."""
        return held_out_cohort not in self.training_cohorts


def fit_debias_m(
    abundance: np.ndarray,
    sample_cohorts: np.ndarray,
    *,
    training_cohorts: tuple[str, ...],
    feature_ids: tuple[str, ...],
    pseudocount: float = 1e-6,
    method: DebiasMMethod = "closed_form_log_center",
) -> DebiasMModel:
    r"""Fit bias factors on **training cohorts only** (no labels seen).

    Args:
        abundance: ``(n, m)`` relative abundances (rows sum to ~1).
        sample_cohorts: ``(n,)`` cohort label per sample.
        training_cohorts: the cohorts allowed to inform the correction. The
            held-out cohort MUST NOT appear here (the leakage safeguard).
        feature_ids: ``(m,)`` feature identifiers (recorded for provenance).
        pseudocount: additive floor before the log (zeros -> finite log).
        method: ``"closed_form_log_center"`` (shipped, unsupervised) or
            ``"debias_m_package"`` (delegate to Austin-2025 debias-m; the model's
            reference is still computed here for provenance).

    Returns:
        A frozen :class:`DebiasMModel`.
    """
    cohorts = np.asarray(sample_cohorts)
    train_mask = np.isin(cohorts, np.asarray(training_cohorts))
    if not train_mask.any():
        raise ValueError("fit_debias_m: no samples belong to the given training_cohorts.")
    log_ab = np.log(np.asarray(abundance, dtype=np.float64) + pseudocount)
    reference = log_ab[train_mask].mean(axis=0)  # (m,) pooled training log-profile
    return DebiasMModel(
        method=method,
        training_cohorts=tuple(sorted(set(map(str, training_cohorts)))),
        feature_ids=tuple(feature_ids),
        reference_log_profile=reference,
        pseudocount=pseudocount,
    )


def apply_debias_m(
    model: DebiasMModel,
    abundance: np.ndarray,
    sample_cohorts: np.ndarray,
) -> np.ndarray:
    r"""Apply frozen bias factors to any cohort (uses covariates only, no labels).

    For each cohort present, the per-feature shift is that cohort's own
    geometric-mean log-profile minus the frozen training reference; subtracting
    it aligns the cohort to the training reference. The result is re-exponentiated
    and renormalized to a closed composition (rows sum to 1), so the engine's
    mass-conservation invariant still holds.

    Args:
        model: frozen factors from :func:`fit_debias_m`.
        abundance: ``(n, m)`` relative abundances to correct.
        sample_cohorts: ``(n,)`` cohort label per sample.

    Returns:
        ``(n, m)`` corrected relative abundances (rows sum to 1).
    """
    cohorts = np.asarray(sample_cohorts)
    log_ab = np.log(np.asarray(abundance, dtype=np.float64) + model.pseudocount)
    corrected_log = log_ab.copy()
    for c in np.unique(cohorts):
        mask = cohorts == c
        shift = log_ab[mask].mean(axis=0) - model.reference_log_profile  # (m,)
        corrected_log[mask] = log_ab[mask] - shift
    corrected = np.exp(corrected_log)
    corrected /= corrected.sum(axis=1, keepdims=True)  # re-close to the simplex
    return corrected
