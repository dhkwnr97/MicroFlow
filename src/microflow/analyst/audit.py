r"""30-sample literature-concordance audit for the LLM-as-Analyst.

Per ``v5_08`` M7 failure-mode 3, the Analyst layer must be release-gated
on a 30-sample audit of its literature-grounded claims against a
hand-curated gold standard. The gold standard is a CSV of
``(analyst_output_id, claim_pmid, claim_text, gold_label)`` rows where
``gold_label`` is one of:

* ``"concordant"``   -- the Analyst's claim is supported by the cited PMID.
* ``"discordant"``  -- the Analyst's claim contradicts the cited PMID.
* ``"unsupported"`` -- the PMID does not actually address the claim.
* ``"unverifiable"`` -- the gold-standard reviewer could not decide.

For the audit we count ``"concordant"`` as a success and everything else
as a failure. The point estimate is the binomial proportion of
concordant claims; the 95 percent CI is the **Clopper-Pearson exact
interval** (not the Wald approximation, because n=30 is small enough that
Wald is markedly miscalibrated).

Release gate: the *lower bound* of the 95 percent CI must be at least
``RELEASE_THRESHOLD = 0.80``. (Point estimate >= 0.80 alone is insufficient
because the lower bound at n=30 can still be in the 0.50s.)

This file is intentionally LLM-free: we never call an Analyst here; the
audit consumes pre-recorded outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import pandas as pd
from scipy.stats import beta as _beta_dist

__all__ = [
    "AUDIT_MIN_SAMPLE_SIZE",
    "RELEASE_THRESHOLD",
    "ConcordanceAuditResult",
    "audit_literature_concordance",
    "load_gold_standard_csv",
]


RELEASE_THRESHOLD: Final[float] = 0.80
r"""Release-gating lower-bound of the 95 percent CI (``v5_08`` M7)."""

AUDIT_MIN_SAMPLE_SIZE: Final[int] = 30
r"""Minimum gold-standard sample count for a meaningful audit."""

GoldLabel = Literal["concordant", "discordant", "unsupported", "unverifiable"]


@dataclass(frozen=True)
class ConcordanceAuditResult:
    r"""Result of a literature-concordance audit run.

    Attributes:
        n_total: Total number of audited claims.
        n_concordant: Number of claims marked ``"concordant"``.
        concordance_rate: ``n_concordant / n_total`` -- point estimate.
        ci_low: Lower bound of the Clopper-Pearson 95 percent CI.
        ci_high: Upper bound of the Clopper-Pearson 95 percent CI.
        release_block: True iff ``ci_low < RELEASE_THRESHOLD`` or
            ``n_total < AUDIT_MIN_SAMPLE_SIZE``. The release pipeline
            should refuse to publish a build when this is True.
        breakdown: Counts of every gold label observed
            (concordant / discordant / unsupported / unverifiable).
    """

    n_total: int
    n_concordant: int
    concordance_rate: float
    ci_low: float
    ci_high: float
    release_block: bool
    breakdown: dict[GoldLabel, int]


def _clopper_pearson_interval(
    n_success: int, n_total: int, *, alpha: float = 0.05
) -> tuple[float, float]:
    r"""Exact two-sided Clopper-Pearson interval for a binomial proportion.

    Uses the Beta-distribution duality:

        lower = Beta_inv(alpha/2,     n_success,     n_total - n_success + 1)
        upper = Beta_inv(1 - alpha/2, n_success + 1, n_total - n_success)

    with the boundary conventions lower(0) = 0 and upper(n) = 1.
    """
    if n_total <= 0:
        return (0.0, 1.0)
    if n_success == 0:
        lower = 0.0
    else:
        lower = float(_beta_dist.ppf(alpha / 2.0, n_success, n_total - n_success + 1))
    if n_success == n_total:
        upper = 1.0
    else:
        upper = float(_beta_dist.ppf(1.0 - alpha / 2.0, n_success + 1, n_total - n_success))
    return lower, upper


def load_gold_standard_csv(path: str | Path) -> pd.DataFrame:
    r"""Read a gold-standard CSV with the expected schema.

    Required columns:
        analyst_output_id: str
        claim_pmid: int
        claim_text: str
        gold_label: one of {concordant, discordant, unsupported, unverifiable}

    Args:
        path: Path to the CSV.

    Returns:
        Validated DataFrame.

    Raises:
        ValueError: missing required columns or unknown gold-label values.
    """
    df = pd.read_csv(path)
    required = {"analyst_output_id", "claim_pmid", "claim_text", "gold_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"load_gold_standard_csv: missing columns {sorted(missing)} in {path}.")
    valid_labels = {"concordant", "discordant", "unsupported", "unverifiable"}
    bad = set(df["gold_label"].astype(str).unique()) - valid_labels
    if bad:
        raise ValueError(
            f"load_gold_standard_csv: unknown gold_label values {sorted(bad)} in {path}. "
            f"Expected one of {sorted(valid_labels)}."
        )
    return df


def audit_literature_concordance(
    gold_standard: pd.DataFrame,
) -> ConcordanceAuditResult:
    r"""Run the v5 M7 audit on a gold-standard DataFrame.

    Args:
        gold_standard: Output of :func:`load_gold_standard_csv` (or any
            DataFrame with the same schema).

    Returns:
        :class:`ConcordanceAuditResult`.
    """
    n_total = len(gold_standard)
    labels = gold_standard["gold_label"].astype(str)
    breakdown: dict[GoldLabel, int] = {
        "concordant": int((labels == "concordant").sum()),
        "discordant": int((labels == "discordant").sum()),
        "unsupported": int((labels == "unsupported").sum()),
        "unverifiable": int((labels == "unverifiable").sum()),
    }
    n_concordant = breakdown["concordant"]
    rate = n_concordant / n_total if n_total > 0 else 0.0
    ci_low, ci_high = _clopper_pearson_interval(n_concordant, n_total, alpha=0.05)
    release_block = (n_total < AUDIT_MIN_SAMPLE_SIZE) or (ci_low < RELEASE_THRESHOLD)
    return ConcordanceAuditResult(
        n_total=n_total,
        n_concordant=n_concordant,
        concordance_rate=rate,
        ci_low=ci_low,
        ci_high=ci_high,
        release_block=release_block,
        breakdown=breakdown,
    )
