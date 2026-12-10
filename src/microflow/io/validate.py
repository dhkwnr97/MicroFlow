"""Plain-language checks of a profile set before analysis.

``validate(profiles)`` returns a list of :class:`Issue`.  Errors mean the
analysis would be wrong or impossible (negative or non-finite values, samples
whose abundances add up to more than 1, empty samples, repeated sample names);
warnings point at things a biologist should look at (taxa never observed,
very sparse samples, samples without metadata, a guessed percentage or count
scale).  Whether enough of each sample can be placed on the tree is checked
later, after placement.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from microflow.io.profiles import ProfileSet

__all__ = ["Issue", "validate", "has_errors"]

READER_COLUMNS = ("unclassified_fraction", "eukaryote_fraction")


class Issue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    suggestion: str = ""


def _examples(names, k: int = 3) -> str:
    names = [str(n) for n in names]
    s = ", ".join(names[:k])
    return s + (", ..." if len(names) > k else "")


def has_errors(issues: list[Issue]) -> bool:
    return any(i.severity == "error" for i in issues)


def validate(
    profiles: ProfileSet, *, include_reader_warnings: bool = True, min_features: int = 10
) -> list[Issue]:
    """Check a ProfileSet; see the module docstring for the list of checks."""
    issues: list[Issue] = []
    X = np.asarray(profiles.X, dtype=float)
    sids = profiles.samples.index.astype(str)
    fids = (
        profiles.features["feature_id"].astype(str) if "feature_id" in profiles.features else None
    )
    src = profiles.source or {}
    n, p = X.shape
    if n == 0:
        issues.append(
            Issue(
                severity="error",
                code="no_samples",
                message="The table contains no samples.",
                suggestion="Check that the file holds one column (or row) per sample.",
            )
        )
    if p == 0:
        issues.append(
            Issue(
                severity="error",
                code="no_features",
                message="The table contains no taxa.",
                suggestion="Check that the file holds abundance rows for taxa.",
            )
        )
    if n == 0 or p == 0:
        return issues
    finite = np.isfinite(X)
    if not finite.all():
        bad = np.flatnonzero(~finite.all(axis=1))
        issues.append(
            Issue(
                severity="error",
                code="non_finite_values",
                message=f"{int((~finite).sum())} value(s) are missing or infinite (samples {_examples(sids[bad])}).",
                suggestion="Replace empty or infinite cells by 0 (taxon not detected) or by the measured value.",
            )
        )
    Xf = np.where(finite, X, 0.0)
    if (Xf < 0).any():
        bad = np.flatnonzero((Xf < 0).any(axis=1))
        issues.append(
            Issue(
                severity="error",
                code="negative_values",
                message=f"{int((Xf < 0).sum())} value(s) are negative (samples {_examples(sids[bad])}); abundances "
                "cannot be negative.",
                suggestion="Use the profiler's raw output, not a transformed table (log, CLR or z-scores).",
            )
        )
    sums = Xf.sum(axis=1)
    over = np.flatnonzero(sums > 1.01)
    if over.size:
        issues.append(
            Issue(
                severity="error",
                code="row_sum_above_one",
                message=f"In {over.size} sample(s) the abundances add up to more than 1 (largest {sums.max():.3g}; "
                f"e.g. {_examples(sids[over])}). Each read can only be counted once.",
                suggestion="The table probably lists several taxonomic ranks at once (e.g. genus and species rows), "
                "or presence/absence values. Export only the most detailed rank, or relative abundances.",
            )
        )
    empty = np.flatnonzero(sums <= 0)
    if empty.size:
        issues.append(
            Issue(
                severity="warning",
                code="empty_samples",
                message=f"{empty.size} sample(s) contain no classified taxa at all (e.g. {_examples(sids[empty])}); "
                "they will be left out of the analysis.",
                suggestion="These are often failed sequencing runs; check their profiles if you expected data.",
            )
        )
    if sids.has_duplicates:
        dup = sids[sids.duplicated()].unique()
        issues.append(
            Issue(
                severity="error",
                code="duplicate_sample_ids",
                message=f"{len(dup)} sample name(s) occur more than once (e.g. {_examples(dup)}).",
                suggestion="Give every sample a unique name (for re-sequenced samples, merge or keep one run).",
            )
        )
    if fids is not None and fids.duplicated().any():
        dup = fids[fids.duplicated()].unique()
        issues.append(
            Issue(
                severity="error",
                code="duplicate_feature_ids",
                message=f"{len(dup)} taxon name(s) occur more than once (e.g. {_examples(dup)}).",
                suggestion="Add the duplicated rows together or give them distinct names.",
            )
        )
    never = np.flatnonzero(~(Xf > 0).any(axis=0))
    if never.size:
        names = fids.iloc[never] if fids is not None else never
        issues.append(
            Issue(
                severity="warning",
                code="unobserved_features",
                message=f"{never.size} of {p} taxa are never observed in any sample (e.g. {_examples(names)}).",
                suggestion="Nothing to do: they are ignored. They often come from merging tables of different studies.",
            )
        )
    rich = (Xf > 0).sum(axis=1)
    sparse = np.flatnonzero((rich < min_features) & (sums > 0))
    if sparse.size:
        issues.append(
            Issue(
                severity="warning",
                code="low_richness_samples",
                message=f"{sparse.size} sample(s) contain fewer than {min_features} taxa (e.g. "
                f"{_examples(sids[sparse])}); gut metagenomes usually contain more than 50.",
                suggestion="Check sequencing depth of these samples; very shallow samples add noise.",
            )
        )
    meta = profiles.samples.drop(
        columns=[c for c in READER_COLUMNS if c in profiles.samples.columns]
    )
    md = src.get("metadata") or {}
    if "n_missing_metadata" not in md:
        if meta.shape[1] == 0:
            issues.append(
                Issue(
                    severity="warning",
                    code="missing_metadata",
                    message="No sample information (metadata) was given, so samples cannot be grouped.",
                    suggestion="Provide a metadata table with one row per sample (e.g. --metadata samples.csv).",
                )
            )
        else:
            none = np.flatnonzero(meta.isna().all(axis=1).to_numpy())
            if none.size:
                issues.append(
                    Issue(
                        severity="warning",
                        code="missing_metadata",
                        message=f"{none.size} sample(s) have no metadata (e.g. {_examples(sids[none])}).",
                        suggestion="Add rows for these samples to the metadata table or check their names.",
                    )
                )
    elif md.get("n_missing_metadata"):
        issues.append(
            Issue(
                severity="warning",
                code="missing_metadata",
                message=f"{md['n_missing_metadata']} sample(s) have no row in the metadata table; they cannot be "
                "assigned to a group.",
                suggestion="Check that the sample names in the metadata match the profile table exactly.",
            )
        )
    if src.get("scale_inferred") and src.get("value_scale") == "percent":
        issues.append(
            Issue(
                severity="warning",
                code="percent_scale",
                message=f"The values looked like percentages (largest {src.get('raw_max_value', float('nan')):.3g}), "
                "so MicroFlow divided them by 100.",
                suggestion="If your values are not percentages, convert them to fractions or counts first.",
            )
        )
    if src.get("scale_inferred") and src.get("value_scale") == "counts":
        issues.append(
            Issue(
                severity="warning",
                code="counts_scale",
                message="The values looked like read counts, so each sample was divided by its total.",
                suggestion="If your values are already relative abundances, check the file for very large numbers.",
            )
        )
    if "unclassified_fraction" in profiles.samples:
        u = profiles.samples["unclassified_fraction"].to_numpy(dtype=float)
        hi = np.flatnonzero(u > 0.5)
        if hi.size:
            issues.append(
                Issue(
                    severity="warning",
                    code="high_unclassified",
                    message=f"In {hi.size} sample(s) more than half of the reads are unclassified (e.g. "
                    f"{_examples(sids[hi])}).",
                    suggestion="Results describe only the classified part; check these samples for host DNA or "
                    "low quality.",
                )
            )
    if include_reader_warnings:
        seen = {i.message for i in issues}
        for w in src.get("warnings", []) or []:
            if w in seen or ("no row in the metadata" in w and md.get("n_missing_metadata")):
                continue
            issues.append(Issue(severity="warning", code="reader_warning", message=str(w)))
    return issues
