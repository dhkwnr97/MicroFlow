"""Medication exposure from Anatomical Therapeutic Chemical (ATC) codes.

Drugs are a major, often dominant, confounder of disease-microbiome contrasts
(Forslund et al. 2015 for metformin; Imhann et al. 2016 and Jackson et al. 2016
for proton-pump inhibitors; Maier et al. 2018 for non-antibiotic drugs; Vich
Vila et al. 2020 for a population-wide survey).  We encode exposure to a small
pre-specified set of drug groups as 0/1 flags.

Coding rule (important for honest adjustment):
* 1   the sample's medication field lists an ATC code under the group prefix;
* 0   medication *was recorded* for the sample (``recorded`` mask) and no such
      code is listed;
* NaN medication was not recorded.

ATC prefixes are matched hierarchically, so ``A02BC`` covers every PPI
(A02BC01 omeprazole ... A02BC06 dexlansoprazole) and ``J01`` every systemic
antibacterial.  Free-text drug names are not parsed; supply ATC-coded fields.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

#: Pre-specified drug groups (ATC prefix lists).
ATC_GROUPS: dict[str, list[str]] = {
    "ppi": ["A02BC"],  # proton-pump inhibitors
    "antibiotic": ["J01"],  # systemic antibacterials
    "metformin": ["A10BA02"],
    "other_antidiabetic": [
        "A10A",
        "A10BB",
        "A10BD",
        "A10BF",
        "A10BG",
        "A10BH",
        "A10BJ",
        "A10BK",
        "A10BX",
    ],
    "laxative": ["A06A"],
    "statin": ["C10AA"],
    "aminosalicylate": ["A07EC"],  # e.g. mesalazine
    "corticosteroid_systemic": ["H02AB"],
    "immunosuppressant": ["L04A"],
    "dopaminergic": ["N04B"],  # levodopa, dopamine agonists, MAO-B inhibitors
    "opioid": ["N02A"],
    "antidepressant": ["N06A"],
}

_CODE = r"([A-Z]\d{2}(?:[A-Z]{1,2}(?:\d{2})?)?)"
_ATC_TAGGED = re.compile(r"\bATC\s+" + _CODE + r"\b")
_ATC_BARE = re.compile(r"\b" + _CODE + r"\b")


def parse_atc(value) -> set[str]:
    """ATC codes in a field such as 'ATC A02; ATC A02BC; ATC A02BC01; Omeprazole'.

    When the field tags codes with 'ATC ', only tagged codes are taken, so free
    text such as 'vitamin B12' is never mistaken for a code.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    s = str(value)
    rx = _ATC_TAGGED if "ATC" in s else _ATC_BARE
    return {m.group(1) for m in rx.finditer(s)}


def atc_flags(
    meta: pd.DataFrame,
    column: str = "medication_with_parents",
    *,
    groups: dict[str, list[str]] | None = None,
    recorded: pd.Series | np.ndarray | None = None,
    sample_column: str | None = None,
) -> pd.DataFrame:
    """0/1/NaN drug-group flags per sample (see module docstring for the coding rule).

    recorded: boolean mask saying for which samples medication was ascertained.
        Default: rows whose ``available_info`` mentions 'medication' when that
        column exists (the Metalog convention), else rows with a non-empty field.
    """
    groups = groups or ATC_GROUPS
    idx = meta[sample_column] if sample_column else meta.index
    codes = (
        meta[column].map(parse_atc)
        if column in meta
        else pd.Series([set()] * len(meta), index=meta.index)
    )
    if recorded is None:
        if "available_info" in meta:
            recorded = (
                meta["available_info"].astype(str).str.contains("medication", case=False, na=False)
            )
        else:
            recorded = (
                meta[column].notna() if column in meta else pd.Series(False, index=meta.index)
            )
    rec = np.asarray(recorded, dtype=bool) | codes.map(bool).to_numpy()
    out = {}
    for g, prefixes in groups.items():
        hit = codes.map(lambda cs, p=tuple(prefixes): any(c.startswith(p) for c in cs)).to_numpy()
        v = hit.astype(float)
        v[~rec] = np.nan
        out[f"drug_{g}"] = v
    return pd.DataFrame(out, index=np.asarray(idx))


def exposure_table(flags: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Per-group (e.g. case/control within each study) exposure prevalence among recorded samples."""
    rows = []
    for g, sub in flags.groupby(np.asarray(groups)):
        for c in flags.columns:
            v = sub[c]
            rows.append(
                {
                    "group": g,
                    "drug": c,
                    "n_recorded": int(v.notna().sum()),
                    "n_exposed": int((v == 1).sum()),
                    "fraction_exposed": float(v.mean()) if v.notna().any() else np.nan,
                }
            )
    return pd.DataFrame(rows)
