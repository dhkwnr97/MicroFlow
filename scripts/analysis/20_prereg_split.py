"""Discovery / validation split of Metalog studies for the pre-registration (PRD 9.4, run once before lock).

Unit of splitting: the study (all samples of a study go to the same half), because
studies are the strata of every test and the main source of heterogeneity.
Rule (PRD 6.3, relaxed on 2026-11-30 as approved by Han: "lenient, but statistically sound"):
a disease with >= 4 eligible studies (>= 5 cases and >= 5 controls each) has its
studies split at random into two halves, stratified by continent (seed 20261129):
within each continent the studies are shuffled and dealt alternately, the first deal
of each continent going to the half with fewer studies so far, so each half gets
>= 2 studies.  A study already assigned through another disease keeps its
assignment (diseases are processed from most to fewest studies).  Diseases with
exactly 3 studies go to discovery only (exploratory, with leave-one-study-out
stability); diseases with fewer than 3 studies are descriptive only.
Validity: every test is a within-study permutation test, which is valid for any
number of studies; the number of studies limits generalisation across cohorts,
not the type I error.
Balance (constrained re-randomisation, Morgan & Rubin 2012): 2,000 candidate
splits are drawn with the rule above and the one minimising
max_d |log(n_discovery_d / n_validation_d)| over split diseases is kept (first
candidate on ties), with each half holding >= 2 studies of every split disease
whenever some candidate allows it.  Only design information (study sizes,
continents) is used, never outcomes, so the choice cannot favour any result.

Output: <out>/prereg_split.tsv (study, half, diseases, n_samples) and a JSON
summary with the SHA-256 of the split table, to be quoted in the pre-registration.

Usage: python scripts/analysis/20_prereg_split.py --samples <selection.parquet> --out <dir> [--seed 20261129]
The selection table needs columns study_code, contrast, sample_alias.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def split(sel: pd.DataFrame, seed: int, *, n_candidates: int = 2000, **kw) -> pd.DataFrame:
    """Constrained re-randomisation over candidate splits (see module docstring)."""
    rng = np.random.default_rng(seed)
    best, best_key = None, None
    for i in range(n_candidates):
        cand = _split_once(sel, rng, **kw)
        roles = cand.attrs["roles"]
        per = (
            sel.merge(cand[["study_code", "half"]], on="study_code")
            .groupby(["contrast", "half"])
            .agg(st=("study_code", "nunique"), n=("sample_alias", "nunique"))
        )
        worst, few = 0.0, 0
        for d, r in roles.items():
            if r != "confirmatory (split)":
                continue
            nd = per.loc[(d, "discovery")] if (d, "discovery") in per.index else None
            nv = per.loc[(d, "validation")] if (d, "validation") in per.index else None
            if nd is None or nv is None:
                worst, few = np.inf, few + 1
                continue
            few += int(nd.st < 2) + int(nv.st < 2)
            worst = max(worst, abs(np.log(nd.n / nv.n)))
        key = (few, worst, i)
        if best_key is None or key < best_key:
            best, best_key = cand, key
    best.attrs["balance"] = {
        "candidates": n_candidates,
        "chosen": int(best_key[2]),
        "halves_with_lt2_studies": int(best_key[0]),
        "max_abs_log_size_ratio": float(best_key[1]),
    }
    return best


def _split_once(
    sel: pd.DataFrame,
    rng: np.random.Generator,
    *,
    min_split: int = 4,
    min_explore: int = 3,
    continent_col: str = "location_continent",
) -> pd.DataFrame:
    cont = (
        sel.groupby("study_code")[continent_col].agg(
            lambda x: x.mode().iat[0] if x.notna().any() else "unknown"
        )
        if continent_col in sel
        else pd.Series("unknown", index=sel.study_code.unique())
    )
    n_st = sel.groupby("contrast").study_code.nunique().sort_values(ascending=False, kind="stable")
    half: dict[str, str] = {}
    role: dict[str, str] = {}
    for d, k in n_st.items():
        studies = sorted(sel.loc[sel.contrast == d, "study_code"].unique())
        if k < min_explore:
            role[d] = "descriptive"
            continue
        if k < min_split:
            role[d] = "exploratory (discovery only)"
            for s in studies:
                half.setdefault(s, "discovery")
            continue
        role[d] = "confirmatory (split)"
        count = {"discovery": 0, "validation": 0}
        for s in studies:
            if s in half:
                count[half[s]] += 1
        for c in sorted({cont.get(s, "unknown") for s in studies}):
            todo = [s for s in studies if cont.get(s, "unknown") == c and s not in half]
            todo = [todo[i] for i in rng.permutation(len(todo))]
            first = min(count, key=lambda h: (count[h], h))
            order = [first, "validation" if first == "discovery" else "discovery"]
            for i, s in enumerate(todo):
                half[s] = order[i % 2]
                count[half[s]] += 1
    out = (
        sel.groupby("study_code")
        .agg(
            diseases=("contrast", lambda x: ";".join(sorted(set(x)))),
            n_samples=("sample_alias", "nunique"),
        )
        .reset_index()
    )
    out["continent"] = out.study_code.map(cont)
    out["half"] = out.study_code.map(half).fillna("descriptive")
    out.attrs["roles"] = role
    return out[["study_code", "half", "continent", "diseases", "n_samples"]].sort_values(
        "study_code"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args()
    sel = pd.read_parquet(a.samples)
    tab = split(sel, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "prereg_split.tsv"
    tab.to_csv(f, sep="\t", index=False)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    per = (
        sel.merge(tab[["study_code", "half"]], on="study_code")
        .groupby(["contrast", "half"])
        .agg(studies=("study_code", "nunique"), samples=("sample_alias", "nunique"))
        .reset_index()
    )
    (out / "prereg_split.json").write_text(
        json.dumps(
            {
                "seed": a.seed,
                "sha256": sha,
                "roles": tab.attrs["roles"],
                "balance": tab.attrs["balance"],
                "per_disease": per.to_dict(orient="records"),
            },
            indent=2,
        )
    )
    print(per.to_string(index=False))
    print("sha256", sha)


if __name__ == "__main__":
    main()
