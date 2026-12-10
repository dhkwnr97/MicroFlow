"""Metalog disease atlas: discovery, validation or exploratory full-data runs (PRD T4.1-T4.3).

Primary analysis: study strata only (S1-S4).  Sensitivity analyses:
  --adjust demo   age, sex, BMI, log10 read depth (S6; per-study complete covariates)
  --adjust drugs  demo + ATC drug groups PPI, antibiotic, metformin, laxative (S8)
  --adjust load   demo + log10 predicted microbial load (S7; circular, see confounders.load)

Usage:
  python scripts/analysis/30_atlas.py --interim microflow_data/interim/metalog_2026-11-29 \
      --split docs/v2/prereg/prereg_split.tsv --half discovery --out runs/atlas_discovery
  (--half all ignores the split and is labelled EXPLORATORY in the manifest)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.api import run
from microflow.atlas import build_atlas
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.confounders import atc_flags, depth_covariate, load_covariate
from microflow.confounders.load import read_metalog_depth
from microflow.io.profiles import ProfileSet

SHORT = {
    "colorectal cancer": "CRC",
    "Parkinson's disease": "PD",
    "Crohn's disease": "CD",
    "ulcerative colitis": "UC",
    "type 2 diabetes": "T2D",
    "adenoma": "adenoma",
    "Clostridium difficile infection": "CDI",
    "HIV": "HIV",
}
ADJUST = {
    "none": [],
    "demo": ["age_years", "sex", "bmi", "log10_reads"],
    "drugs": [
        "age_years",
        "sex",
        "bmi",
        "log10_reads",
        "drug_ppi",
        "drug_antibiotic",
        "drug_metformin",
        "drug_laxative",
    ],
    "load": ["age_years", "sex", "bmi", "log10_reads", "log10_load_predicted"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", required=True)
    ap.add_argument("--split")
    ap.add_argument("--half", choices=["discovery", "validation", "all"], required=True)
    ap.add_argument("--adjust", choices=list(ADJUST), default="none")
    ap.add_argument("--diseases", nargs="*", default=list(SHORT))
    ap.add_argument("--min-studies", type=int, default=3)
    ap.add_argument("--B", type=int, default=9999)
    ap.add_argument("--data", default="microflow_data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    d = Path(a.interim)
    s = pd.read_parquet(d / "selection.parquet")
    s = s[s.has_profile & s.contrast.isin(a.diseases)]
    if a.half != "all":
        sp = pd.read_csv(a.split, sep="\t")
        s = s[s.study_code.isin(sp.loc[sp.half == a.half, "study_code"])]
    keep = [
        x for x in a.diseases if s.loc[s.contrast == x, "study_code"].nunique() >= a.min_studies
    ]
    s = s[s.contrast.isin(keep)]
    samp = s.drop_duplicates("sample_alias").set_index("sample_alias")
    cov = samp[["study_code", "age_years", "sex", "bmi"]].copy()
    cov["age_years"] = pd.to_numeric(cov["age_years"], errors="coerce")
    cov["bmi"] = pd.to_numeric(cov["bmi"], errors="coerce")
    raw = Path(a.data) / "raw" / "metalog" / "Taxonomic_Profiles"
    cov["log10_reads"] = depth_covariate(
        read_metalog_depth(next(raw.glob("human_read_counts_*.tsv.gz"))), cov.index
    )
    cov["log10_load_predicted"] = load_covariate(samp["mlp_load"], cov.index)
    cov = cov.join(atc_flags(samp))
    for x in keep:
        cov["status::" + SHORT[x]] = (
            s[s.contrast == x].set_index("sample_alias").label.reindex(cov.index)
        )
    prof = pd.read_parquet(d / "profiles_sgb_long.parquet")
    prof = prof[prof.sample_alias.isin(cov.index)]
    ps = ProfileSet.from_long(
        prof, cov, sample_col="sample_alias", feature_col="sgb", value_col="rel_abund"
    )
    pl = pd.read_pickle(d / "placement.pkl")
    spec = AnalysisSpec(
        contrasts=[
            ContrastSpec(
                name=SHORT[x],
                variable="status::" + SHORT[x],
                case_values=["case"],
                control_values=["control"],
                stratum="study_code",
                covariates=ADJUST[a.adjust],
            )
            for x in keep
        ],
        permutations=a.B,
    )
    label = "EXPLORATORY (all studies)" if a.half == "all" else a.half
    out = run(
        ps,
        spec,
        pl,
        a.out,
        inputs={
            "interim": str(d),
            "split": a.split,
            "half": label,
            "adjust": a.adjust,
            "diseases": keep,
        },
    )
    long = s[["sample_alias", "study_code", "contrast", "label"]].rename(
        columns={"study_code": "study"}
    )
    long["contrast"] = long["contrast"].map(SHORT)
    build_atlas(
        out,
        Path(a.out) / "atlas",
        samples=long.set_index("sample_alias"),
        overwrite=True,
        source=f"Metalog ({d.name}), half={label}, adjust={a.adjust}",
    )
    print(
        "done", round(time.time() - t0), "s;", "diseases:", keep, "; samples:", len(cov), flush=True
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
