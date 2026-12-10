"""Paper analysis (v2.1 roadmap item 11): specificity under batch effects, on real profiles.

Real control samples from several Metalog studies get pseudo-labels, so there is no biological
difference between "cases" and "controls"; technical structure is then added on purpose:

S0  null           pseudo-cases at random within each study (analysed with study strata)
S1a study-confounded  pseudo-case probability 0.8 in half of the studies and 0.2 in the others,
                      analysed with study strata (the MicroFlow default)
S1b                   the same labels analysed without strata (studies pooled)
S2  contaminant    random pseudo-cases; a trace lineage (2e-5 relative abundance) added to 80% of
                   the pseudo-cases of every study, as a reagent contaminant in one processing batch
S3  extraction bias  random pseudo-cases; Bacillota and Actinomycetota (thick-walled, harder to
                   lyse) reduced by 20% in pseudo-cases, as a different DNA extraction batch

Reported per scenario: the rate of an overall signal (p_overall <= alpha), of at least one branch
at q <= FDR, and (S2) how often the contaminant was flagged as a possible technical signal and how
many other branches were flagged.  Expected: S0 and S1a near alpha; S1b inflated (pooling studies
turns study differences into signal); S2 and S3 detected as differences (a batch confounded with
the groups inside a study is a real difference in the data and cannot be told apart from biology),
with the contaminant flagged in S2.  Not part of the package.

Usage:
  python scripts/analysis/62_semisynthetic_batch.py --interim microflow_data/interim/metalog_2026-11-29 \
      --disease "colorectal cancer" --studies 4 --per-study 60 --replicates 30 --B 299 --out runs/semisynthetic.tsv
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.analyze import analyze_contrast, prepare
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.io.profiles import ProfileSet

SCENARIOS = ("S0", "S1a", "S1b", "S2", "S3")
WALL_PHYLA = ("p__Bacillota", "p__Actinomycetota")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", required=True)
    ap.add_argument("--disease", default="colorectal cancer")
    ap.add_argument("--studies", type=int, default=4)
    ap.add_argument("--per-study", type=int, default=60)
    ap.add_argument("--replicates", type=int, default=30)
    ap.add_argument("--B", type=int, default=299)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    d = Path(a.interim)
    s = pd.read_parquet(d / "selection.parquet")
    s = s[s.has_profile & (s.contrast == a.disease) & (s.label == "control")]
    s = s.drop_duplicates("sample_alias")
    big = s.groupby("study_code").size()
    studies = big[big >= a.per_study].sort_values(ascending=False).index[: a.studies]
    pick = pd.concat(
        [
            s[s.study_code == k].sample(a.per_study, random_state=int(rng.integers(1 << 31)))
            for k in studies
        ]
    )
    samp = pick.set_index("sample_alias")[["study_code"]]
    prof = pd.read_parquet(d / "profiles_sgb_long.parquet")
    prof = prof[prof.sample_alias.isin(samp.index)]
    ps = ProfileSet.from_long(
        prof, samp, sample_col="sample_alias", feature_col="sgb", value_col="rel_abund"
    )
    data0 = prepare(ps, pd.read_pickle(d / "placement.pkl"))
    sp, X0 = data0.space, data0.X.copy()
    lin = np.asarray(data0.tip_lineage, dtype=object)
    wall = np.isin(lin[:, 1].astype(str), WALL_PHYLA)
    # contaminant: a tip absent from every selected sample, so it can only come from the 'batch'
    absent = np.flatnonzero(X0.sum(axis=0) == 0)
    strata = data0.samples["study_code"].astype(str).to_numpy()
    groups = {k: np.flatnonzero(strata == k) for k in np.unique(strata)}
    hi = set(list(groups)[: len(groups) // 2])
    rows = []
    for r in range(a.replicates):
        for sc in SCENARIOS:
            z = np.zeros(len(strata), dtype=int)
            for k, g in groups.items():
                if sc in ("S1a", "S1b"):
                    pr = 0.8 if k in hi else 0.2
                    z[g] = (rng.random(g.size) < pr).astype(int)
                    if z[g].sum() < 2 or z[g].sum() > g.size - 2:
                        z[g[:2]], z[g[2:4]] = 1, 0
                else:
                    z[g] = rng.permutation(
                        np.r_[np.ones(g.size // 2), np.zeros(g.size - g.size // 2)]
                    )
            X = X0.copy()
            cont = None
            if sc == "S2" and absent.size:
                cont = int(rng.choice(absent))
                hit = (z == 1) & (rng.random(z.size) < 0.8)
                X[hit, cont] = 2e-5
                X[hit] /= X[hit].sum(axis=1, keepdims=True)
            if sc == "S3":
                X[np.ix_(z == 1, wall)] *= 0.8
                X[z == 1] /= X[z == 1].sum(axis=1, keepdims=True)
            data = replace(
                data0, X=X, samples=data0.samples.assign(pseudo=np.where(z == 1, "case", "control"))
            )
            spec = ContrastSpec(
                name=sc,
                variable="pseudo",
                case_values=["case"],
                control_values=["control"],
                stratum=None if sc == "S1b" else "study_code",
            )
            aspec = AnalysisSpec(contrasts=[spec], permutations=a.B, crossfit_splits=0)
            res = analyze_contrast(data, spec, aspec, run_concentration=False)
            sm = res.summary
            e = res.edges
            row = {
                "replicate": r,
                "scenario": sc,
                "p_overall": sm["p_omnibus_combined"],
                "p_kr": sm["p_omnibus"],
                "p_rank": sm.get("p_omnibus_rank"),
                "n_edges_q05": sm["n_edges_q05"],
                "n_technical": int(e["possible_technical"].sum())
                if "possible_technical" in e
                else 0,
            }
            if cont is not None:
                tip_edge = int(np.flatnonzero((sp.hi - sp.lo == 1) & (sp.lo == cont))[0])
                row["contaminant_flagged"] = bool(e.loc[tip_edge, "possible_technical"])
                row["contaminant_tested"] = bool(e.loc[tip_edge, "tested"])
                # edges whose subtree holds the contaminant carry the same signal (its lineage)
                above = (sp.lo <= cont) & (cont < sp.hi)
                flags = e["possible_technical"].to_numpy(dtype=bool)
                row["contaminant_lineage_flagged"] = bool(flags[above].any())
                row["n_technical_other"] = int(np.sum(flags & ~above))
            rows.append(row)
        print(f"replicate {r + 1}/{a.replicates}, {time.time() - t0:.0f} s", flush=True)
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, sep="\t", index=False)
    alpha = AnalysisSpec(contrasts=[spec]).alpha
    summ = out.groupby("scenario").agg(
        overall_signal=("p_overall", lambda p: float(np.mean(p <= alpha))),
        any_branch=("n_edges_q05", lambda n: float(np.mean(n > 0))),
        mean_technical=("n_technical", "mean"),
    )
    if "contaminant_flagged" in out:
        s2 = out[out.scenario == "S2"]
        summ.loc["S2", "contaminant_flagged"] = float(s2["contaminant_flagged"].mean())
        summ.loc["S2", "lineage_flagged"] = float(s2["contaminant_lineage_flagged"].mean())
        summ.loc["S2", "other_flags_mean"] = float(s2["n_technical_other"].mean())
    print(summ.to_string())
    print(f"{len(data0.samples)} samples from {len(groups)} studies; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
