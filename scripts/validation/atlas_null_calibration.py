"""Calibration of the atlas comparison under the global null (v2.1 roadmap item 4).

For a real data set that the atlas did not use (a validation-half disease of the Metalog
pre-registration split), the case/control labels are permuted within studies R times.  Each
permuted data set is a "user" data set with no association; ``compare_with_null`` then computes
the explained share S against every atlas disease, its permutation p-value (B permutations) and BH
q-values across the atlas diseases.  Under the global null each p must be (super-)uniform, and the
probability that *any* atlas disease reaches q <= 0.05 must be at most 0.05 (BH controls the
family-wise error under the global null when the p-values are PRDS).

Usage:
  python scripts/validation/atlas_null_calibration.py \
      --interim microflow_data/interim/metalog_2026-11-29 --split docs/v2/prereg/prereg_split.tsv \
      --disease "ulcerative colitis" --atlas microflow_data/atlas/atlas_discovery_v2.0 \
      --replicates 200 --B 199 --out runs/atlas_null_uc.tsv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from microflow.analyze import prepare
from microflow.api import load_reference
from microflow.atlas.package import Atlas
from microflow.atlas.project import compare_with_null
from microflow.concepts.design import ContrastSpec
from microflow.io.profiles import ProfileSet


def clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--half", default="validation")
    ap.add_argument("--disease", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--replicates", type=int, default=200)
    ap.add_argument("--B", type=int, default=199)
    ap.add_argument("--max-studies", type=int, default=0, help="keep at most this many studies")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    d = Path(a.interim)
    s = pd.read_parquet(d / "selection.parquet")
    split = pd.read_csv(a.split, sep="\t")
    s = s[s.has_profile & (s.contrast == a.disease)]
    s = s[s.study_code.isin(split.loc[split.half == a.half, "study_code"])]
    if a.max_studies:
        keep = s.groupby("study_code").size().sort_values().index[: a.max_studies]
        s = s[s.study_code.isin(keep)]
    samp = s.drop_duplicates("sample_alias").set_index("sample_alias")[["study_code", "label"]]
    prof = pd.read_parquet(d / "profiles_sgb_long.parquet")
    prof = prof[prof.sample_alias.isin(samp.index)]
    ps = ProfileSet.from_long(
        prof, samp, sample_col="sample_alias", feature_col="sgb", value_col="rel_abund"
    )
    pl = pd.read_pickle(d / "placement.pkl")
    data = prepare(ps, pl)
    ref = load_reference()
    atlas = Atlas.load(a.atlas)
    spec = ContrastSpec(
        name="null",
        variable="perm_label",
        case_values=["case"],
        control_values=["control"],
        stratum="study_code",
    )
    rng = np.random.default_rng(a.seed)
    lab = data.samples["label"].astype(str).to_numpy()
    strata = data.samples["study_code"].astype(str).to_numpy()
    rows = []
    for r in range(a.replicates):
        perm = lab.copy()
        for k in np.unique(strata):
            idx = np.flatnonzero(strata == k)
            perm[idx] = rng.permutation(lab[idx])
        data.samples = data.samples.assign(perm_label=perm)
        res = compare_with_null(data, spec, atlas, ref, B=a.B, seed=a.seed + 1000 + r)
        for _, x in res.iterrows():
            rows.append(
                {
                    "replicate": r,
                    "atlas_contrast": x["atlas_contrast"],
                    "explained": x["explained"],
                    "p": x["p_explained"],
                    "q": x["q_explained"],
                }
            )
        if (r + 1) % 20 == 0:
            print(f"{r + 1}/{a.replicates} replicates, {time.time() - t0:.0f} s", flush=True)
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, sep="\t", index=False)
    fam = out.groupby("replicate")["q"].min() <= 0.05
    k, n = int(fam.sum()), int(fam.size)
    lo, hi = clopper_pearson(k, n)
    per = out.groupby("atlas_contrast")["p"].apply(lambda p: float(np.mean(p <= 0.05)))
    print(
        f"{a.disease} ({len(data.samples)} samples, {len(np.unique(strata))} studies): "
        f"P(any atlas q <= 0.05) = {k}/{n} = {k / n:.3f} (95% CI {lo:.3f}-{hi:.3f}); "
        f"per-disease P(p <= 0.05): "
        + ", ".join(f"{i} {v:.3f}" for i, v in per.items())
        + f"; {time.time() - t0:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
