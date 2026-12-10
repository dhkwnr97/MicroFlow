"""Paper analysis (v2.1 roadmap item 13): a scale-free mean omnibus beside the KR omnibus.

The KR omnibus sum_e b_e |beta_e| is dominated by abundant lineages; the rank omnibus is scale-free
but tests a different estimand.  This script asks whether a scale-free *mean* statistic, the
maximum studentised branch statistic T_max = max_e |t_e| over the tested branches (HC3, no
covariates), would have detected the blinded gastrectomy data set that the KR omnibus missed.  It
is an analysis script for the manuscript, not part of the package.

T_max uses the same within-stratum permutations as the package (labels permuted within strata);
its p-value is exact under exchangeability.  The script also reports the KR and rank omnibus of
the package on the same data, and the level of T_max on label-permuted copies.

Usage:
  python scripts/analysis/61_scalefree_omnibus.py --profiles species.tsv --metadata metadata.tsv \
      --group Study.Group --case Gastrectomy --control Healthy --subject Subject --B 9999
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from microflow.analyze import analyze_contrast, des_rows, edge_prevalence, prepare
from microflow.api import load_reference, place
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.engine.contrast import build_design
from microflow.io.readers import read_any


def tmax_test(
    V: np.ndarray, z: np.ndarray, strata: np.ndarray, B: int, seed: int, chunk: int = 200
):
    """Max |t| (HC3) over the columns of V with labels permuted within strata; returns (T, p)."""
    groups = [np.flatnonzero(strata == k) for k in np.unique(strata)]
    Vc = V.copy()
    for g in groups:
        Vc[g] -= Vc[g].mean(axis=0)  # stratum intercepts (Freedman-Lane reduced model)
    V2 = Vc**2
    nk = np.empty(len(z))
    for g in groups:
        nk[g] = g.size

    def stats(Z):  # Z: (b, n) labels
        Zt = Z.astype(float).copy()
        for g in groups:
            Zt[:, g] -= Zt[:, g].mean(axis=1, keepdims=True)
        D = np.sum(Zt**2, axis=1, keepdims=True)
        beta = (Zt @ Vc) / D
        h = 1.0 / nk[None, :] + Zt**2 / D
        w = Zt**2 / ((1.0 - h) ** 2 * D**2)
        s = w @ V2 - 2 * beta * ((w * Zt) @ Vc) + beta**2 * np.sum(w * Zt**2, axis=1, keepdims=True)
        t = beta / np.sqrt(np.maximum(s, 1e-300))
        return np.max(np.abs(t), axis=1)

    t_obs = float(stats(z[None, :])[0])
    rng = np.random.default_rng(seed)
    cnt = 0
    for i in range(0, B, chunk):
        b = min(chunk, B - i)
        Z = np.tile(z, (b, 1))
        for g in groups:
            Z[:, g] = np.array([rng.permutation(z[g]) for _ in range(b)])
        cnt += int(np.sum(stats(Z) >= t_obs - 1e-12))
    return t_obs, (cnt + 1) / (B + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--case", nargs="+", required=True)
    ap.add_argument("--control", nargs="+", required=True)
    ap.add_argument("--stratum")
    ap.add_argument("--subject", help="keep the first sample per subject")
    ap.add_argument("--B", type=int, default=9999)
    ap.add_argument("--null-replicates", type=int, default=100)
    ap.add_argument(
        "--per-group", type=int, default=0, help="random balanced subsamples of this size per group"
    )
    ap.add_argument("--subsamples", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    meta = pd.read_csv(a.metadata, sep="\t" if a.metadata.endswith((".tsv", ".txt")) else ",")
    meta = meta[meta[a.group].astype(str).isin(a.case + a.control)]
    if a.subject:
        meta = meta.drop_duplicates(a.subject)
    null_rate = None
    ref = load_reference()
    rng = np.random.default_rng(5)
    results = []
    for rep in range(a.subsamples):
        m = meta
        if a.per_group:
            parts = []
            for vals in (a.case, a.control):
                g = meta[meta[a.group].astype(str).isin(vals)]
                parts.append(g.sample(a.per_group, random_state=int(rng.integers(1 << 31))))
            m = pd.concat(parts)
        meta_path = "/tmp/_scalefree_meta.csv"
        m.to_csv(meta_path, index=False)
        prof = read_any(a.profiles, meta_path)
        data = prepare(prof, place(prof, ref))
        spec = ContrastSpec(
            name="c",
            variable=a.group,
            case_values=a.case,
            control_values=a.control,
            stratum=a.stratum,
        )
        aspec = AnalysisSpec(contrasts=[spec], permutations=a.B, crossfit_splits=0)
        res = analyze_contrast(data, spec, aspec, run_concentration=False)
        lab = data.samples[a.group].astype(str)
        keep = np.flatnonzero(lab.isin(a.case + a.control).to_numpy())  # samples in this subsample
        z = np.full(lab.size, np.nan)
        z[keep] = lab.iloc[keep].isin(a.case).to_numpy().astype(float)
        strata = (
            data.samples[a.stratum].astype(str).to_numpy() if a.stratum else np.full(z.size, "all")
        )
        des = build_design(z, strata, None)
        rows = des_rows(des)
        z = np.nan_to_num(z).astype(int)
        sp = data.space
        tested = edge_prevalence(sp, data.X[rows]) >= aspec.min_test_prevalence
        V = sp.edge_values(data.X[rows])[:, tested]
        t_obs, p_max = tmax_test(V, z[rows], strata[rows], a.B, seed=11 + rep)
        null_p = []
        if rep == 0:
            for r in range(a.null_replicates):
                zp = z[rows].copy()
                for k in np.unique(strata[rows]):
                    g = np.flatnonzero(strata[rows] == k)
                    zp[g] = rng.permutation(zp[g])
                null_p.append(tmax_test(V, zp, strata[rows], 199, seed=100 + r)[1])
        s = res.summary
        results.append(
            {
                "subsample": rep,
                "n_samples": int(rows.size),
                "n_tested_branches": int(tested.sum()),
                "p_omnibus_kr": s["p_omnibus"],
                "p_omnibus_rank": s.get("p_omnibus_rank"),
                "p_omnibus_combined": s.get("p_omnibus_combined"),
                "t_max": t_obs,
                "p_tmax": p_max,
            }
        )
        if null_p:
            null_rate = float(np.mean(np.asarray(null_p) <= 0.05))
        print(json.dumps(results[-1]), flush=True)
    df = pd.DataFrame(results)
    out = {
        "subsamples": len(df),
        "per_group": a.per_group or "all",
        "permutations": a.B,
        "detect_005": {
            c: float(np.mean(df[c] <= 0.05))
            for c in ("p_omnibus_kr", "p_omnibus_rank", "p_omnibus_combined", "p_tmax")
        },
        "detect_001": {
            c: float(np.mean(df[c] <= 0.01))
            for c in ("p_omnibus_kr", "p_omnibus_rank", "p_omnibus_combined", "p_tmax")
        },
        "median_p": {
            c: float(df[c].median()) for c in ("p_omnibus_kr", "p_omnibus_rank", "p_tmax")
        },
        "tmax_null_rejection_005": null_rate if a.null_replicates else None,
        "null_replicates": a.null_replicates,
        "seconds": round(time.time() - t0),
    }
    print(json.dumps(out, indent=1))
    if a.out:
        df.to_csv(a.out.replace(".json", ".tsv"), sep="\t", index=False)
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
