"""Evaluate the pre-registered hypotheses that the locked plan runs at release (docs/v2/prereg/LOCK.md).

Usage: python scripts/analysis/50_confirm.py --run runs/atlas_validation_v2.0 --out docs/v2/prereg/CONFIRMATORY_RESULTS.md

H-1(a): the periodontal module is significant in CRC (BH q <= 0.05 over all module tests of the
        validation half) and not significant in at least ceil(D/2) of the D non-CRC diseases.
H-3 (per disease): design-calibrated coherence one-sided p < 0.05 in the validation half.
        The parts of H-3 that need the joint shared flow g, the branch-length shuffle and
        leave-one-study-out folds are deferred (LOCK.md) and reported as not run.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.inference.multiplicity import bh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    summ = json.loads((run / "summary.json").read_text())["contrasts"]
    rows = []
    for name, s in summ.items():
        m = pd.read_parquet(run / "contrast" / s["slug"] / "modules.parquet").set_index("module")
        rows.append(
            {
                "disease": name,
                "n": s["n_samples"],
                "strata": s["n_strata"],
                "p_omnibus": s["p_omnibus"],
                "t_perio": m.loc["oral_periodontal", "t"],
                "p_perio": m.loc["oral_periodontal", "p"],
                "t_upper": m.loc["oral_upperGI", "t"],
                "p_upper": m.loc["oral_upperGI", "p"],
                "coherence_p": s.get("coherence_p_calibrated"),
            }
        )
    df = pd.DataFrame(rows)
    q = bh(np.r_[df.p_perio.to_numpy(), df.p_upper.to_numpy()])
    df["q_perio"], df["q_upper"] = q[: len(df)], q[len(df) :]
    crc = df[df.disease == "CRC"]
    non = df[df.disease != "CRC"]
    need = math.ceil(len(non) / 2)
    crc_ok = bool(
        len(crc) and float(crc.q_perio.iloc[0]) <= 0.05 and float(crc.t_perio.iloc[0]) > 0
    )
    n_ns = int((non.q_perio > 0.05).sum())
    h1a = crc_ok and n_ns >= need
    df["H3_coherent"] = df.coherence_p < 0.05
    lines = [
        "# Confirmatory analysis on the validation half (pre-registered, LOCK.md)",
        "",
        f"Run: `{run}`. Module tests: studentised permutation $t$, BH over all {2 * len(df)} module tests.",
        "",
        "| Disease | Samples | Strata | Omnibus p | Periodontal t | q | Upper-GI t | q | Calibrated coherence p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        lines.append(
            f"| {r.disease} | {r.n} | {r.strata} | {r.p_omnibus:.4f} | {r.t_perio:.2f} | {r.q_perio:.3g} | "
            f"{r.t_upper:.2f} | {r.q_upper:.3g} | {r.coherence_p:.3g} |"
        )
    lines += [
        "",
        "| Hypothesis | Rule | Result | Verdict |",
        "|---|---|---|---|",
        f"| H-1(a) | periodontal q ≤ 0.05 and positive in CRC; not significant in ≥ {need} of {len(non)} other diseases "
        f"| CRC: {'yes' if crc_ok else 'no'}; not significant in {n_ns} of {len(non)} | "
        f"**{'pass' if h1a else 'fail'}** |",
    ]
    for r in df.itertuples():
        lines.append(
            f"| H-3 per disease ({r.disease}) | calibrated coherence one-sided p < 0.05 | p = {r.coherence_p:.3g} | "
            f"{'pass' if r.H3_coherent else 'fail'} |"
        )
    lines += [
        "",
        "H-1(b), H-2, the joint-$g$ / branch-length-shuffle / leave-one-study-out parts of H-3 and H-4–H-6 "
        "were deferred to the manuscript analysis before this run (LOCK.md) and are not evaluated here.",
    ]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
