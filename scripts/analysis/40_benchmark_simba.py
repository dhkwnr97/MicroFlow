"""Null calibration and signal-implantation benchmark on real Metalog control profiles (PRD 10.1).

Base data: control ("CTR") samples of the selected studies, placed on GTDB r226.
Pseudo-case labels are drawn within study; signals are implanted into pseudo-cases.

Usage:
  python scripts/analysis/40_benchmark_simba.py --placement <placement.pkl> --profiles <sgb_long.parquet> \
      --samples <selection.parquet> --out runs/benchmark --reps 20 --B 999
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from microflow.analyze import prepare
from microflow.benchmark import Scenario, run_benchmark, summarise
from microflow.io.profiles import ProfileSet

SCENARIOS = [
    Scenario("null", fold=1.0, target="none"),
    Scenario("genus_x1.5_clade", fold=1.5, target="clade", rank="genus"),
    Scenario("genus_x2_clade", fold=2.0, target="clade", rank="genus"),
    Scenario("genus_x4_clade", fold=4.0, target="clade", rank="genus"),
    Scenario("family_x2_clade", fold=2.0, target="clade", rank="family"),
    Scenario("genus_x2_scattered", fold=2.0, target="scattered", rank="genus"),
    Scenario("genus_x4_scattered", fold=4.0, target="scattered", rank="genus"),
    Scenario("hetero_null", target="hetero_null", case_fraction=0.25),
    Scenario("confounded_null_unadjusted", target="confounded_null", adjust=False),
    Scenario("confounded_null_adjusted", target="confounded_null", adjust=True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", required=True)
    ap.add_argument("--profiles", required=True)
    ap.add_argument(
        "--samples", required=True, help="selection.parquet from scripts/data/02_ingest_metalog.py"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--B", type=int, default=999)
    ap.add_argument("--max-studies", type=int, default=8)
    ap.add_argument("--coherence", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    t0 = time.time()
    pl = pd.read_pickle(a.placement)
    prof = pd.read_parquet(a.profiles)
    s = pd.read_parquet(a.samples)
    s = s[(s.label == "control") & s.get("has_profile", True)].drop_duplicates("sample_alias")
    top = s.study_code.value_counts().index[: a.max_studies]
    s = s[s.study_code.isin(top)].set_index("sample_alias")[["study_code"]]
    ps = ProfileSet.from_long(
        prof[prof.sample_alias.isin(s.index)],
        s,
        sample_col="sample_alias",
        feature_col="sgb",
        value_col="rel_abund",
    )
    data = prepare(ps, pl)
    strata = data.samples["study_code"].astype(str).to_numpy()
    df = run_benchmark(
        data,
        strata,
        SCENARIOS,
        a.reps,
        B=a.B,
        seed=a.seed,
        coherence=a.coherence,
        progress=lambda n, r: print(n, r, round(time.time() - t0), flush=True),
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "replicates.tsv", sep="\t", index=False)
    summ = summarise(df)
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    (out / "benchmark.json").write_text(
        json.dumps(
            {
                "n_samples": int(data.X.shape[0]),
                "n_tips": int(data.X.shape[1]),
                "studies": list(map(str, top)),
                "B": a.B,
                "reps": a.reps,
                "seconds": round(time.time() - t0),
            },
            indent=2,
        )
    )
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
