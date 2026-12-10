"""Metalog -> case-control selection, SGB profiles and GTDB r226 placement (PRD T1.3, T1.5).

Steps (all read-only on raw/):
 1. read the human wide metadata;
 2. select fecal, adult samples, the earliest time point per subject, and per disease the
    studies with >= 5 cases and >= 5 controls ('CTR')  [io.metalog.select_case_control];
 3. drop samples whose sequencing runs already belong to a kept sample [dedup_by_run];
 4. read the MetaPhlAn 4 SGB rows of the selected samples with DuckDB [read_sgb_profiles];
 5. place SGBs on GTDB r226 through MetaPhlAn's SGB2GTDB tables [api.place];
 6. write interim tables and a QC summary.

Usage:
  python scripts/data/02_ingest_metalog.py --data microflow_data --release 2026-11-29 \
      --out microflow_data/interim/metalog_2026-11-29
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from microflow.api import load_reference, place
from microflow.io.metalog import (
    dedup_by_run,
    read_load,
    read_metadata,
    read_sgb_profiles,
    select_case_control,
)
from microflow.io.profiles import ProfileSet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="microflow_data")
    ap.add_argument("--release", default="2026-11-29")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-per-group", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    os.environ["MICROFLOW_DATA"] = a.data
    t0 = time.time()
    raw = Path(a.data) / "raw" / "metalog"
    meta = read_metadata(
        raw / "human_metadata_wideformat" / f"human_extended_wide_{a.release}.tsv.gz"
    )
    sel = select_case_control(meta, min_per_group=a.min_per_group)
    samples, n_dup = dedup_by_run(sel.samples, raw / f"sequencing_db_mapping_{a.release}.tsv.gz")
    aliases = samples["sample_alias"].unique()
    prof = read_sgb_profiles(
        raw / "Taxonomic_Profiles" / f"human_metaphlan4_{a.release}.tsv.gz",
        aliases,
        threads=a.threads,
    )
    samples["has_profile"] = samples["sample_alias"].isin(set(prof["sample_alias"]))
    load = read_load(raw / "Taxonomic_Profiles" / f"human_mlp_{a.release}.tsv.gz")
    samples["mlp_load"] = samples["sample_alias"].map(load)
    ref = load_reference()
    first = samples.drop_duplicates("sample_alias").set_index("sample_alias")[["study_code"]]
    first = first[first.index.isin(prof["sample_alias"].unique())]
    ps = ProfileSet.from_long(
        prof, first, sample_col="sample_alias", feature_col="sgb", value_col="rel_abund"
    )
    pl = place(
        ps, ref, metaphlan_utils=Path(a.data) / "raw" / "MetaPhlAn-master" / "metaphlan" / "utils"
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    samples.to_parquet(out / "selection.parquet")
    sel.studies.to_csv(out / "studies.tsv", sep="\t", index=False)
    prof.to_parquet(out / "profiles_sgb_long.parquet")
    pd.to_pickle(pl, out / "placement.pkl")
    mass = prof.merge(
        pl.table[["feature_id", "tip"]], left_on="sgb", right_on="feature_id", how="left"
    )
    placed = (
        mass.assign(p=mass.tip.fillna("").astype(bool) * mass.rel_abund)
        .groupby("sample_alias")
        .agg(placed=("p", "sum"), total=("rel_abund", "sum"))
    )
    frac = placed.placed / placed.total
    qc = {
        "release": a.release,
        "excluded": sel.excluded,
        "run_duplicates_removed": int(n_dup),
        "aliases_selected": int(len(aliases)),
        "aliases_with_profile": int(samples.loc[samples.has_profile, "sample_alias"].nunique()),
        "features": int(pl.table.shape[0]),
        "features_by_method": pl.table["method"].value_counts().to_dict(),
        "placed_mass_median": float(frac.median()),
        "placed_mass_p10": float(frac.quantile(0.1)),
        "analysis_tips": int(pl.tree.n_tips),
        "seconds": round(time.time() - t0),
    }
    (out / "qc.json").write_text(json.dumps(qc, indent=2, default=str))
    print(json.dumps(qc, indent=2, default=str))


if __name__ == "__main__":
    main()
