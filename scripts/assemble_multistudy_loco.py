r"""Assemble a multi-STUDY species table for cross-study LOCO.

Combines several MicroFlow processed cohorts (each long: sample_id, feature_id,
count; metadata: sample_id, Disease, Cohort, country) into ONE wide
sample x species table whose LOCO key is ``Cohort`` (= study). Default combines
the GMrepo shotgun aggregation with the cMD studies:

    gmrepo_gtdb_species_v1 (Cohort=gmrepo_mgx)  +  cmd_ibd_v1 (Cohort=<study_name>)
        -> processed/ibd_shotgun_multistudy_v1/{abundance.tsv (wide), metadata.csv}

Cross-source sample_id collisions are de-duplicated (GMrepo and cMD both index
public accessions, so the same run can appear in both) and reported -- this
protects the leave-one-study-out split from train/test leakage.

Usage:
    uv run python scripts/assemble_multistudy_loco.py --data-root microflow_data \
        --cohorts gmrepo_gtdb_species_v1,cmd_ibd_v1 --out ibd_shotgun_multistudy_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _canonical_species(name: str) -> str:
    s = str(name).strip()
    if ";" in s:
        fields = [p.strip() for p in s.split(";")]
        sp = [p for p in fields if p.startswith("s__")]
        s = sp[0] if sp else fields[-1]
    for pre in ("species:", "s__"):
        if s.startswith(pre):
            s = s[len(pre):]
    return s.strip().replace(" ", "_")


def _read_long(proc: Path, sid_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ab = pd.read_csv(proc / "abundance.tsv", sep="\t")
    cols = list(ab.columns)
    if len(cols) != 3:
        raise SystemExit(f"{proc}/abundance.tsv must be long (sample_id, feature_id, count); got {cols}")
    ab.columns = ["sample_id", "feature_id", "count"]
    ab["feature_id"] = ab["feature_id"].map(_canonical_species)
    md = pd.read_csv(proc / "metadata.csv")
    if sid_col != "sample_id" and sid_col in md.columns:
        md = md.rename(columns={sid_col: "sample_id"})
    return ab, md


def main() -> int:
    ap = argparse.ArgumentParser(description="Assemble multi-study wide LOCO table.")
    ap.add_argument("--data-root", default="microflow_data")
    ap.add_argument("--cohorts", default="gmrepo_gtdb_species_v1,cmd_ibd_v1",
                    help="comma-separated processed cohort dir names to combine.")
    ap.add_argument("--out", default="ibd_shotgun_multistudy_v1")
    ap.add_argument("--group-column", default="Disease")
    ap.add_argument("--sample-id-column", default="sample_id")
    ap.add_argument("--gtdb-species", default=None,
                    help="species_to_leaf.parquet; keep only tree-placed species "
                         "(default <data-root>/processed/gtdb_tree/species_to_leaf.parquet).")
    ap.add_argument("--min-prevalence-frac", type=float, default=0.01,
                    help="rare-taxa filter: keep species present (count>0) in >= this "
                         "fraction of samples (label-blind; bounds memory).")
    args = ap.parse_args()

    root = Path(args.data_root)
    out = root / "processed" / args.out
    out.mkdir(parents=True, exist_ok=True)
    names = [c.strip() for c in args.cohorts.split(",") if c.strip()]

    long_parts, meta_parts = [], []
    seen: set[str] = set()
    for name in names:
        proc = root / "processed" / name
        ab, md = _read_long(proc, args.sample_id_column)
        # de-dup sample_ids across sources (keep first source in --cohorts order)
        new_ids = [s for s in md["sample_id"].astype(str).unique() if s not in seen]
        dropped = md["sample_id"].astype(str).nunique() - len(new_ids)
        seen.update(new_ids)
        ab = ab[ab["sample_id"].astype(str).isin(new_ids)]
        md = md[md["sample_id"].astype(str).isin(new_ids)]
        # ensure Cohort column exists (fallback to the dir name)
        if "Cohort" not in md.columns:
            md["Cohort"] = name
        long_parts.append(ab)
        meta_parts.append(md)
        print(f"[merge] {name}: +{len(new_ids)} samples (dropped {dropped} dup), "
              f"cohorts={sorted(md['Cohort'].astype(str).unique())}")

    long = pd.concat(long_parts, ignore_index=True)
    meta = pd.concat(meta_parts, ignore_index=True)
    long["feature_id"] = long["feature_id"].astype(str).str.replace("[", "", regex=False).str.replace("]", "", regex=False)

    # ---- memory-safe, biology-preserving feature reduction (applied to the LONG
    # table BEFORE pivot so we never materialize the ~45k-SGB dense matrix that
    # OOMs on modest RAM):
    #   (1) keep only tree-PLACED species (the engine uses only these anyway), and
    #   (2) a label-blind prevalence filter (standard rare-taxa filtering; tools
    #       default to 10-20% prevalence, so --min-prevalence-frac 0.01 is lenient).
    # Both are label-blind -> the disease estimand / LOCO leakage are unaffected;
    # the transport signal lives in prevalent clades, and rare leaves are still
    # aggregated into their named internal edges by the tree-Wasserstein engine.
    n_feat_raw = long["feature_id"].nunique()
    s2l_path = Path(args.gtdb_species) if args.gtdb_species else root / "processed" / "gtdb_tree" / "species_to_leaf.parquet"
    if s2l_path.exists():
        tips = {_canonical_species(x) for x in pd.read_parquet(s2l_path, columns=["gtdb_species"])["gtdb_species"]}
        long = long[long["feature_id"].isin(tips)]
        n_placed = long["feature_id"].nunique()
    else:
        n_placed = n_feat_raw
    n_samples = long["sample_id"].nunique()
    min_prev = max(1, int(round(args.min_prevalence_frac * n_samples)))
    prev = long.groupby("feature_id")["sample_id"].nunique()
    keep_feats = set(prev[prev >= min_prev].index)
    long = long[long["feature_id"].isin(keep_feats)]
    print(f"[merge] features: raw={n_feat_raw} -> tree-placed={n_placed} "
          f"-> prevalence>={min_prev} ({args.min_prevalence_frac:.1%} of {n_samples}) = {len(keep_feats)}")

    # long -> wide (sum duplicate canonical species), inner-join to metadata
    wide = long.pivot_table(index="sample_id", columns="feature_id", values="count",
                            aggfunc="sum", fill_value=0)
    wide.index.name = "sample_id"
    keep = wide.index.intersection(pd.Index(meta["sample_id"].astype(str).unique()))
    wide = wide.loc[keep]
    meta = meta.set_index(meta["sample_id"].astype(str)).loc[keep]
    meta.index.name = "sample_id"
    meta = meta.drop(columns=[c for c in ["sample_id"] if c in meta.columns])

    cols_meta = [c for c in [args.group_column, "Cohort", "country", "subject_id"] if c in meta.columns]
    meta = meta[cols_meta]

    print(f"[merge] wide {wide.shape} (samples x species)")
    print("[merge] per-study class balance:")
    print(meta.groupby(["Cohort", args.group_column]).size().unstack(fill_value=0).to_string())

    # write parquet (columnar, compact) and remove any stale wide TSV so the
    # runners (which try .tsv then .parquet) pick the small parquet, not a giant
    # pre-filter TSV left from an earlier run.
    wide.to_parquet(out / "abundance.parquet")  # keep sample_id index (runner reads it back as index)
    stale_tsv = out / "abundance.tsv"
    if stale_tsv.exists():
        try:
            stale_tsv.unlink()  # remove giant pre-filter TSV if possible
        except OSError:
            print(f"[merge] WARNING: could not delete stale {stale_tsv}; runners now prefer parquet anyway")
    meta.reset_index().to_csv(out / "metadata.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "script": "scripts/assemble_multistudy_loco.py",
        "sources": names,
        "n_samples": int(wide.shape[0]),
        "n_species": int(wide.shape[1]),
        "n_species_raw": int(n_feat_raw),
        "min_prevalence_frac": args.min_prevalence_frac,
        "min_prevalence_samples": int(min_prev),
        "studies": sorted(meta["Cohort"].astype(str).unique().tolist()),
        "orientation": "wide (sample_id x species)",
        "cohort_key": "Cohort (= study)",
    }, indent=2))
    print(f"[merge] wrote {out}/abundance.parquet ({wide.shape[0]}x{wide.shape[1]}) + metadata.csv")
    print(f"[merge] next: run_loco_rigorous.py --cohort {args.out} --cohort-column Cohort "
          f"--group-column {args.group_column} --positive-label ibd")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
