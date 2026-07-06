r"""cMD export -> MicroFlow processed cohort (species-level, study-labelled).

Reads the two files written by scripts/cmd_pull_ibd.R and emits a MicroFlow-shaped
cohort whose LOCO key is the *study* (cross-study LOCO):

    microflow_data/processed/cmd_ibd_v1/
        abundance.tsv   long: sample_id, feature_id (canonical species), count
        metadata.csv    sample_id, Disease in {ibd,healthy}, Cohort=study_name, country, subject_id
        manifest.json

Species names are canonicalized to match GTDB tips (strip "species:"/"s__",
spaces -> "_") so the engine's align_to_tree can place them on the same GTDB
species tree used for GMrepo.

Usage:
    uv run python scripts/prepare_cmd_ibd.py --data-root microflow_data
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd


def _canonical_species(name: str) -> str:
    """Match GTDB tip labels: drop 'species:'/'s__' prefixes; spaces -> '_'."""
    s = str(name).strip()
    if ";" in s:  # full lineage -> keep the s__ field
        fields = [p.strip() for p in s.split(";")]
        sp = [p for p in fields if p.startswith("s__")]
        s = sp[0] if sp else fields[-1]
    for pre in ("species:", "s__"):
        if s.startswith(pre):
            s = s[len(pre):]
    return s.strip().replace(" ", "_")


# Verified NCBI/MetaPhlAn -> GTDB species renames (genus reassignments / epithet
# changes that string rules cannot recover). Each target is validated against the
# actual GTDB tip set at runtime, so a wrong/stale entry is silently ignored.
_GTDB_SYNONYMS = {
    "ruminococcus_gnavus": "Mediterraneibacter_gnavus",
    "ruminococcus_torques": "Mediterraneibacter_torques",
    "ruminococcus_lactaris": "Mediterraneibacter_lactaris",
    "ruminococcus_bromii": "Ruminococcoides_bromii",
    "ruminococcus_obeum": "Blautia_A_obeum",
    "coprococcus_comes": "Allocoprococcus_comes",
    "eubacterium_siraeum": "Ruminiclostridium_E_siraeum",
    "bacteroides_vulgatus": "Phocaeicola_vulgatus",
    "bacteroides_dorei": "Phocaeicola_dorei",
    "bacteroides_massiliensis": "Phocaeicola_massiliensis",
    "clostridium_difficile": "Clostridioides_difficile",
}


def _build_gtdb_remapper(species_to_leaf_path: Path) -> tuple[Callable[[str], str], int]:
    r"""Return f(canonical_name) -> GTDB tip name, recovering NCBI<->GTDB drift.

    Three safe rules, each only ever returning a name that is an actual GTDB tip:
      1. exact match (after stripping NCBI '[...]' uncertain-genus brackets);
      2. genus/trailing GTDB suffix (e.g. 'Ruminococcus_E_bromii' or
         'Lachnospira_pectinoschiza_B' <- base 'Ruminococcus_bromii' etc.);
      3. a verified synonym table for genus reassignments.
    Unmatched names are returned unchanged (left to fail placement honestly).
    """
    s2l = pd.read_parquet(species_to_leaf_path, columns=["gtdb_species"])
    gset = {_canonical_species(x) for x in s2l["gtdb_species"]}
    gbase: dict[str, str] = {}
    for g in gset:
        t = g.split("_")
        if len(t) >= 3 and re.fullmatch(r"[A-Z0-9]{1,3}", t[1]):
            gbase.setdefault("_".join([t[0]] + t[2:]), g)        # Genus_E_epi -> Genus_epi
        if len(t) >= 3 and re.fullmatch(r"[A-Z]{1,2}", t[-1]):
            gbase.setdefault("_".join(t[:-1]), g)                # Genus_epi_B -> Genus_epi
    syn = {k: v for k, v in _GTDB_SYNONYMS.items() if v in gset}

    def _sg(c: str) -> str:  # strip GTDB genus suffix: Ruminococcus_B_gnavus -> Ruminococcus_gnavus
        t = c.split("_")
        return "_".join([t[0]] + t[2:]) if len(t) >= 3 and re.fullmatch(r"[A-Z0-9]{1,3}", t[1]) else c

    def _st(c: str) -> str:  # strip trailing suffix: Faecalibacterium_prausnitzii_D -> ..._prausnitzii
        t = c.split("_")
        return "_".join(t[:-1]) if len(t) >= 3 and re.fullmatch(r"[A-Z]{1,2}", t[-1]) else c

    def remap(name: str) -> str:
        base = str(name).replace("[", "").replace("]", "")
        for c in dict.fromkeys([base, _sg(base), _st(base), _st(_sg(base))]):
            if c in gset:
                return c
            if c in gbase:
                return gbase[c]
            v = syn.get(c.lower())
            if v:
                return v
        return name

    return remap, len(gset)


def main() -> int:
    ap = argparse.ArgumentParser(description="cMD export -> MicroFlow processed cohort (cmd_ibd_v1).")
    ap.add_argument("--data-root", default="microflow_data")
    ap.add_argument("--cmd-dir", default=None, help="dir with cmd_ibd_counts_species.tsv + cmd_ibd_metadata.csv")
    ap.add_argument("--out", default="cmd_ibd_v1", help="processed cohort dir name.")
    ap.add_argument("--counts-file", default="cmd_ibd_counts_species.tsv",
                    help="counts TSV name inside --cmd-dir (feature_id x sample). "
                         "Set to cmd_crc_counts_species.tsv to reuse this ETL for CRC.")
    ap.add_argument("--meta-file", default="cmd_ibd_metadata.csv",
                    help="metadata CSV name inside --cmd-dir.")
    ap.add_argument("--group-column", default="Disease")
    ap.add_argument("--positive-label", default="ibd")
    ap.add_argument("--gtdb-species", default=None,
                    help="species_to_leaf.parquet for NCBI->GTDB name remap "
                         "(default <data-root>/processed/gtdb_tree/species_to_leaf.parquet).")
    args = ap.parse_args()

    root = Path(args.data_root)
    cmd_dir = Path(args.cmd_dir) if args.cmd_dir else root / "raw" / "cmd"
    out = root / "processed" / args.out
    out.mkdir(parents=True, exist_ok=True)

    counts_path = cmd_dir / args.counts_file
    meta_path = cmd_dir / args.meta_file
    if not counts_path.exists() or not meta_path.exists():
        raise SystemExit(f"Missing cMD export in {cmd_dir} ({args.counts_file} + "
                         f"{args.meta_file}) - run the matching cmd_pull_*.R exporter first.")

    # ---- abundance: feature_id x sample -> long (sample_id, feature_id, count) ----
    wide = pd.read_csv(counts_path, sep="\t")
    feat_col = wide.columns[0]
    wide[feat_col] = wide[feat_col].map(_canonical_species)

    # NCBI/MetaPhlAn -> GTDB tip name harmonization (recovers ~10% of cMD mass that
    # otherwise fails tree placement: genus suffixes + reassignments like
    # Ruminococcus bromii -> Ruminococcoides bromii). Validated against real tips.
    s2l_path = Path(args.gtdb_species) if args.gtdb_species else root / "processed" / "gtdb_tree" / "species_to_leaf.parquet"
    if s2l_path.exists():
        remap, n_tips = _build_gtdb_remapper(s2l_path)
        before = wide[feat_col].copy()
        wide[feat_col] = before.map(remap)
        n_remap = int((wide[feat_col] != before).sum())
        print(f"[cmd-etl] GTDB remap: {n_remap} feature names -> GTDB tips (tip set={n_tips})")
    else:
        print(f"[cmd-etl] GTDB remap skipped (no {s2l_path}); names left as MetaPhlAn/NCBI")

    wide = wide.groupby(feat_col, as_index=True).sum(numeric_only=True)  # merge dup canonical names
    long = (
        wide.reset_index()
        .melt(id_vars=feat_col, var_name="sample_id", value_name="count")
        .rename(columns={feat_col: "feature_id"})
    )
    long = long[long["count"].fillna(0) > 0].reset_index(drop=True)
    long = long[["sample_id", "feature_id", "count"]]
    print(f"[cmd-etl] long rows={len(long):,}  samples={long.sample_id.nunique()}  species={long.feature_id.nunique()}")

    # ---- metadata -> MicroFlow shape ----
    md = pd.read_csv(meta_path)
    if args.group_column not in md.columns:
        raise SystemExit(f"metadata missing '{args.group_column}' (set it in cmd_pull_ibd.R).")
    country_col = next((c for c in ("country", "Country") if c in md.columns), None)
    keep_cols = ["sample_id", args.group_column, "study_name"]
    if country_col:
        keep_cols.append(country_col)
    if "subject_id" in md.columns:
        keep_cols.append("subject_id")
    md_out = md[[c for c in keep_cols if c in md.columns]].copy()
    md_out = md_out.rename(columns={"study_name": "Cohort"})
    if country_col and country_col != "country":
        md_out = md_out.rename(columns={country_col: "country"})
    # keep only samples present in abundance
    md_out = md_out[md_out["sample_id"].isin(set(long["sample_id"]))].reset_index(drop=True)

    print("[cmd-etl] per-study class balance:")
    print(md_out.groupby(["Cohort", args.group_column]).size().unstack(fill_value=0).to_string())

    ab_out = out / "abundance.tsv"
    md_path_out = out / "metadata.csv"
    long.to_csv(ab_out, sep="\t", index=False)
    md_out.to_csv(md_path_out, index=False)
    (out / "manifest.json").write_text(json.dumps({
        "script": "scripts/prepare_cmd_ibd.py",
        "source": str(cmd_dir),
        "n_samples": int(md_out["sample_id"].nunique()),
        "n_species": int(long["feature_id"].nunique()),
        "studies": sorted(md_out["Cohort"].unique().tolist()),
        "orientation": "long (sample_id, feature_id, count)",
        "cohort_key": "Cohort (= cMD study_name)",
    }, indent=2))
    print(f"[cmd-etl] wrote {ab_out}, {md_path_out} (studies={sorted(md_out['Cohort'].unique())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
