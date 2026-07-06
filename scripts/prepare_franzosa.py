r"""FRANZOSA_IBD_2019 (borenstein curated) -> MicroFlow processed cohort.

FranzosaEA_2019 is not packaged in cMD v3+, so we ingest the species-level table
from the borenstein-lab "microbiome-metabolome-curated-data" repo. Conveniently it
is already profiled with **GTDB-style lineage names** (d__..;s__Genus species), so
placement on the GTDB tree is clean; we still pass it through the same GTDB
remapper for genus-suffix edge cases.

Input  (samples x species integer counts + sample metadata):
    <src>/species.counts.tsv   row 1 = 'Sample' + species lineage columns
    <src>/metadata.tsv         Sample, Subject, Study.Group (CD/UC/Control), ...
Output (MicroFlow shape, LOCO key = study):
    microflow_data/processed/franzosa_ibd_v1/{abundance.tsv (long), metadata.csv, manifest.json}

Usage:
    uv run python scripts/prepare_franzosa.py --data-root microflow_data
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

_SRC_DEFAULT = "microflow_data/raw/microbiome-metabolome-curated-data-main/data/processed_data/FRANZOSA_IBD_2019"
_GROUP_TO_DISEASE = {"CD": "ibd", "UC": "ibd", "IBD": "ibd", "Control": "healthy", "Healthy": "healthy"}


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


def _build_gtdb_remapper(species_to_leaf_path: Path) -> Callable[[str], str]:
    s2l = pd.read_parquet(species_to_leaf_path, columns=["gtdb_species"])
    gset = {_canonical_species(x) for x in s2l["gtdb_species"]}
    gbase: dict[str, str] = {}
    for g in gset:
        t = g.split("_")
        if len(t) >= 3 and re.fullmatch(r"[A-Z0-9]{1,3}", t[1]):
            gbase.setdefault("_".join([t[0]] + t[2:]), g)
        if len(t) >= 3 and re.fullmatch(r"[A-Z]{1,2}", t[-1]):
            gbase.setdefault("_".join(t[:-1]), g)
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

    return remap


def main() -> int:
    ap = argparse.ArgumentParser(description="FRANZOSA (borenstein) -> MicroFlow processed cohort.")
    ap.add_argument("--data-root", default="microflow_data")
    ap.add_argument("--src", default=_SRC_DEFAULT, help="FRANZOSA_IBD_2019 folder.")
    ap.add_argument("--out", default="franzosa_ibd_v1")
    ap.add_argument("--cohort-label", default="FranzosaEA_2019")
    ap.add_argument("--country", default="USA")
    ap.add_argument("--gtdb-species", default=None)
    args = ap.parse_args()

    root = Path(args.data_root)
    src = Path(args.src)
    out = root / "processed" / args.out
    out.mkdir(parents=True, exist_ok=True)

    counts = pd.read_csv(src / "species.counts.tsv", sep="\t", index_col=0)  # samples x species
    counts.index.name = "sample_id"
    s2l = Path(args.gtdb_species) if args.gtdb_species else root / "processed" / "gtdb_tree" / "species_to_leaf.parquet"
    remap = _build_gtdb_remapper(s2l) if s2l.exists() else (lambda x: x)
    cols = [remap(_canonical_species(c)) for c in counts.columns]
    counts.columns = cols
    print(f"[franzosa] {counts.shape[0]} samples x {counts.shape[1]} species "
          f"({'GTDB-remapped' if s2l.exists() else 'no remap'})")

    long = (
        counts.reset_index()
        .melt(id_vars="sample_id", var_name="feature_id", value_name="count")
    )
    long = long[long["count"].fillna(0) > 0]
    long = long.groupby(["sample_id", "feature_id"], as_index=False)["count"].sum()
    print(f"[franzosa] long rows={len(long):,}  species={long.feature_id.nunique()}")

    md = pd.read_csv(src / "metadata.tsv", sep="\t")
    sid_col = "Sample" if "Sample" in md.columns else md.columns[0]
    disease = md["Study.Group"].map(_GROUP_TO_DISEASE)
    out_md = pd.DataFrame({
        "sample_id": md[sid_col].astype(str),
        "Disease": disease,
        "Cohort": args.cohort_label,
        "country": args.country,
        "subject_id": md["Subject"].astype(str) if "Subject" in md.columns else md[sid_col].astype(str),
    })
    out_md = out_md[out_md["Disease"].notna()]
    out_md = out_md[out_md["sample_id"].isin(set(long["sample_id"]))].reset_index(drop=True)
    long = long[long["sample_id"].isin(set(out_md["sample_id"]))]

    print("[franzosa] class balance:")
    print(out_md["Disease"].value_counts().to_string())

    long.to_csv(out / "abundance.tsv", sep="\t", index=False)
    out_md.to_csv(out / "metadata.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "script": "scripts/prepare_franzosa.py", "source": str(src),
        "n_samples": int(out_md["sample_id"].nunique()),
        "n_species": int(long["feature_id"].nunique()),
        "study": args.cohort_label, "orientation": "long (sample_id, feature_id, count)",
        "cohort_key": "Cohort",
    }, indent=2))
    print(f"[franzosa] wrote {out}/abundance.tsv + metadata.csv (study={args.cohort_label})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
