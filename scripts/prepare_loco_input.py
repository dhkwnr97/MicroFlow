r"""Phase 1 — prepare a wide, country-cohort LOCO input for the v6 pipeline.

Why this exists
---------------
``scripts/run_ibd_pilot.py`` (the v6 G0+G1 orchestrator) expects a *wide*
``sample_id x species`` abundance table and a ``cohort`` key with **>= 2
cohorts** so that leave-one-cohort-out (LOCO) is meaningful. The shipped
``data/processed/gmrepo_gtdb_species_v1/`` cohort instead provides:

  * a *long* abundance table (``sample_id, feature_id, count``), and
  * a single ``Cohort`` value (``gmrepo_mgx``) for every sample.

This script bridges that gap **without mutating raw or processed inputs**:

  1. long -> wide pivot (``sample_id`` index, canonical species columns);
  2. cohort key := ``country`` (the only multi-valued grouping available),
     so LOCO becomes a geographic cross-cohort holdout;
  3. inner-join to the abundance sample set (drops metadata-only rows);
  4. flags valid LOCO folds = countries with >= ``--min-per-class`` of BOTH
     classes (a held-out fold with no positives makes AUPRC undefined).

It writes a new, self-contained processed cohort dir that ``run_ibd_pilot.py``
can consume directly. Idempotent; emits a manifest with input/output SHA-256.

Usage
-----
    uv run python scripts/prepare_loco_input.py \
        --data-root microflow_data \
        --src gmrepo_gtdb_species_v1 \
        --out ibd_gtdb_country_loco_v1 \
        --min-per-class 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def _canonical_species(name: str) -> str:
    """Match GTDB / MetaPhlAn / GMrepo species naming (identical to run_ibd_pilot)."""
    s = str(name).strip()
    if ";" in s:
        fields = [p.strip() for p in s.split(";")]
        species = [p for p in fields if p.startswith("s__")]
        s = species[0] if species else fields[-1]
    if s.startswith("s__"):
        s = s[3:]
    return s.strip().replace(" ", "_")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare wide country-cohort LOCO input (Phase 1).")
    ap.add_argument("--data-root", default="microflow_data", help="root holding processed/.")
    ap.add_argument("--src", default="gmrepo_gtdb_species_v1", help="source processed cohort dir.")
    ap.add_argument("--out", default="ibd_gtdb_country_loco_v1", help="output processed cohort dir.")
    ap.add_argument("--sample-id-column", default="sample_id")
    ap.add_argument("--group-column", default="Disease")
    ap.add_argument("--positive-label", default="ibd")
    ap.add_argument("--cohort-from", default="country", help="metadata column used as the LOCO cohort key.")
    ap.add_argument("--min-per-class", type=int, default=10, help="min samples/class for a valid held-out fold.")
    args = ap.parse_args()

    root = Path(args.data_root)
    src = root / "processed" / args.src
    out = root / "processed" / args.out
    out.mkdir(parents=True, exist_ok=True)

    ab_path = src / "abundance.tsv"
    md_path = src / "metadata.csv"

    # ---- load long abundance --------------------------------------------------
    long = pd.read_csv(ab_path, sep="\t")
    cols = list(long.columns)
    if len(cols) != 3:
        raise SystemExit(
            f"Expected long abundance (sample_id, feature_id, count); got columns {cols}. "
            "If this table is already wide, point run_ibd_pilot.py at --src directly."
        )
    sid_col, feat_col, val_col = cols
    long[feat_col] = long[feat_col].map(_canonical_species)
    print(f"[load] long rows={len(long):,}  samples={long[sid_col].nunique():,}  features={long[feat_col].nunique():,}")

    # ---- long -> wide (sum duplicate canonical names) -------------------------
    wide = long.pivot_table(index=sid_col, columns=feat_col, values=val_col, aggfunc="sum", fill_value=0)
    wide.index.name = args.sample_id_column
    print(f"[pivot] wide abundance {wide.shape} (samples x species)")

    # ---- metadata inner-join --------------------------------------------------
    meta = pd.read_csv(md_path)
    meta = meta.set_index(args.sample_id_column)
    keep = wide.index.intersection(meta.index)
    wide = wide.loc[keep]
    meta = meta.loc[keep].copy()
    print(f"[join] inner-joined samples={len(keep):,}  (dropped {len(meta) if False else (wide.shape[0])-len(keep)} N/A)")

    if args.cohort_from not in meta.columns:
        raise SystemExit(f"--cohort-from '{args.cohort_from}' not in metadata columns {list(meta.columns)}")

    # cohort key := country; keep originals for provenance
    meta_out = pd.DataFrame(index=meta.index)
    meta_out.index.name = args.sample_id_column
    meta_out[args.group_column] = meta[args.group_column].astype(str).str.strip()
    meta_out["Cohort"] = meta[args.cohort_from].astype(str).str.strip()
    meta_out[args.cohort_from] = meta[args.cohort_from].astype(str).str.strip()
    for extra in ("sex", "Sex", "country", "Country"):
        if extra in meta.columns and extra not in meta_out.columns:
            meta_out[extra] = meta[extra]

    # ---- valid LOCO folds (both classes, >= min-per-class) --------------------
    ct = (
        meta_out.groupby(["Cohort", args.group_column]).size().unstack(fill_value=0).sort_values(
            by=list(meta_out[args.group_column].unique()), ascending=False, kind="stable"
        )
        if not meta_out.empty
        else pd.DataFrame()
    )
    pos = args.positive_label
    neg_labels = [c for c in ct.columns if c != pos]
    valid = []
    print(f"\n[folds] per-cohort class balance (cohort key = '{args.cohort_from}'):")
    print(f"        {'cohort':<28}{pos:>8}{'(other)':>10}{'valid':>8}")
    for c in ct.index:
        n_pos = int(ct.loc[c, pos]) if pos in ct.columns else 0
        n_neg = int(sum(ct.loc[c, n] for n in neg_labels))
        ok = n_pos >= args.min_per_class and n_neg >= args.min_per_class
        if ok:
            valid.append(str(c))
        if n_pos + n_neg >= 50:
            print(f"        {str(c):<28}{n_pos:>8}{n_neg:>10}{'  yes' if ok else '   no':>8}")
    print(f"\n[folds] valid held-out cohorts (>= {args.min_per_class}/class): {len(valid)}")
    print(f"        {valid}")

    # ---- write ---------------------------------------------------------------
    ab_out = out / "abundance.tsv"
    md_out = out / "metadata.csv"
    valid_out = out / "valid_cohorts.txt"
    wide.reset_index().to_csv(ab_out, sep="\t", index=False)
    meta_out.reset_index().to_csv(md_out, index=False)
    valid_out.write_text("\n".join(valid) + "\n")

    manifest = {
        "script": "scripts/prepare_loco_input.py",
        "source": str(src),
        "source_abundance_sha256": _sha256(ab_path),
        "source_metadata_sha256": _sha256(md_path),
        "output_abundance_sha256": _sha256(ab_out),
        "output_metadata_sha256": _sha256(md_out),
        "n_samples": int(wide.shape[0]),
        "n_features": int(wide.shape[1]),
        "cohort_key": args.cohort_from,
        "group_column": args.group_column,
        "positive_label": pos,
        "min_per_class": args.min_per_class,
        "valid_cohorts": valid,
        "orientation": "wide (sample_id x species)",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[done] wrote {ab_out} ({wide.shape[0]}x{wide.shape[1]}), {md_out}, {valid_out}, manifest.json")
    print(f"       next: run_ibd_pilot.py --data-root {args.data_root} --cohort {args.out} "
          f"--cohort-column {args.cohort_from} --group-column {args.group_column} --positive-label {pos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
