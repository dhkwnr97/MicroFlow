r"""Prepare GMrepo species-level abundance for GTDB-tree alignment.

Input:
    GMrepo raw species abundance table with columns:
        id, loaded_uid, ncbi_taxon_id, taxon_rank_level,
        relative_abundance, accession_id

Output:
    data/processed/gmrepo_gtdb_species_v1/abundance.tsv
        sample_id, feature_id, count

    data/processed/gmrepo_gtdb_species_v1/metadata.csv
        copied from the selected processed GMrepo metadata

    data/processed/gmrepo_gtdb_species_v1/ncbi_taxid_to_species.tsv
        ncbi_taxon_id, scientific_name, canonical_species

    data/processed/gmrepo_gtdb_species_v1/diagnostics.tsv
        key QC numbers

Purpose:
    Convert GMrepo NCBI-taxid species rows into canonical species strings that
    can be aligned to data/processed/gtdb_tree/gtdb_bac120_species.nwk.

Notes:
    - This is an engineering bridge for G0 smoke testing.
    - GMrepo 16S species calls are not equivalent to shotgun species profiles.
      For manuscript-grade GTDB shotgun analysis, prefer curatedMetagenomicData,
      HMP2 MGX, or GMrepo metagenomics species profiles.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from prepare_gtdb_tree import canonical_species  # noqa: E402


PSEUDOCOUNT_SCALE_DEFAULT = 100_000


def _read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
    """Read plain or gzipped TSV."""
    if path.suffix == ".gz":
        return pd.read_csv(path, sep="\t", compression="gzip", **kwargs)
    return pd.read_csv(path, sep="\t", **kwargs)


def _open_text_auto(path: Path):
    """Open plain or gzipped text file."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "rt")


def _load_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"metadata not found: {path}")
    md = pd.read_csv(path)
    if "sample_id" not in md.columns:
        raise ValueError(f"metadata must contain sample_id; columns={list(md.columns)}")
    return md


def _load_mapping_or_none(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    if not path.exists():
        print(f"[warn] mapping file not found: {path}; fallback to accession_id == sample_id")
        return None
    mp = pd.read_csv(path, sep="\t", dtype=str)
    required = {"run_id", "sample_id"}
    if not required.issubset(mp.columns):
        raise ValueError(
            f"mapping must contain {required}; columns={list(mp.columns)}"
        )
    mp = mp.copy()
    mp["run_id"] = mp["run_id"].astype(str).str.strip().str.replace('"', "", regex=False)
    mp["sample_id"] = mp["sample_id"].astype(str).str.strip().str.replace('"', "", regex=False)
    return mp


def _selected_run_to_sample(
    *,
    metadata: pd.DataFrame,
    mapping: pd.DataFrame | None,
) -> dict[str, str]:
    """Return run/accession_id -> selected sample_id mapping."""
    selected_samples = set(metadata["sample_id"].astype(str))

    if mapping is None:
        # Fallback: only works when GMrepo accession_id already equals sample_id.
        return {s: s for s in selected_samples}

    sub = mapping[mapping["sample_id"].astype(str).isin(selected_samples)].copy()
    if sub.empty:
        raise RuntimeError(
            "No mapping rows matched processed metadata sample_id. "
            "Check whether --mapping points to the same GMrepo selection used "
            "to build data/processed/gmrepo_v1."
        )

    run_to_sample = dict(zip(sub["run_id"], sub["sample_id"], strict=False))
    return run_to_sample


def _resolve_taxids_to_species(taxids: list[int]) -> pd.DataFrame:
    """Resolve NCBI taxids to scientific species names using ete3."""
    try:
        from ete3 import NCBITaxa  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "ete3 is required for NCBI taxonomy lookup. Install with:\n"
            "    uv add ete3\n"
            "or:\n"
            "    uv add --dev ete3"
        ) from exc

    ncbi = NCBITaxa()

    rows: list[dict[str, str | int]] = []
    n_missing = 0

    for tid in taxids:
        scientific_name = ""
        try:
            lineage = ncbi.get_lineage(int(tid)) or []
            ranks = ncbi.get_rank(lineage)
            names = ncbi.get_taxid_translator(lineage)

            # Prefer the taxid itself if it is already species-rank.
            this_rank = ncbi.get_rank([int(tid)]).get(int(tid))
            if this_rank == "species":
                scientific_name = names.get(int(tid), "")
            else:
                # Otherwise walk the lineage and find the species ancestor.
                species_taxid = next((t for t, r in ranks.items() if r == "species"), None)
                if species_taxid is not None:
                    scientific_name = names.get(species_taxid, "")

        except Exception as exc:
            print(f"[warn] taxid lookup failed: {tid}: {exc}")

        if not scientific_name:
            n_missing += 1

        rows.append(
            {
                "ncbi_taxon_id": int(tid),
                "scientific_name": scientific_name,
                "canonical_species": canonical_species(scientific_name)
                if scientific_name
                else "",
            }
        )

    print(f"[tax] resolved species names: {len(rows) - n_missing} / {len(rows)}")
    return pd.DataFrame(rows)


def _stream_species_abundance(
    *,
    raw_abundance: Path,
    run_to_sample: dict[str, str],
    chunksize: int,
) -> pd.DataFrame:
    """Stream GMrepo raw abundance and retain selected species-rank rows."""
    selected_runs = set(run_to_sample)
    keep_chunks: list[pd.DataFrame] = []
    total_rows = 0
    kept_rows = 0

    usecols = [
        "ncbi_taxon_id",
        "taxon_rank_level",
        "relative_abundance",
        "accession_id",
    ]

    print(f"[read] streaming {raw_abundance}")
    reader = pd.read_csv(
        raw_abundance,
        sep="\t",
        compression="gzip" if raw_abundance.suffix == ".gz" else None,
        quotechar='"',
        dtype={
            "ncbi_taxon_id": "Int64",
            "taxon_rank_level": "string",
            "relative_abundance": "float64",
            "accession_id": "string",
        },
        usecols=usecols,
        chunksize=chunksize,
    )

    for chunk in reader:
        total_rows += len(chunk)

        chunk["accession_id"] = (
            chunk["accession_id"]
            .astype(str)
            .str.strip()
            .str.replace('"', "", regex=False)
        )

        rank = chunk["taxon_rank_level"].astype(str).str.lower()
        mask = (
            (rank == "species")
            & (chunk["accession_id"].isin(selected_runs))
            & (chunk["ncbi_taxon_id"].notna())
            & (chunk["ncbi_taxon_id"] > 0)
            & (chunk["relative_abundance"].notna())
            & (chunk["relative_abundance"] > 0)
        )

        sub = chunk.loc[mask, usecols].copy()
        if not sub.empty:
            keep_chunks.append(sub)
            kept_rows += len(sub)

        print(f"  scanned={total_rows:,} kept_species_rows={kept_rows:,}")

    if not keep_chunks:
        raise RuntimeError(
            "No selected species-rank abundance rows found. "
            "Check --raw-abundance, --mapping, and processed metadata sample IDs."
        )

    out = pd.concat(keep_chunks, ignore_index=True)
    out["sample_id"] = out["accession_id"].map(run_to_sample)
    out = out[out["sample_id"].notna()].copy()

    print(
        f"[read] retained rows={len(out):,}, "
        f"samples={out['sample_id'].nunique():,}, "
        f"taxids={out['ncbi_taxon_id'].nunique():,}"
    )
    return out


def _build_outputs(
    *,
    species_rows: pd.DataFrame,
    lookup: pd.DataFrame,
    gtdb_leaf_ids: set[str],
    pseudocount_scale: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Build MicroFlow-shaped long abundance table."""
    taxid_to_canon = dict(
        zip(
            lookup["ncbi_taxon_id"].astype(int),
            lookup["canonical_species"].astype(str),
            strict=False,
        )
    )

    df = species_rows.copy()
    df["feature_id"] = df["ncbi_taxon_id"].astype(int).map(taxid_to_canon)
    df = df[df["feature_id"].notna() & (df["feature_id"].astype(str).str.len() > 0)].copy()

    # Collapse run-level rows to sample x canonical species.
    long_rel = (
        df.groupby(["sample_id", "feature_id"], as_index=False)["relative_abundance"]
        .sum()
    )

    # Normalize within sample after species-name resolution.
    # This makes the output a proper species-level simplex even if GMrepo values
    # are percent-scaled rather than fraction-scaled.
    sample_sum = long_rel.groupby("sample_id")["relative_abundance"].transform("sum")
    long_rel = long_rel[sample_sum > 0].copy()
    long_rel["relative_abundance_norm"] = long_rel["relative_abundance"] / sample_sum[sample_sum > 0]

    long_rel["count"] = (
        long_rel["relative_abundance_norm"] * pseudocount_scale
    ).round().astype("int64")

    abundance = long_rel[["sample_id", "feature_id", "count"]].copy()
    abundance = abundance[abundance["count"] > 0].reset_index(drop=True)

    unique_features = set(abundance["feature_id"].astype(str))
    matched_features = unique_features & gtdb_leaf_ids

    diag = {
        "n_output_rows": int(len(abundance)),
        "n_samples": int(abundance["sample_id"].nunique()),
        "n_unique_features": int(len(unique_features)),
        "n_gtdb_matched_features": int(len(matched_features)),
        "feature_match_rate": float(len(matched_features) / max(len(unique_features), 1)),
        "example_matched_features": sorted(list(matched_features))[:20],
        "example_unmatched_features": sorted(list(unique_features - gtdb_leaf_ids))[:20],
    }

    lookup_out = lookup.copy()
    lookup_out["in_gtdb_tree"] = lookup_out["canonical_species"].isin(gtdb_leaf_ids)

    return abundance, lookup_out, diag


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raw-abundance",
        type=Path,
        default=Path("data/raw/16s/gmrepo/abundance/species_abundance.txt"),
    )
    p.add_argument(
        "--mapping",
        type=Path,
        default=Path("data/raw/16s/gmrepo/metadata/gmrepo_microflow_ibd_control_mapping.tsv"),
    )
    p.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/processed/gmrepo_v1/metadata.csv"),
    )
    p.add_argument(
        "--gtdb-species-map",
        type=Path,
        default=Path("data/processed/gtdb_tree/species_to_leaf.parquet"),
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/processed/gmrepo_gtdb_species_v1"),
    )
    p.add_argument("--pseudocount-scale", type=int, default=PSEUDOCOUNT_SCALE_DEFAULT)
    p.add_argument("--chunksize", type=int, default=2_000_000)
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    if not args.raw_abundance.exists():
        raise FileNotFoundError(f"raw abundance not found: {args.raw_abundance}")
    if not args.gtdb_species_map.exists():
        raise FileNotFoundError(f"GTDB species map not found: {args.gtdb_species_map}")

    metadata = _load_metadata(args.metadata)
    mapping = _load_mapping_or_none(args.mapping)
    run_to_sample = _selected_run_to_sample(metadata=metadata, mapping=mapping)

    print(f"[meta] selected metadata samples: {metadata['sample_id'].nunique():,}")
    print(f"[meta] selected raw run/accession IDs: {len(run_to_sample):,}")

    gtdb_map = pd.read_parquet(args.gtdb_species_map)
    if "leaf_id" not in gtdb_map.columns:
        raise ValueError(f"GTDB species map must contain leaf_id; columns={list(gtdb_map.columns)}")
    gtdb_leaf_ids = set(gtdb_map["leaf_id"].astype(str))
    print(f"[gtdb] leaf IDs: {len(gtdb_leaf_ids):,}")

    species_rows = _stream_species_abundance(
        raw_abundance=args.raw_abundance,
        run_to_sample=run_to_sample,
        chunksize=args.chunksize,
    )

    taxids = sorted(species_rows["ncbi_taxon_id"].dropna().astype(int).unique().tolist())
    print(f"[tax] unique NCBI species taxids to resolve: {len(taxids):,}")

    lookup = _resolve_taxids_to_species(taxids)

    abundance, lookup_out, diag = _build_outputs(
        species_rows=species_rows,
        lookup=lookup,
        gtdb_leaf_ids=gtdb_leaf_ids,
        pseudocount_scale=args.pseudocount_scale,
    )

    args.out_root.mkdir(parents=True, exist_ok=True)

    abundance_path = args.out_root / "abundance.tsv"
    metadata_path = args.out_root / "metadata.csv"
    lookup_path = args.out_root / "ncbi_taxid_to_species.tsv"
    diag_path = args.out_root / "diagnostics.json"

    abundance.to_csv(abundance_path, sep="\t", index=False)
    metadata.to_csv(metadata_path, index=False)
    lookup_out.to_csv(lookup_path, sep="\t", index=False)

    with open(diag_path, "w") as fh:
        json.dump(diag, fh, indent=2)

    print("[done] wrote:")
    print(f"  abundance:   {abundance_path}  rows={len(abundance):,}")
    print(f"  metadata:    {metadata_path}  rows={len(metadata):,}")
    print(f"  lookup:      {lookup_path}  rows={len(lookup_out):,}")
    print(f"  diagnostics: {diag_path}")
    print()
    print("[diag]")
    print(f"  samples:              {diag['n_samples']}")
    print(f"  unique features:      {diag['n_unique_features']}")
    print(f"  GTDB matched features:{diag['n_gtdb_matched_features']}")
    print(f"  feature match rate:   {diag['feature_match_rate']:.2%}")
    print(f"  matched examples:     {diag['example_matched_features'][:5]}")
    print(f"  unmatched examples:   {diag['example_unmatched_features'][:5]}")

    if diag["n_gtdb_matched_features"] == 0:
        raise RuntimeError(
            "No output species matched GTDB leaf IDs. "
            "Check NCBI species naming vs GTDB canonical leaf labels."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
