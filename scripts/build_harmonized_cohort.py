r"""Phase D - Concatenate three cohorts into a harmonized IBD dataset.

Reads (each phase's outputs):
    data/processed/gmrepo_v1/{abundance.tsv, metadata.csv}
    data/processed/hmp2_v1/{abundance.tsv, metadata.csv}
    data/processed/hmc_v1/{abundance.tsv, metadata.csv}
    scripts/assets/ncbi_taxid_to_genus.tsv  (optional - see notes below)

Writes:
    data/processed/harmonized_ibd_v1/abundance.tsv
    data/processed/harmonized_ibd_v1/metadata.csv
    data/processed/harmonized_ibd_v1/manifest.toml

Feature-space harmonization strategy:
  * HMC and HMP2 use Latin genus names as feature_id already (e.g.,
    'Bacteroides', 'Faecalibacterium').
  * GMrepo uses 'ncbi:<taxid>' as feature_id (NCBI Taxonomy IDs).
  * If `scripts/assets/ncbi_taxid_to_genus.tsv` exists (built via
    build_ncbi_genus_lookup.py), we remap GMrepo feature_ids to genus
    names. Otherwise we keep the two namespaces side-by-side - LightGBM
    treats them as separate features (a pipeline-validation degradation,
    not a correctness bug).

Sample-ID disambiguation:
  Each source's sample_ids are prefixed with cohort tag to guarantee
  uniqueness across cohorts:
      gmrepo:DRS020620, hmp2:CSM5FZ4M, hmc:PRJDB11894_DRR304700
  This also makes Cohort column derivation trivial downstream.

The output is plain MicroFlow-shaped: long-format abundance + metadata CSV
with a Cohort column. Downstream `microflow analyze --target Disease`
treats this as a single cohort and won't use Cohort as a feature (yet);
that's expected and tracked in the plan file as a follow-up.

Usage:
    uv run python scripts/build_harmonized_cohort.py \
        --processed-root data/processed \
        --out-root data/processed/harmonized_ibd_v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _common import (  # noqa: E402
    PSEUDOCOUNT_SCALE_DEFAULT,
    SEED_DEFAULT,
    build_logger,
    write_manifest,
)

_LOG = build_logger("build_harmonized_cohort")

_COHORT_DIRS = {
    "gmrepo": "gmrepo_v1",
    "hmp2": "hmp2_v1",
    "hmc": "hmc_v1",
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    p.add_argument("--out-root", type=Path, default=Path("data/processed/harmonized_ibd_v1"))
    p.add_argument(
        "--ncbi-genus-lookup",
        type=Path,
        default=Path("scripts/assets/ncbi_taxid_to_genus.tsv"),
        help="Optional lookup table; remap ncbi:<taxid> -> genus name.",
    )
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    return p.parse_args()


def _load_cohort(name: str, processed_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort_dir = processed_root / _COHORT_DIRS[name]
    abundance_path = cohort_dir / "abundance.tsv"
    metadata_path = cohort_dir / "metadata.csv"
    if not abundance_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing Phase outputs for cohort {name!r}: "
            f"{abundance_path} or {metadata_path}. Run prepare_{name}*.py first."
        )
    abundance = pd.read_csv(abundance_path, sep="\t")
    metadata = pd.read_csv(metadata_path)
    _LOG.info(
        "  %s: %d abundance rows, %d metadata rows",
        name,
        len(abundance),
        len(metadata),
    )
    return abundance, metadata


def _maybe_load_lookup(path: Path) -> dict[int, str] | None:
    if not path.exists():
        _LOG.warning(
            "NCBI taxid -> genus lookup not found at %s; "
            "GMrepo features will keep 'ncbi:<taxid>' namespace.",
            path,
        )
        return None
    df = pd.read_csv(path, sep="\t")
    keep = df[df["genus_name"].notna() & (df["genus_name"].astype(str).str.len() > 0)]
    lookup = dict(
        zip(
            keep["ncbi_taxon_id"].astype(int),
            keep["genus_name"].astype(str),
            strict=True,
        )
    )
    _LOG.info(
        "Loaded NCBI lookup: %d resolved / %d total taxids",
        len(lookup),
        len(df),
    )
    return lookup


def _remap_gmrepo_features(
    abundance: pd.DataFrame, *, lookup: dict[int, str] | None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """If lookup provided, remap 'ncbi:N' -> genus_name; else passthrough.

    Returns (remapped_abundance, diag) where diag has counts of mapped/unmapped.
    """
    if lookup is None:
        return abundance, {"mapped": 0, "unmapped": abundance["feature_id"].nunique()}

    is_ncbi = abundance["feature_id"].str.startswith("ncbi:")
    taxids = abundance.loc[is_ncbi, "feature_id"].str.removeprefix("ncbi:").astype(int)
    mapped_names = taxids.map(lookup)
    abundance = abundance.copy()
    # For NCBI features that we resolved, replace; for those we didn't, drop.
    resolved_mask = is_ncbi & mapped_names.notna().reindex(abundance.index, fill_value=False)
    unresolved_mask = is_ncbi & ~resolved_mask
    n_unresolved = int(unresolved_mask.sum())
    if n_unresolved:
        _LOG.warning(
            "Dropping %d GMrepo rows whose taxid did not resolve to a genus",
            n_unresolved,
        )
        abundance = abundance.loc[~unresolved_mask].copy()
    abundance.loc[abundance["feature_id"].str.startswith("ncbi:"), "feature_id"] = (
        abundance.loc[abundance["feature_id"].str.startswith("ncbi:"), "feature_id"]
        .str.removeprefix("ncbi:")
        .astype(int)
        .map(lookup)
    )
    diag = {
        "mapped": int(resolved_mask.sum()),
        "unmapped": n_unresolved,
    }
    return abundance, diag


def main() -> None:
    args = _parse_args()

    lookup = _maybe_load_lookup(args.ncbi_genus_lookup)

    abundance_pieces: list[pd.DataFrame] = []
    metadata_pieces: list[pd.DataFrame] = []
    diag_per_cohort: dict[str, dict[str, int]] = {}

    for name in _COHORT_DIRS:
        _LOG.info("Loading cohort %s ...", name)
        ab, md = _load_cohort(name, args.processed_root)
        if name == "gmrepo":
            ab, diag = _remap_gmrepo_features(ab, lookup=lookup)
            diag_per_cohort["gmrepo_lookup"] = diag

        # Prefix sample_id to avoid cross-cohort collision.
        prefix = f"{name}:"
        ab = ab.copy()
        ab["sample_id"] = prefix + ab["sample_id"].astype(str)
        md = md.copy()
        md["sample_id"] = prefix + md["sample_id"].astype(str)

        if "Cohort" not in md.columns:
            md["Cohort"] = name
        abundance_pieces.append(ab[["sample_id", "feature_id", "count"]])
        metadata_pieces.append(md)

    abundance_all = pd.concat(abundance_pieces, ignore_index=True)
    # Same genus may appear in multiple cohorts for the same sample? No -
    # we prefixed sample_ids by cohort, so (sample_id, feature_id) tuples
    # are disjoint at the sample_id axis. Still, defensive groupby:
    abundance_all = abundance_all.groupby(["sample_id", "feature_id"], as_index=False)[
        "count"
    ].sum()
    abundance_all = abundance_all[abundance_all["count"] > 0].reset_index(drop=True)

    # Metadata schema may differ across cohorts; align on the common subset
    # plus 'Cohort' tag and 'Disease' (the target).
    common_cols = ["sample_id", "Disease", "Cohort"]
    optional_cols = [
        "Country",
        "Region",
        "Sex",
        "Age",
        "BMI",
        "project_id",
        "instrument",
        "Participant_ID",
    ]
    metadata_pieces_aligned = []
    for md in metadata_pieces:
        present_optional = [c for c in optional_cols if c in md.columns]
        metadata_pieces_aligned.append(md[common_cols + present_optional])
    metadata_all = pd.concat(metadata_pieces_aligned, ignore_index=True, sort=False)

    # Drop metadata rows whose sample didn't survive feature filtering.
    surviving = set(abundance_all["sample_id"].unique())
    metadata_all = metadata_all[metadata_all["sample_id"].isin(surviving)].reset_index(drop=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    abundance_out = args.out_root / "abundance.tsv"
    metadata_out = args.out_root / "metadata.csv"
    abundance_all.to_csv(abundance_out, sep="\t", index=False)
    metadata_all.to_csv(metadata_out, index=False)

    n_samples = abundance_all["sample_id"].nunique()
    n_features = abundance_all["feature_id"].nunique()
    _LOG.info(
        "Harmonized: %d samples x %d genus features (%d abundance rows) -> %s",
        n_samples,
        n_features,
        len(abundance_all),
        abundance_out,
    )
    _LOG.info(
        "Cohort breakdown: %s",
        dict(metadata_all["Cohort"].value_counts()),
    )
    _LOG.info(
        "Disease breakdown: %s",
        dict(metadata_all["Disease"].value_counts()),
    )

    manifest_path = write_manifest(
        args.out_root,
        source_name="harmonized_ibd_v1",
        inputs={
            f"{name}_abundance": args.processed_root / d / "abundance.tsv"
            for name, d in _COHORT_DIRS.items()
        }
        | {
            f"{name}_metadata": args.processed_root / d / "metadata.csv"
            for name, d in _COHORT_DIRS.items()
        }
        | (
            {"ncbi_taxid_to_genus": args.ncbi_genus_lookup}
            if args.ncbi_genus_lookup.exists()
            else {}
        ),
        outputs={
            "abundance_tsv": abundance_out,
            "metadata_csv": metadata_out,
        },
        n_samples=n_samples,
        n_features=n_features,
        pseudocount_scale=PSEUDOCOUNT_SCALE_DEFAULT,
        seed=args.seed,
        extra={
            "harmonization_strategy": (
                "Latin genus names; GMrepo NCBI-taxid features remapped if "
                "scripts/assets/ncbi_taxid_to_genus.tsv exists, else kept as "
                "'ncbi:<taxid>' namespace."
            ),
            "sample_id_prefix": "{cohort}:",
            "ncbi_lookup_used": lookup is not None,
            "ncbi_lookup_diag": diag_per_cohort.get("gmrepo_lookup", {}),
            "cohort_breakdown": {
                str(k): int(v) for k, v in metadata_all["Cohort"].value_counts().items()
            },
            "disease_breakdown": {
                str(k): int(v) for k, v in metadata_all["Disease"].value_counts().items()
            },
        },
    )
    _LOG.info("Wrote manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
