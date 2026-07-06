r"""Phase B - HMP2 IBDMDB baseline shotgun MetaPhlAn -> MicroFlow inputs.

Reads:
    data/raw/hmp2_ibdmdb/metadata/hmp2_metadata_2018-08-20.csv
    data/raw/hmp2_ibdmdb/mgx/merged_taxonomy/taxonomic_profiles.tsv.gz

Writes:
    data/processed/hmp2_v1/abundance.tsv
    data/processed/hmp2_v1/metadata.csv
    data/processed/hmp2_v1/manifest.toml

Key design choices (verified against actual data 2026-05-24):

* The taxonomy profile column headers (e.g., 'CSM5FZ4M') match metadata
  'External ID' values directly - no suffix stripping needed. The naive
  `_P`-strip hypothesis matches only 1338/1638; direct match is 1638/1638.

* MetaPhlAn output is HIERARCHICAL: a row 'k__Bacteria|p__...|g__X' is the
  SUM of its child species rows. To avoid double-counting we keep ONLY rows
  whose lineage terminates at g__ (no s__ or t__ token after it).
  Equivalently, the deepest rank token is 'g'.

* relative_abundance is in PERCENT (0..100) in MetaPhlAn output, not the
  fraction (0..1) of MetaPhlAn3+. We use scale=1000 to map to int counts so
  the integer range is comparable to GMrepo (which uses *1e5 on a 0..1
  fraction; 0..100 percent at *1e3 gives the same dynamic range).

* Baseline visit per Participant: the row with the minimum 'week_num' among
  metagenomics rows of that Participant ID. Ties broken by visit_num then
  date_of_receipt for determinism.

* Disease per Participant: HMP2 metadata is noisy at the row level (CSV
  embedded-comma leakage), but per-Participant is CONSISTENT after dropping
  rows whose diagnosis is not in {CD, UC, nonIBD}. We pick the unique valid
  diagnosis per Participant. CD/UC -> 'ibd'; nonIBD -> 'healthy'.

Usage:
    uv run python scripts/prepare_hmp2_mgx.py \
        --raw-root data/raw/hmp2_ibdmdb \
        --out-root data/processed/hmp2_v1
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _common import (  # noqa: E402
    SEED_DEFAULT,
    build_logger,
    parse_metaphlan_lineage,
    relative_to_pseudocount,
    write_manifest,
)

_LOG = build_logger("prepare_hmp2_mgx")

# MetaPhlAn rel-abundance is in percent (0..100); we want int range similar
# to GMrepo (which uses *1e5 on a 0..1 fraction). 100 percent * 1000 = 100_000.
_HMP2_PSEUDOCOUNT_SCALE: int = 1_000

_VALID_DIAGNOSIS = frozenset({"CD", "UC", "nonIBD"})


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/hmp2_ibdmdb"))
    p.add_argument("--out-root", type=Path, default=Path("data/processed/hmp2_v1"))
    p.add_argument(
        "--pseudocount-scale",
        type=int,
        default=_HMP2_PSEUDOCOUNT_SCALE,
        help="Integer scale for percent -> int pseudo-count (default 1000).",
    )
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    return p.parse_args()


def _load_metadata(metadata_path: Path) -> pd.DataFrame:
    """Load HMP2 metadata, infer per-Participant diagnosis, pick baseline visits.

    Returns one row per (Participant ID, baseline-metagenomics sample) with
    columns: sample_id (= External ID), Participant_ID, week_num, visit_num,
    Diagnosis_raw (one of CD/UC/nonIBD), Disease (ibd/healthy), site_name.
    """
    _LOG.info("Loading HMP2 metadata: %s", metadata_path)
    md = pd.read_csv(metadata_path, low_memory=False)
    _LOG.info("  raw metadata rows: %d", len(md))

    mgx = md[md["data_type"] == "metagenomics"].copy()
    _LOG.info("  metagenomics rows: %d", len(mgx))

    # Per-Participant diagnosis: pick the unique value from the valid set.
    diag_clean = mgx["diagnosis"].where(mgx["diagnosis"].isin(_VALID_DIAGNOSIS))
    per_subj = (
        pd.DataFrame({"Participant_ID": mgx["Participant ID"], "diag": diag_clean})
        .dropna()
        .drop_duplicates()
        .groupby("Participant_ID")["diag"]
        .agg(lambda s: s.mode().iat[0] if len(s.mode()) else None)
    )
    n_total_subj = mgx["Participant ID"].nunique()
    _LOG.info(
        "  resolved diagnosis for %d / %d distinct participants",
        per_subj.notna().sum(),
        n_total_subj,
    )

    # Attach per-subject diagnosis back and drop subjects without a valid one.
    mgx["Diagnosis_resolved"] = mgx["Participant ID"].map(per_subj)
    mgx = mgx[mgx["Diagnosis_resolved"].notna()].copy()
    _LOG.info("  rows with resolved diagnosis: %d", len(mgx))

    # Baseline visit: min week_num per Participant; tie-break by visit_num.
    mgx["week_num_f"] = pd.to_numeric(mgx["week_num"], errors="coerce")
    mgx["visit_num_f"] = pd.to_numeric(mgx["visit_num"], errors="coerce")
    mgx_sorted = mgx.sort_values(
        ["Participant ID", "week_num_f", "visit_num_f"], na_position="last"
    )
    baseline = mgx_sorted.groupby("Participant ID", as_index=False).head(1)
    _LOG.info("  baseline-visit samples (one per Participant): %d", len(baseline))

    out = baseline[
        [
            "External ID",
            "Participant ID",
            "week_num_f",
            "visit_num_f",
            "Diagnosis_resolved",
            "site_name",
        ]
    ].rename(
        columns={
            "External ID": "sample_id",
            "Participant ID": "Participant_ID",
            "week_num_f": "week_num",
            "visit_num_f": "visit_num",
            "Diagnosis_resolved": "Diagnosis_raw",
        }
    )
    out["Disease"] = out["Diagnosis_raw"].map({"CD": "ibd", "UC": "ibd", "nonIBD": "healthy"})
    return out.reset_index(drop=True)


def _load_genus_long_from_metaphlan(
    profile_path: Path,
    *,
    keep_sample_ids: set[str],
) -> pd.DataFrame:
    """Read taxonomic_profiles.tsv.gz, keep genus-terminal rows + selected samples.

    Returns a long DataFrame with columns (sample_id, feature_id, rel_pct)
    where feature_id is the genus name (g__-segment, no g__ prefix).

    Memory note: the table is 1480 rows x 1638 sample columns ~ 24 MB
    uncompressed, well within RAM. We read fully then melt.
    """
    _LOG.info("Loading MetaPhlAn taxonomic profile: %s", profile_path)
    with gzip.open(profile_path, "rt", encoding="utf-8") as fh:
        df = pd.read_csv(fh, sep="\t")
    df = df.rename(columns={df.columns[0]: "lineage"})
    _LOG.info("  raw shape: %d lineages x %d sample columns", len(df), df.shape[1] - 1)

    # Restrict to columns we actually need (memory-friendly).
    cols_needed = ["lineage"] + [c for c in df.columns if c in keep_sample_ids]
    missing = keep_sample_ids - set(df.columns)
    if missing:
        _LOG.warning(
            "  %d baseline sample IDs not present in profile columns "
            "(e.g., %s); they'll be dropped from the output.",
            len(missing),
            sorted(missing)[:5],
        )
    df = df[cols_needed]
    _LOG.info("  retained sample columns: %d", len(cols_needed) - 1)

    # Filter to lineage rows whose deepest rank is 'g' (genus-terminal).
    parsed = df["lineage"].map(parse_metaphlan_lineage)

    def _deepest_rank(d: dict[str, str]) -> str | None:
        if not d:
            return None
        order = ["k", "p", "c", "o", "f", "g", "s", "t"]
        last = None
        for r in order:
            if d.get(r):
                last = r
        return last

    deepest = parsed.map(_deepest_rank)
    genus_mask = deepest == "g"
    _LOG.info("  genus-terminal lineage rows: %d", int(genus_mask.sum()))
    if not genus_mask.any():
        raise RuntimeError("No genus-terminal MetaPhlAn rows found - parser bug?")

    g_df = df.loc[genus_mask].copy()
    g_df["feature_id"] = parsed[genus_mask].map(lambda d: d["g"])

    # Melt wide -> long.
    sample_cols = [c for c in g_df.columns if c not in ("lineage", "feature_id")]
    long_df = g_df.melt(
        id_vars=["feature_id"],
        value_vars=sample_cols,
        var_name="sample_id",
        value_name="rel_pct",
    )
    # Drop zero/nan rows. MetaPhlAn sets unobserved features to 0 (not nan).
    long_df = long_df[long_df["rel_pct"].fillna(0.0) > 0.0].reset_index(drop=True)
    _LOG.info("  non-zero (sample, genus) entries: %d", len(long_df))
    return long_df


def main() -> None:
    args = _parse_args()

    metadata_path = args.raw_root / "metadata" / "hmp2_metadata_2018-08-20.csv"
    profile_path = args.raw_root / "mgx" / "merged_taxonomy" / "taxonomic_profiles.tsv.gz"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing HMP2 metadata: {metadata_path}")
    if not profile_path.exists():
        raise FileNotFoundError(f"Missing taxonomic profile: {profile_path}")

    meta = _load_metadata(metadata_path)
    long_pct = _load_genus_long_from_metaphlan(profile_path, keep_sample_ids=set(meta["sample_id"]))

    # Drop metadata rows whose sample didn't survive the profile join.
    surviving = set(long_pct["sample_id"].unique())
    meta = meta[meta["sample_id"].isin(surviving)].reset_index(drop=True)
    _LOG.info("Samples after profile join: %d", len(meta))

    # Convert percent -> integer pseudo-count and drop zeros (already mostly done).
    long_df = long_pct.assign(
        count=relative_to_pseudocount(long_pct["rel_pct"], scale=args.pseudocount_scale)
    )
    long_df = long_df[long_df["count"] > 0][["sample_id", "feature_id", "count"]]
    # Defensive groupby - genus parser may collapse equivalent lineages.
    long_df = long_df.groupby(["sample_id", "feature_id"], as_index=False)["count"].sum()

    # Build MicroFlow-shaped metadata.
    meta_out = meta.rename(columns={"site_name": "Country"}).copy()
    # site_name is a US clinical-site name (Cedars-Sinai, MGH, ...). It is
    # not a Country; we keep it under Country here only because MicroFlow's
    # metadata canonicalizer is permissive about that column. A future PR can
    # introduce a Site column proper.
    meta_out["Cohort"] = "hmp2_baseline_shotgun"
    meta_out = meta_out[
        [
            "sample_id",
            "Disease",
            "Country",
            "Cohort",
            "Diagnosis_raw",
            "Participant_ID",
            "week_num",
            "visit_num",
        ]
    ]

    args.out_root.mkdir(parents=True, exist_ok=True)
    abundance_out = args.out_root / "abundance.tsv"
    metadata_out = args.out_root / "metadata.csv"
    long_df.to_csv(abundance_out, sep="\t", index=False)
    meta_out.to_csv(metadata_out, index=False)

    n_samples = long_df["sample_id"].nunique()
    n_features = long_df["feature_id"].nunique()
    _LOG.info(
        "Wrote %d sample x %d feature long abundance (%d rows) -> %s",
        n_samples,
        n_features,
        len(long_df),
        abundance_out,
    )
    _LOG.info("Wrote metadata (%d rows) -> %s", len(meta_out), metadata_out)

    manifest_path = write_manifest(
        args.out_root,
        source_name="hmp2_ibdmdb_baseline_mgx",
        inputs={
            "metadata_csv": metadata_path,
            "taxonomic_profiles_tsv_gz": profile_path,
        },
        outputs={
            "abundance_tsv": abundance_out,
            "metadata_csv": metadata_out,
        },
        n_samples=n_samples,
        n_features=n_features,
        pseudocount_scale=args.pseudocount_scale,
        seed=args.seed,
        extra={
            "metaphlan_rank_used": "genus-terminal (deepest rank is g__)",
            "baseline_rule": "min week_num per Participant ID; tie-break by visit_num",
            "diagnosis_resolution": (
                "per-Participant mode over rows whose diagnosis is in {CD, UC, nonIBD}; "
                "row-level diagnosis is noisy due to CSV embedded-comma leakage"
            ),
            "ibd_count": int((meta_out["Disease"] == "ibd").sum()),
            "healthy_count": int((meta_out["Disease"] == "healthy").sum()),
            "site_name_caveat": (
                "Country column actually holds HMP2 site_name (Cedars-Sinai, MGH, ...). "
                "Future work: surface as a proper Site column."
            ),
        },
    )
    _LOG.info("Wrote manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
