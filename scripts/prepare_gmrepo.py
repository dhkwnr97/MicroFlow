r"""Phase A - GMrepo v3 amplicon-only IBD vs HC -> MicroFlow inputs.

Reads:
    data/raw/gmrepo/metadata/gmrepo_microflow_ibd_control_mapping.tsv
    data/raw/gmrepo/abundance/species_abundance.txt.gz

Writes:
    data/processed/gmrepo_v1/abundance.tsv  (long: sample_id, feature_id, count)
    data/processed/gmrepo_v1/metadata.csv   (sample_id, Disease, Country, Sex, Age, BMI, Cohort)
    data/processed/gmrepo_v1/manifest.toml

Usage (Han runs this):
    uv run python scripts/prepare_gmrepo.py \
        --raw-root data/raw/gmrepo \
        --out-root data/processed/gmrepo_v1

Design choices documented in
    C:\\Users\\dhkwn\\.claude\\plans\\run-these-in-order-compressed-rabin.md
in the Phase A section. Key choices:
  - experiment_type=="AMPLICON" only (16S V3-V4 subset).
  - {CD, UC} pooled to Disease="ibd"; HealthyControl -> Disease="healthy".
  - Stratified down-sample to IBD:HC = 1:1.5, seed=20260514.
  - count = int(round(relative_abundance * 1e5)); zeros dropped.
  - feature_id = "ncbi:<taxid>" (NCBI taxonomy id of the genus).
  - Multiple runs per sample -> sum counts at sample level.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow running the script from anywhere by adding its parent to sys.path.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _common import (  # noqa: E402  (sys.path tweak above)
    PSEUDOCOUNT_SCALE_DEFAULT,
    SEED_DEFAULT,
    build_logger,
    relative_to_pseudocount,
    stratified_downsample,
    write_manifest,
)

_LOG = build_logger("prepare_gmrepo")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/gmrepo"))
    p.add_argument("--out-root", type=Path, default=Path("data/processed/gmrepo_v1"))
    p.add_argument(
        "--experiment-type",
        default="AMPLICON",
        choices=("AMPLICON", "Metagenomics", "both"),
        help="Filter on the mapping experiment_type column. 'both' keeps all.",
    )
    p.add_argument(
        "--ibd-to-hc-ratio",
        type=float,
        default=1.5,
        help="Healthy:IBD ratio after down-sampling (default 1.5).",
    )
    p.add_argument("--pseudocount-scale", type=int, default=PSEUDOCOUNT_SCALE_DEFAULT)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    p.add_argument(
        "--chunksize",
        type=int,
        default=2_000_000,
        help="pandas read_csv chunksize for the abundance file (rows).",
    )
    return p.parse_args()


def _load_and_select_mapping(
    mapping_path: Path,
    *,
    experiment_type: str,
    ibd_to_hc_ratio: float,
    seed: int,
) -> pd.DataFrame:
    _LOG.info("Loading mapping: %s", mapping_path)
    mp = pd.read_csv(mapping_path, sep="\t", dtype=str)
    _LOG.info("  raw mapping rows: %d", len(mp))

    if experiment_type != "both":
        mp = mp[mp["experiment_type"] == experiment_type].copy()
        _LOG.info("  after experiment_type=%s filter: %d rows", experiment_type, len(mp))

    label_map = {"CD": "ibd", "UC": "ibd", "HealthyControl": "healthy"}
    mp = mp[mp["microflow_label"].isin(label_map)].copy()
    mp["Disease"] = mp["microflow_label"].map(label_map)
    _LOG.info(
        "  label counts: %s",
        dict(mp["Disease"].value_counts()),
    )

    mp = stratified_downsample(
        mp,
        label_col="Disease",
        target_ratio={"ibd": 1.0, "healthy": ibd_to_hc_ratio},
        seed=seed,
    )
    _LOG.info(
        "  after stratified down-sample (ibd:hc=1:%.1f): %d rows; per-label counts: %s",
        ibd_to_hc_ratio,
        len(mp),
        dict(mp["Disease"].value_counts()),
    )
    return mp


def _stream_abundance(
    abundance_gz: Path,
    *,
    selected_run_ids: set[str],
    chunksize: int,
) -> pd.DataFrame:
    """Stream species_abundance.txt.gz, keep genus rank and selected runs only."""
    _LOG.info("Streaming abundance from %s ...", abundance_gz)
    keep_chunks: list[pd.DataFrame] = []
    total_rows = 0
    kept_rows = 0
    for chunk in pd.read_csv(
        abundance_gz,
        sep="\t",
        compression="gzip",
        quotechar='"',
        dtype={
            "ncbi_taxon_id": "Int64",
            "taxon_rank_level": "string",
            "relative_abundance": "float64",
            "accession_id": "string",
        },
        usecols=[
            "ncbi_taxon_id",
            "taxon_rank_level",
            "relative_abundance",
            "accession_id",
        ],
        chunksize=chunksize,
    ):
        total_rows += len(chunk)
        chunk["accession_id"] = (
            chunk["accession_id"].astype(str).str.strip().str.replace('"', "", regex=False)
        )
        # Use a boolean mask combining genus + selected run.
        mask = (
            (chunk["taxon_rank_level"] == "genus")
            & (chunk["accession_id"].isin(selected_run_ids))
            & (chunk["ncbi_taxon_id"].notna())
            & (chunk["ncbi_taxon_id"] > 0)  # GMrepo uses -1 for unclassified
        )
        sub = chunk.loc[mask].copy()
        if not sub.empty:
            keep_chunks.append(sub)
            kept_rows += len(sub)
        _LOG.info("  scanned %d rows, kept %d so far", total_rows, kept_rows)

    if not keep_chunks:
        raise RuntimeError("No abundance rows matched the selection — check filters.")
    df = pd.concat(keep_chunks, ignore_index=True)
    _LOG.info("Abundance retained: %d rows across %d runs", len(df), df["accession_id"].nunique())
    # deb
    missing_runs = set(df["accession_id"].unique()) - selected_run_ids
    _LOG.info("mapped selected runs: %d", len(selected_run_ids))
    _LOG.info("retained abundance runs: %d", df["accession_id"].nunique())
    _LOG.info("missing runs after stream: %d", len(missing_runs))
    if missing_runs:
        _LOG.info("example missing runs: %s", list(missing_runs)[:20])

    return df


def _metadata_missing_fraction(series: pd.Series) -> float:
    text = series.astype("string").str.strip().str.lower()
    text_missing = text.isin(["", "unknown"]).fillna(False)
    return float((series.isna() | text_missing).mean())


def _build_outputs(
    *,
    mapping: pd.DataFrame,
    abundance: pd.DataFrame,
    pseudocount_scale: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapping = mapping.copy()
    mapping["run_id"] = mapping["run_id"].astype(str).str.strip().str.replace('"', "", regex=False)
    # Run -> sample collapse via mapping (one run belongs to one sample, but
    # one sample may have multiple runs).
    run_to_sample = mapping.set_index("run_id")["sample_id"].to_dict()
    abundance["sample_id"] = abundance["accession_id"].map(run_to_sample)

    missing_mask = abundance["sample_id"].isna()

    if missing_mask.any():
        missing_ids = abundance.loc[missing_mask, "accession_id"].unique()

        _LOG.warning(
            "Dropping %d unmapped abundance rows across %d run_ids",
            int(missing_mask.sum()),
            len(missing_ids),
        )

        _LOG.warning(
            "Example unmapped run_ids: %s",
            list(missing_ids[:20]),
        )

        abundance = abundance.loc[~missing_mask].copy()

    abundance["feature_id"] = "ncbi:" + abundance["ncbi_taxon_id"].astype("Int64").astype(str)
    abundance["count"] = relative_to_pseudocount(
        abundance["relative_abundance"], scale=pseudocount_scale
    )
    # Sum runs that map to the same sample_id; same feature_id.
    long_df = abundance.groupby(["sample_id", "feature_id"], as_index=False)["count"].sum()
    long_df = long_df[long_df["count"] > 0].reset_index(drop=True)

    # Build metadata: collapse to sample-level (one row per sample).
    meta_cols = ["sample_id", "Disease", "country", "sex", "host_age", "BMI"]
    meta = (
        mapping[meta_cols + ["microflow_label"]]
        .drop_duplicates(subset=["sample_id"])
        .rename(columns={"country": "Country", "sex": "Sex", "host_age": "Age"})
        .copy()
    )
    meta["Cohort"] = "gmrepo_amplicon"
    for column in ("Age", "BMI"):
        meta[column] = pd.to_numeric(meta[column], errors="coerce")
    # Drop the raw label; Disease is the canonical one.
    meta = meta.drop(columns=["microflow_label"])

    # Drop metadata rows for samples that had no surviving abundance (e.g.,
    # all relative_abundance values rounded to 0 at the requested scale).
    surviving = set(long_df["sample_id"].unique())
    meta = meta[meta["sample_id"].isin(surviving)].reset_index(drop=True)

    return long_df, meta


def main() -> None:
    args = _parse_args()

    mapping_path = args.raw_root / "metadata" / "gmrepo_microflow_ibd_control_mapping.tsv"
    abundance_path = args.raw_root / "abundance" / "species_abundance.txt.gz"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Missing mapping TSV: {mapping_path}")
    if not abundance_path.exists():
        raise FileNotFoundError(f"Missing abundance file: {abundance_path}")

    mapping = _load_and_select_mapping(
        mapping_path,
        experiment_type=args.experiment_type,
        ibd_to_hc_ratio=args.ibd_to_hc_ratio,
        seed=args.seed,
    )
    selected_run_ids = set(
        mapping["run_id"]
        .astype(str)
        .str.strip()
        .str.replace('"', "", regex=False)
        .dropna()
        .unique()
    )
    _LOG.info("Selected %d unique run_ids", len(selected_run_ids))

    abundance = _stream_abundance(
        abundance_path,
        selected_run_ids=selected_run_ids,
        chunksize=args.chunksize,
    )

    long_df, meta = _build_outputs(
        mapping=mapping,
        abundance=abundance,
        pseudocount_scale=args.pseudocount_scale,
    )

    args.out_root.mkdir(parents=True, exist_ok=True)
    abundance_out = args.out_root / "abundance.tsv"
    metadata_out = args.out_root / "metadata.csv"

    long_df.to_csv(abundance_out, sep="\t", index=False)
    meta.to_csv(metadata_out, index=False)

    _LOG.info(
        "metadata missingness: Age=%.3f, BMI=%.3f, Sex=%.3f, Country=%.3f",
        _metadata_missing_fraction(meta["Age"]),
        _metadata_missing_fraction(meta["BMI"]),
        _metadata_missing_fraction(meta["Sex"]),
        _metadata_missing_fraction(meta["Country"]),
    )

    n_samples = long_df["sample_id"].nunique()
    n_features = long_df["feature_id"].nunique()
    _LOG.info(
        "Wrote %d sample x %d feature long abundance table (%d rows) -> %s",
        n_samples,
        n_features,
        len(long_df),
        abundance_out,
    )
    _LOG.info("Wrote metadata (%d rows) -> %s", len(meta), metadata_out)

    manifest_path = write_manifest(
        args.out_root,
        source_name="gmrepo_v3_amplicon",
        inputs={
            "mapping_tsv": mapping_path,
            "species_abundance_gz": abundance_path,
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
            "experiment_type": args.experiment_type,
            "ibd_to_hc_ratio": args.ibd_to_hc_ratio,
            "ibd_count": int((meta["Disease"] == "ibd").sum()),
            "healthy_count": int((meta["Disease"] == "healthy").sum()),
            "notes": (
                "Relative abundance -> int(round(rel * scale)); CLR scale-invariance "
                "preserves downstream signal. Multi-run -> single sample collapsed by "
                "groupby(sample_id, feature_id).sum()."
            ),
        },
    )
    _LOG.info("Wrote manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
