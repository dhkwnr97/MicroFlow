r"""Phase C - Human Microbiome Compendium 16S IBD subset -> MicroFlow inputs.

Reads:
    data/raw/hmc/zenodo_v1.1.1/metadata/projects.csv
    data/raw/hmc/zenodo_v1.1.1/metadata/sample_metadata.tsv
    data/raw/hmc/zenodo_v1.1.1/taxonomy/taxonomic_table.csv.gz

Writes:
    data/processed/hmc_v1/abundance.tsv
    data/processed/hmc_v1/metadata.csv
    data/processed/hmc_v1/manifest.toml

Key design choices (verified against actual data 2026-05-24):

* HMC sample-ID key is **{project}_{srr}** (a composite). Verified perfect
  intersection (168,464) with taxonomic_table.csv.gz 'sample' column.
  srs alone (DRS...) does NOT match; srr alone does not match.

* HMC has NO per-sample disease label. Disease is project-level only,
  via projects.csv 'condition' free-text column. We therefore restrict to
  projects whose condition string is unambiguously IBD-only or healthy-only.
  Mixed-cohort projects (e.g., 'IBD + healthy') are excluded by default
  because we cannot tell which samples are which. The classification rule
  is implemented in classify_project_condition() - HAN OWNS THIS FUNCTION.

* taxonomic_table.csv.gz is wide: row=sample, columns are dotted taxonomy
  strings like 'Bacteria.Bacillota...Lactobacillaceae.Lactiplantibacillus'.
  We extract the 6th segment (genus) and sum within genus (defensive: most
  columns are already unique at genus).

* relative_abundance is on the [0, 1] fraction simplex (verified on a few
  rows; rows should sum to ~1.0). count = int(round(value * 1e5)).

Usage:
    uv run python scripts/prepare_hmc.py \
        --raw-root data/raw/hmc/zenodo_v1.1.1 \
        --out-root data/processed/hmc_v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _common import (  # noqa: E402
    PSEUDOCOUNT_SCALE_DEFAULT,
    SEED_DEFAULT,
    build_logger,
    parse_taxonomy_string_to_genus,
    relative_to_pseudocount,
    write_manifest,
)

_LOG = build_logger("prepare_hmc")


# ---------------------------------------------------------------------------
# HAN-OWNED: project-condition -> disease label classifier
# ---------------------------------------------------------------------------
def classify_project_condition(
    condition: str | None,
    *,
    subjects: str | None = None,
    notes: str | None = None,
) -> Literal["ibd", "healthy", "exclude"]:
    """Map an HMC project's condition string to a MicroFlow disease label.

    This is a *project-level* label that gets broadcast to every sample in
    the project. Decisions here directly determine the Phase C cohort
    composition - get this right.

    Examples of HMC condition strings seen in the wild (n_projects in [] ):
      Strictly IBD (currently mapped to 'ibd'):
        - "IBD" [several]
        - "Crohn's Disease"
        - "Ulcerative Colitis"
        - "inflammatory bowel disease"
        - "Crohn's disease spondyloarthritis"  <- arthritis comorbidity
        - "Primary Sclerosing Cholangitis-Inflammatory Bowel Disease"
        - "Hirschsprung-associated enterocolitis"  <- enterocolitis, not IBD per se
      Strictly healthy:
        - "healthy"  [76 projects]
      Mixed (no per-sample disease label available in HMC):
        - "IBD + healthy"
        - "ulcerative colitis + healthy"
        - "UC, IBD and healthy"
        - "IBD + UC + healthy"
        - "Crohn's Disease, Ulcerative Colitis"
      Other (not for this case study):
        - "colorectal cancer", "T2D", "asthma", "HIV", "preterm", ...

    Trade-offs Han should weigh:
      * Strict vs. permissive IBD inclusion: should "Crohn's disease
        spondyloarthritis" count as IBD? The microbiome signal in
        IBD-with-arthritis vs IBD-only is reportedly similar
        (Tito 2017, Picchianti-Diamanti 2018) but heterogeneous.
      * "Primary Sclerosing Cholangitis-IBD" is unambiguously IBD on the gut
        axis but PSC adds biliary signal. Probably include.
      * "Hirschsprung-associated enterocolitis" is enterocolitis but NOT
        IBD per the ICD classification. Probably exclude.
      * Should mixed-cohort projects be wholly excluded, or should we keep
        them and broadcast a label like 'mixed' (and then drop downstream)?
        Currently the function only returns ibd/healthy/exclude, but adding
        a fourth value is OK if Han wants per-sample handling later.

    TODO (Han): Implement the classification rule here.

    Return one of:
        'ibd'      - all samples in the project are IBD cases
        'healthy'  - all samples are healthy controls
        'exclude'  - drop the whole project from Phase C

    Default rule (Han can refine):

    * Exact-match 'healthy' (case-insensitive, trimmed) -> 'healthy'.
    * If the condition contains any *exclusion keyword*
      ('healthy', 'control', 'normal', '+', ',', ' and ', ' vs ', ' with ',
      'mixed', 'cancer', 'crc', 'cdi', 'diabetes', 't1d', 't2d',
      'rheumatoid', 'parkinson', 'hiv', 'sclerosis', 'cirrhosis', 'asthma',
      'preterm', 'obese', 'overweight') -> 'exclude'. The '+'/'and'/','
      forms catch *mixed cohorts* where we cannot tell case vs control at
      the sample level.
    * If the remaining condition matches an IBD pattern
      ('ibd', 'crohn', 'colitis', 'inflammatory bowel') AND does not also
      contain a non-IBD inflammatory enterocolitis qualifier
      ('hirschsprung', 'pseudomembranous', 'radiation', 'ischemic',
      'necrotizing') -> 'ibd'. This includes comorbid IBD presentations
      (e.g., 'Crohn's disease spondyloarthritis', 'PSC-IBD') which carry
      a primarily-IBD microbiome signal (Tito 2017, Kummen 2017).
    * Otherwise -> 'exclude'.
    """
    import re as _re

    if condition is None:
        return "exclude"
    raw = str(condition).strip()
    if not raw:
        return "exclude"
    lower = raw.lower()

    # Strict healthy-only match (the most common form is literally 'healthy').
    if lower in {"healthy", "healthy controls", "control", "controls", "normal"}:
        return "healthy"

    # Mixed-cohort heuristics: any project that lists multiple conditions in
    # one cell cannot be cleanly labelled at the sample level.
    mixed_markers = (
        " + ",
        " and ",
        ", ",
        " vs ",
        " with ",
        " mixed ",
    )
    if any(m in f" {lower} " for m in mixed_markers):
        return "exclude"

    # Hard-exclude any project whose condition mentions a non-IBD disease
    # the FINAL_03 cohort definition rules out for Phase C.
    excluded_keywords = (
        "cancer",
        "carcinoma",
        "tumor",
        "tumour",
        "adenoma",
        "crc",
        "cdi",
        "diabetes",
        "t1d",
        "t2d",
        "rheumatoid",
        "parkinson",
        "hiv",
        "sclerosis",  # blocks 'multiple sclerosis'; the PSC-IBD case
        #  is handled by the IBD-pattern branch BEFORE this rule.
        "cirrhosis",
        "asthma",
        "preterm",
        "obese",
        "overweight",
        "transplant",  # HSCT etc.
        "icu",
        "critically ill",
    )

    ibd_pattern = _re.compile(r"\b(ibd|crohn|colitis|inflammatory\s+bowel)\b", _re.IGNORECASE)
    is_ibd_like = bool(ibd_pattern.search(raw))

    # PSC-IBD or 'Crohn's disease spondyloarthritis' are IBD comorbidities
    # whose gut-microbiome signal is dominated by IBD (Tito 2017, Kummen 2017).
    # We accept them as IBD BEFORE the broad 'sclerosis' exclusion fires.
    if is_ibd_like:
        non_ibd_enterocolitis = (
            "hirschsprung",
            "pseudomembranous",
            "radiation enterocolitis",
            "ischemic",
            "necrotizing",
        )
        if any(k in lower for k in non_ibd_enterocolitis):
            return "exclude"
        return "ibd"

    if any(k in lower for k in excluded_keywords):
        return "exclude"

    return "exclude"


# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/hmc/zenodo_v1.1.1"))
    p.add_argument("--out-root", type=Path, default=Path("data/processed/hmc_v1"))
    p.add_argument("--pseudocount-scale", type=int, default=PSEUDOCOUNT_SCALE_DEFAULT)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    return p.parse_args()


def _load_project_labels(projects_csv: Path) -> pd.DataFrame:
    """Read projects.csv and apply classify_project_condition() row-wise.

    Returns a DataFrame with columns (project, Disease) for only the
    'ibd' and 'healthy' projects; 'exclude' rows are dropped here.
    """
    _LOG.info("Loading projects: %s", projects_csv)
    pj = pd.read_csv(projects_csv)
    _LOG.info("  raw project rows: %d (cols=%s)", len(pj), list(pj.columns))

    # Strip BOM from leading column name if present.
    pj.columns = [c.lstrip("﻿") for c in pj.columns]

    labels = pj.apply(
        lambda r: classify_project_condition(
            r.get("condition"),
            subjects=r.get("subjects"),
            notes=r.get("notes"),
        ),
        axis=1,
    )
    pj["Disease_project"] = labels
    counts = pj["Disease_project"].value_counts().to_dict()
    _LOG.info("  project classification: %s", counts)

    keep = pj[pj["Disease_project"].isin({"ibd", "healthy"})].copy()
    keep["Disease"] = keep["Disease_project"]
    return keep[["project", "Disease", "condition"]].reset_index(drop=True)


def _load_sample_metadata(
    sample_metadata_tsv: Path,
    *,
    project_labels: pd.DataFrame,
) -> pd.DataFrame:
    """Load sample_metadata.tsv and inner-join with the kept projects."""
    _LOG.info("Loading sample metadata: %s", sample_metadata_tsv)
    sm = pd.read_csv(sample_metadata_tsv, sep="\t", dtype=str)
    _LOG.info("  raw sample rows: %d", len(sm))

    merged = sm.merge(project_labels, on="project", how="inner")
    merged["sample_id"] = merged["project"] + "_" + merged["srr"]
    _LOG.info("  samples after project filter: %d", len(merged))
    _LOG.info(
        "  label balance: %s",
        dict(merged["Disease"].value_counts()),
    )
    return merged


def _load_abundance_long(
    taxonomy_csv_gz: Path,
    *,
    keep_sample_ids: set[str],
    pseudocount_scale: int,
) -> pd.DataFrame:
    """Load HMC wide taxonomy table, restrict to keep_sample_ids, melt to long.

    Returns columns (sample_id, feature_id, count) with integer counts > 0.
    """
    _LOG.info("Loading HMC taxonomy table: %s", taxonomy_csv_gz)
    df = pd.read_csv(taxonomy_csv_gz, compression="gzip", index_col=0)
    _LOG.info("  raw shape: %d samples x %d taxa columns", len(df), df.shape[1] - 1)

    if "sample" in df.columns:
        df = df.set_index("sample")
    else:
        raise RuntimeError(
            "Expected a 'sample' column after the unnamed index in taxonomic_table; "
            "got columns: %s" % list(df.columns[:5])
        )

    # Restrict to our keep_set FIRST (huge memory win - 168k -> a few k rows).
    available = df.index.intersection(list(keep_sample_ids))
    df = df.loc[available]
    _LOG.info("  retained sample rows: %d", len(df))
    if df.empty:
        raise RuntimeError("No sample rows survived the keep_sample_ids filter.")

    # Map column (full taxonomy string) -> genus name; drop columns with no genus.
    col_to_genus = {c: parse_taxonomy_string_to_genus(c) for c in df.columns}
    unmappable = [c for c, g in col_to_genus.items() if g is None]
    _LOG.info(
        "  columns with no parseable genus dropped: %d / %d",
        len(unmappable),
        len(df.columns),
    )
    df = df.drop(columns=unmappable)
    df.columns = [col_to_genus[c] for c in df.columns]

    # Same genus name may appear in multiple columns (different orders/families).
    # Sum within genus.
    df = df.groupby(df.columns, axis=1).sum()
    _LOG.info("  after collapsing duplicate genus columns: %d genus features", df.shape[1])

    # Convert percent/fraction to integer pseudo-count. HMC is on [0,1] fractions.
    df = df.astype("float64")
    counts_wide = df.apply(
        lambda col: relative_to_pseudocount(col, scale=pseudocount_scale),
        axis=0,
    )

    # Wide -> long, drop zeros.
    long_df = counts_wide.stack(future_stack=True).rename("count").reset_index()
    long_df.columns = ["sample_id", "feature_id", "count"]
    long_df = long_df[long_df["count"] > 0].reset_index(drop=True)
    _LOG.info("  non-zero (sample, genus) long rows: %d", len(long_df))
    return long_df


def main() -> None:
    args = _parse_args()

    projects_csv = args.raw_root / "metadata" / "projects.csv"
    sample_metadata_tsv = args.raw_root / "metadata" / "sample_metadata.tsv"
    taxonomy_csv_gz = args.raw_root / "taxonomy" / "taxonomic_table.csv.gz"
    for pth in (projects_csv, sample_metadata_tsv, taxonomy_csv_gz):
        if not pth.exists():
            raise FileNotFoundError(f"Missing HMC asset: {pth}")

    project_labels = _load_project_labels(projects_csv)
    sample_meta = _load_sample_metadata(sample_metadata_tsv, project_labels=project_labels)
    keep_sample_ids = set(sample_meta["sample_id"])

    long_df = _load_abundance_long(
        taxonomy_csv_gz,
        keep_sample_ids=keep_sample_ids,
        pseudocount_scale=args.pseudocount_scale,
    )

    surviving = set(long_df["sample_id"].unique())
    sample_meta = sample_meta[sample_meta["sample_id"].isin(surviving)].copy()

    meta_out = pd.DataFrame(
        {
            "sample_id": sample_meta["sample_id"],
            "Disease": sample_meta["Disease"],
            "Country": sample_meta["iso"],
            "Region": sample_meta["region"],
            "Cohort": "hmc_16s",
            "project_id": sample_meta["project"],
            "instrument": sample_meta["instrument"],
            "project_condition": sample_meta["condition"],
        }
    ).reset_index(drop=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    abundance_out = args.out_root / "abundance.tsv"
    metadata_out = args.out_root / "metadata.csv"
    long_df.to_csv(abundance_out, sep="\t", index=False)
    meta_out.to_csv(metadata_out, index=False)

    n_samples = long_df["sample_id"].nunique()
    n_features = long_df["feature_id"].nunique()
    _LOG.info(
        "Wrote abundance (%d rows, %d samples x %d genera) -> %s",
        len(long_df),
        n_samples,
        n_features,
        abundance_out,
    )
    _LOG.info("Wrote metadata (%d rows) -> %s", len(meta_out), metadata_out)

    manifest_path = write_manifest(
        args.out_root,
        source_name="human_microbiome_compendium_zenodo_v1.1.1",
        inputs={
            "projects_csv": projects_csv,
            "sample_metadata_tsv": sample_metadata_tsv,
            "taxonomic_table_csv_gz": taxonomy_csv_gz,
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
            "sample_id_construction": "{project}_{srr}",
            "disease_label_origin": (
                "project-level only via classify_project_condition(); HMC has no "
                "per-sample disease column."
            ),
            "ibd_count": int((meta_out["Disease"] == "ibd").sum()),
            "healthy_count": int((meta_out["Disease"] == "healthy").sum()),
            "kept_projects": int(meta_out["project_id"].nunique()),
        },
    )
    _LOG.info("Wrote manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
