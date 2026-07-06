"""Optional: build scripts/assets/ncbi_taxid_to_genus.tsv from ete3 NCBITaxa.

Run this ONCE before Phase D if you want GMrepo NCBI-taxid feature_ids
('ncbi:541000') to be remapped to genus names ('Bacteroides') in the
harmonized cohort. If you skip this step, build_harmonized_cohort.py will
just preserve the two feature namespaces side-by-side - downstream LightGBM
still works, but cross-cohort feature alignment is weakened.

ete3 downloads the NCBI taxonomy SQLite dump on first call (~50 MB to
~/.etetoolkit/), which is then cached. No external API.

Usage:
    uv run python scripts/build_ncbi_genus_lookup.py \
        --gmrepo-abundance data/processed/gmrepo_v1/abundance.tsv \
        --out scripts/assets/ncbi_taxid_to_genus.tsv

Output: TSV with two columns (ncbi_taxon_id, genus_name). Missing taxids
(those whose genus rank cannot be resolved) are written with genus_name="".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _common import build_logger  # noqa: E402

_LOG = build_logger("build_ncbi_genus_lookup")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gmrepo-abundance",
        type=Path,
        default=Path("data/processed/gmrepo_v1/abundance.tsv"),
    )
    p.add_argument("--out", type=Path, default=Path("scripts/assets/ncbi_taxid_to_genus.tsv"))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.gmrepo_abundance.exists():
        raise FileNotFoundError(
            f"Need Phase A output {args.gmrepo_abundance} (run prepare_gmrepo.py first)."
        )

    try:
        from ete3 import NCBITaxa  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "ete3 not installed. Run `uv add --dev ete3` or skip this step "
            "(build_harmonized_cohort.py is OK without the lookup)."
        ) from exc

    # Extract unique NCBI taxids from Phase A.
    _LOG.info("Reading Phase A abundance to enumerate taxids ...")
    df = pd.read_csv(args.gmrepo_abundance, sep="\t", usecols=["feature_id"])
    taxids = df["feature_id"].dropna().astype(str).str.removeprefix("ncbi:").astype(int).unique()
    _LOG.info("  unique taxids in GMrepo Phase A: %d", len(taxids))

    _LOG.info("Initializing ete3 NCBITaxa (first run downloads ~50 MB) ...")
    ncbi = NCBITaxa()

    # For each taxid, walk its lineage to find the rank=='genus' ancestor.
    _LOG.info("Resolving genus rank for each taxid ...")
    rows: list[tuple[int, str]] = []
    n_missing = 0
    for tid in taxids:
        try:
            lineage = ncbi.get_lineage(tid) or []
            ranks = ncbi.get_rank(lineage)  # dict taxid -> rank
            names = ncbi.get_taxid_translator(lineage)
            genus_taxid = next((t for t, r in ranks.items() if r == "genus"), None)
            if genus_taxid is None:
                rows.append((int(tid), ""))
                n_missing += 1
            else:
                rows.append((int(tid), names[genus_taxid]))
        except Exception as exc:
            _LOG.warning("taxid %s lookup failed: %s", tid, exc)
            rows.append((int(tid), ""))
            n_missing += 1

    _LOG.info("  resolved: %d / missing: %d", len(rows) - n_missing, n_missing)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["ncbi_taxon_id", "genus_name"]).to_csv(
        args.out, sep="\t", index=False
    )
    _LOG.info("Wrote lookup -> %s (%d rows)", args.out, len(rows))


if __name__ == "__main__":
    main()
