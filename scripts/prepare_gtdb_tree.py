r"""Acquire the GTDB reference tree + build a species-labeled, engine-ready tree (G0.1).

Pipeline:
  1. Download the GTDB release tree + species-cluster table into the immutable
     ``data/raw/gtdb/<release>/`` (NEVER modify afterwards), recording SHA-256.
  2. Build a ``species -> representative-genome accession`` map from
     ``auxillary_files/sp_clusters.tsv`` (the accessions ARE the tree leaves).
  3. **Relabel** the tree's leaves from accessions to a canonical species form
     (strip ``s__``, spaces -> underscores) and write the engine-ready newick to
     ``data/processed/gtdb_tree/`` together with the species map + a manifest.

The engine then consumes ``(abundance, gtdb_<domain>_species.nwk)`` via
``microflow.engine.ingest.align_to_tree`` — canonicalize abundance feature names
with :func:`canonical_species` first so MetaPhlAn (``s__Bacillus_subtilis``) /
GMrepo (``Bacillus subtilis``) / GTDB (``s__Bacillus subtilis``) all match the
leaf labels; unmatched species become placement failures (dropped + renormalized).

Usage (run in WSL; the tree download + relabel is long-running, minutes):
    uv run python scripts/prepare_gtdb_tree.py --release latest --domain bac120
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import pandas as pd
from skbio import TreeNode

from microflow.manifest.write import write_manifest

_GTDB_HOST = "https://data.gtdb.aau.ecogenomic.org/releases"
RAW_ROOT = Path("data/raw/gtdb")
PROCESSED_ROOT = Path("data/processed/gtdb_tree")


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def canonical_species(name: str) -> str:
    r"""Normalize a species label so GTDB / MetaPhlAn / GMrepo names align.

    Accepts a bare species (``Bacillus subtilis``), an ``s__``-prefixed label, or
    a full ``d__...;s__...`` taxonomy string. Returns the species with the rank
    prefix stripped and spaces replaced by underscores (newick-safe), e.g.
    ``Bacillus_subtilis``.
    """
    s = str(name).strip()
    if ";" in s:  # full taxonomy string -> take the s__ field
        fields = [p.strip() for p in s.split(";")]
        species = [p for p in fields if p.startswith("s__")]
        s = species[0] if species else fields[-1]
    if s.startswith("s__"):
        s = s[3:]
    return s.strip().replace(" ", "_")


def canonical_accession(acc: str) -> str:
    """Normalize GTDB genome accession across tree/sp_clusters formats.

    Examples:
      RS_GCF_003697165.2 -> GCF_003697165
      RS GCF 003697165.2 -> GCF_003697165
      GB_GCA_047199055.1 -> GCA_047199055
      GB GCA 047199055.1 -> GCA_047199055
      GCF_003697165.2    -> GCF_003697165
    """
    s = str(acc).strip()

    # GTDB tree may use spaces instead of underscores: "RS GCF ..." -> "RS_GCF_..."
    s = "_".join(s.split())

    if s.startswith(("GB_", "RS_")):
        s = s[3:]

    if "." in s:
        s = s.split(".", 1)[0]

    return s


def _download(url: str, dest: Path) -> None:
    """Stream-download ``url`` to ``dest`` (idempotent: skips an existing non-empty file)."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} already present")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "microflow/0.0.1"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as fh:  # noqa: S310 (trusted GTDB host)
        shutil.copyfileobj(resp, fh, length=1 << 20)
    tmp.replace(dest)


def download_release(release: str, domain: str) -> Path:
    r"""Download the tree + sp_clusters + VERSION into ``data/raw/gtdb/<release>/``.

    Returns the release directory. Records each file's SHA-256 in
    ``checksums/sha256sum_<release>.txt`` (the project's provenance convention).
    """
    base = f"{_GTDB_HOST}/{release}"
    release_dir = RAW_ROOT / release
    targets = {
        f"{domain}.tree": f"{base}/{domain}.tree",
        "sp_clusters.tsv": f"{base}/auxillary_files/sp_clusters.tsv",
        "VERSION.txt": f"{base}/VERSION.txt",
    }
    for fname, url in targets.items():
        _download(url, release_dir / fname)

    checks = release_dir / "checksums"
    checks.mkdir(parents=True, exist_ok=True)
    with open(checks / f"sha256sum_{release}.txt", "w") as fh:
        for fname in targets:
            fh.write(f"{_sha256(release_dir / fname)}  {fname}\n")
    return release_dir


def _detect_column(columns: list[str], *, must: list[str], avoid: list[str] = []) -> str:
    """Find the column whose lowercased name contains all ``must`` and none of ``avoid``."""
    for c in columns:
        cl = c.lower()
        if all(m in cl for m in must) and not any(a in cl for a in avoid):
            return c
    raise KeyError(
        f"sp_clusters.tsv: no column matching must={must} avoid={avoid}; saw {columns}. "
        "Inspect the header and adjust _detect_column ([NEEDS CHECK] across GTDB releases)."
    )


def build_species_to_leaf_map(release_dir: Path, domain: str) -> pd.DataFrame:
    r"""Map each GTDB species to its representative-genome accession (the tree leaf).

    Parses ``sp_clusters.tsv`` (one row per species cluster). Returns columns
    ``[leaf_id, gtdb_species, gtdb_taxon, representative_accession]`` where
    ``leaf_id`` is the canonical species (= the relabeled tree leaf), deduped on
    ``leaf_id``.
    """
    sp = pd.read_csv(release_dir / "sp_clusters.tsv", sep="\t", dtype=str)
    cols = list(sp.columns)
    rep_col = _detect_column(cols, must=["representative", "genome"])
    species_col = _detect_column(cols, must=["species"], avoid=["clustered", "no."])
    try:
        taxon_col = _detect_column(cols, must=["taxonomy"])
    except KeyError:
        taxon_col = species_col  # fall back to the species label if no full taxonomy column

    df = pd.DataFrame(
        {
            "representative_accession": sp[rep_col].str.strip(),
            "representative_accession_key": sp[rep_col].map(canonical_accession),
            "gtdb_species": sp[species_col].str.strip(),
            "gtdb_taxon": sp[taxon_col].str.strip(),
        }
    )
    df["leaf_id"] = df["gtdb_species"].map(canonical_species)
    df = df[df["leaf_id"].str.len() > 0]
    before = len(df)
    df = df.drop_duplicates(subset="leaf_id", keep="first").reset_index(drop=True)
    if before != len(df):
        print(f"  [warn] {before - len(df)} canonical-species collisions deduped")
    return df[
        [
            "leaf_id",
            "gtdb_species",
            "gtdb_taxon",
            "representative_accession",
            "representative_accession_key",
        ]
    ]


def relabel_tree_to_species(tree_path: Path, acc_to_canon: dict[str, str], out_path: Path) -> tuple[int, int]:
    r"""Relabel tree leaves from accessions to canonical species; prune unmapped leaves.

    Returns ``(n_kept, n_dropped)``. Loading + rewriting the full GTDB tree is the
    long-running step (the tree has 100k+ leaves).
    """
    print(f"  [tree] loading {tree_path.name} (this is the slow step) ...")
    tree = TreeNode.read([tree_path.read_text()])
    kept: list[str] = []
    dropped = 0
    for tip in list(tree.tips()):
        canon = acc_to_canon.get(canonical_accession(str(tip.name)))
        if canon is None:
            dropped += 1
        else:
            tip.name = canon
            kept.append(canon)
    print(f"  [tree] relabeled {len(kept)} leaves; pruning {dropped} unmapped ...")
    if not kept:
        examples = [str(t.name) for _, t in zip(range(10), tree.tips(), strict=False)]
        raise RuntimeError(
            "No GTDB tree leaves matched sp_clusters representative accessions. "
            "Likely accession-format mismatch. "
            f"Example tree tips: {examples}"
        )
    pruned = tree.shear(set(kept))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pruned.write(str(out_path), format="newick")
    return len(kept), dropped


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare the GTDB reference tree + species->leaf map.")
    ap.add_argument("--release", default="latest")
    ap.add_argument("--domain", default="bac120", choices=["bac120", "ar53"])
    ap.add_argument("--skip-download", action="store_true", help="reuse files already in data/raw/gtdb.")
    args = ap.parse_args()

    release_dir = RAW_ROOT / args.release
    print(f"[prepare_gtdb_tree] release={args.release} domain={args.domain}")

    if not args.skip_download:
        print("[1/4] downloading GTDB release files (immutable -> data/raw/gtdb) ...")
        release_dir = download_release(args.release, args.domain)
    version = (release_dir / "VERSION.txt").read_text().strip() if (release_dir / "VERSION.txt").exists() else args.release
    tree_identity = f"GTDB {version}"

    print("[2/4] building species -> representative-accession map ...")
    species_map = build_species_to_leaf_map(release_dir, args.domain)
    acc_to_canon = dict(
        zip(species_map["representative_accession_key"], species_map["leaf_id"], strict=True)
    )
    print(f"       {len(species_map)} species mapped.")

    print("[3/4] relabeling the tree to canonical species + writing engine-ready newick ...")
    species_tree = PROCESSED_ROOT / f"gtdb_{args.domain}_species.nwk"
    n_kept, n_dropped = relabel_tree_to_species(release_dir / f"{args.domain}.tree", acc_to_canon, species_tree)
    map_path = PROCESSED_ROOT / "species_to_leaf.parquet"
    species_map.sort_values("leaf_id").to_parquet(map_path, index=False)

    print("[4/4] writing manifest ...")
    write_manifest(
        PROCESSED_ROOT / "manifest.toml",
        artifact_path=species_tree,
        tree_identity=tree_identity,
        debiasm_training_cohorts=(),  # tree prep is not a cohort artifact
        unifrac_alpha=1.0,
        normalized=False,
        extra={
            "domain": args.domain,
            "n_species_leaves": n_kept,
            "n_unmapped_dropped": n_dropped,
            "species_map_parquet": str(map_path),
        },
    )
    print(f"[done] engine-ready tree: {species_tree}  ({n_kept} leaves, {n_dropped} dropped)")
    print(f"       species map:       {map_path}")
    print(f"       tree_identity:     {tree_identity}")
    print("\nNext: canonicalize your abundance feature names with "
          "scripts.prepare_gtdb_tree.canonical_species, then align_to_tree(..., this newick).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
