#!/usr/bin/env python3
r"""inspect_clade.py -- browse the raw GTDB clade <-> species membership behind a run.

MicroFlow's reports (``fig4_biomarkers.png``, ``transport_flow.parquet``) name each
lineage with a GTDB clade label such as ``f__Peptoniphilaceae`` or a single species
``Fusobacterium_nucleatum``. This helper opens the *raw* membership those labels
stand for, straight from the processed tree table produced by
``scripts/prepare_gtdb_tree.py``::

    microflow_data/processed/gtdb_tree/species_to_leaf.parquet
        leaf_id | gtdb_species | gtdb_taxon (d__;p__;c__;o__;f__;g__) | representative_accession | ...

so you can answer "which microbiome species actually sit inside clade X?" without
re-running the pipeline.

Modes (pick one)
----------------
  --taxon  f__Bacteroidaceae   list every species under a GTDB clade token
                               (any rank d/p/c/o/f/g; a bare name like
                               "Bacteroidaceae" also works as a substring)
  --species Faecalibacterium   find species by name; show full lineage + accession
  --list   f [--top 30]        list all taxa at a rank (d|p|c|o|f|g) by species count
  --flow   runs/<run>/transport_flow.parquet [--top 20] [--q-max 0.05]
                               show the run's ranked transport-flow edges + stats;
                               use --taxon/--species to expand any clade to members

Modifiers
---------
  --tree-dir DIR   default microflow_data/processed/gtdb_tree
  --top N          rows for --list / --flow (default 30)
  --q-max Q        --flow only: keep edges with BH q <= Q
  --limit N        max rows printed for --taxon / --species (default 60)
  --out FILE.csv   write the full (untruncated) result to CSV

Depends only on pandas + pyarrow (already MicroFlow core deps). CPU, no tree parse.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

_RANKS: dict[str, str] = {
    "d": "domain",
    "p": "phylum",
    "c": "class",
    "o": "order",
    "f": "family",
    "g": "genus",
}
_TOKEN_RE = re.compile(r"^[dpcofg]__")


def _load_leaves(tree_dir: Path) -> pd.DataFrame:
    """Load species_to_leaf.parquet with a clean ``species`` display column."""
    path = tree_dir / "species_to_leaf.parquet"
    if not path.exists():
        sys.exit(
            f"[inspect_clade] not found: {path}\n"
            "  Build it first (README 'Full pipeline' step 0):\n"
            "    uv run python scripts/prepare_gtdb_tree.py --release latest --domain bac120"
        )
    cols = ["leaf_id", "gtdb_species", "gtdb_taxon", "representative_accession"]
    df = pd.read_parquet(path, columns=cols)
    df["species"] = df["gtdb_species"].str.replace(r"^s__", "", regex=True)
    return df


def _rank_token(taxon: str, rank: str) -> str:
    """Return the ``<rank>__Name`` token for one lineage string, or '' if absent/empty."""
    prefix = f"{rank}__"
    for tok in str(taxon).split(";"):
        tok = tok.strip()
        if tok.startswith(prefix) and len(tok) > len(prefix):
            return tok
    return ""


def _emit(df: pd.DataFrame, cols: list[str], limit: int, out: Path | None) -> None:
    """Print up to ``limit`` rows; write the full frame to ``out`` if given."""
    view = df[cols]
    if out is not None:
        view.to_csv(out, index=False)
        print(f"[inspect_clade] wrote {len(view)} rows -> {out}")
    shown = view.head(limit)
    print(shown.to_string(index=False))
    if len(view) > len(shown):
        print(f"... (+{len(view) - len(shown)} more; use --limit N or --out FILE.csv)")


def _do_taxon(df: pd.DataFrame, query: str, limit: int, out: Path | None) -> None:
    q = query.strip()
    if _TOKEN_RE.match(q):
        ql = q.lower()
        toks = df["gtdb_taxon"].str.lower().str.split(";")
        mask = toks.apply(lambda ts: ql in [t.strip() for t in ts] if isinstance(ts, list) else False)
        kind = "exact clade token"
    else:
        ql = re.escape(q.lower())
        mask = df["gtdb_taxon"].str.lower().str.contains(ql) | df["species"].str.lower().str.contains(ql)
        kind = "name substring"
    sub = df[mask].copy()
    if sub.empty:
        print(f"[inspect_clade] no species match {query!r} ({kind}).")
        return
    sub["genus"] = sub["gtdb_taxon"].map(lambda t: _rank_token(t, "g"))
    sub["family"] = sub["gtdb_taxon"].map(lambda t: _rank_token(t, "f"))
    sub = sub.sort_values(["family", "genus", "species"])
    print(f"[inspect_clade] {query!r} ({kind}): {len(sub)} species, "
          f"{sub['genus'].replace('', pd.NA).nunique(dropna=True)} genera, "
          f"{sub['family'].replace('', pd.NA).nunique(dropna=True)} families\n")
    _emit(sub, ["species", "genus", "family", "representative_accession"], limit, out)


def _do_species(df: pd.DataFrame, query: str, limit: int, out: Path | None) -> None:
    ql = re.escape(query.strip().lower())
    mask = df["species"].str.lower().str.contains(ql) | df["leaf_id"].str.lower().str.contains(ql)
    sub = df[mask].sort_values("species")
    if sub.empty:
        print(f"[inspect_clade] no species name contains {query!r}.")
        return
    print(f"[inspect_clade] {len(sub)} species match {query!r}\n")
    _emit(sub, ["species", "gtdb_taxon", "representative_accession"], limit, out)


def _do_list(df: pd.DataFrame, rank: str, top: int, out: Path | None) -> None:
    if rank not in _RANKS:
        sys.exit(f"[inspect_clade] --list rank must be one of {sorted(_RANKS)} (got {rank!r}).")
    tokens = df["gtdb_taxon"].map(lambda t: _rank_token(t, rank))
    counts = tokens[tokens != ""].value_counts()
    table = counts.rename_axis(f"{_RANKS[rank]} ({rank}__)").reset_index(name="n_species")
    print(f"[inspect_clade] {len(counts)} distinct {_RANKS[rank]}-level taxa; top {top} by species count\n")
    _emit(table, list(table.columns), top, out)


def _do_flow(flow_path: Path, top: int, q_max: float | None, out: Path | None) -> None:
    if not flow_path.exists():
        sys.exit(f"[inspect_clade] transport flow not found: {flow_path}")
    fl = pd.read_parquet(flow_path)
    if q_max is not None:
        fl = fl[fl["bh_q"] <= q_max]
    fl = fl.reindex(fl["w_e"].abs().sort_values(ascending=False).index)
    kept = fl.head(top).copy()
    kept.insert(0, "rank", range(1, len(kept) + 1))
    print(f"[inspect_clade] {flow_path}\n"
          f"  {len(fl)} edges"
          + (f" with BH q <= {q_max}" if q_max is not None else "")
          + f"; top {len(kept)} by |w_e| (w_e = b_e*|f_e|, the distance each lineage carries)\n"
          "  direction: up_in_<case> => f_e>0 enriched in disease; up_in_control => depleted\n"
          "  -> to see a clade's member species, rerun with --taxon (e.g. --taxon f__Peptoniphilaceae)\n")
    cols = ["rank", "clade_name", "direction", "f_e", "w_e", "bh_q"]
    if out is not None:
        fl.to_csv(out, index=False)
        print(f"[inspect_clade] wrote all {len(fl)} edges -> {out}\n")
    with pd.option_context("display.max_colwidth", 90):
        print(kept[cols].to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="inspect_clade.py",
        description="Browse raw GTDB clade<->species membership behind a MicroFlow run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--taxon", metavar="TOKEN", help="list species under a GTDB clade (f__Bacteroidaceae or a bare name)")
    mode.add_argument("--species", metavar="QUERY", help="find species by name; show lineage")
    mode.add_argument("--list", metavar="RANK", dest="list_rank", help="list taxa at a rank: d|p|c|o|f|g")
    mode.add_argument("--flow", metavar="PARQUET", help="show a run's ranked transport-flow edges")
    p.add_argument("--tree-dir", default="microflow_data/processed/gtdb_tree", help="dir holding species_to_leaf.parquet")
    p.add_argument("--top", type=int, default=30, help="rows for --list / --flow (default 30)")
    p.add_argument("--q-max", type=float, default=None, help="--flow: keep edges with BH q <= this")
    p.add_argument("--limit", type=int, default=60, help="max rows printed for --taxon / --species (default 60)")
    p.add_argument("--out", type=Path, default=None, help="write full result to this CSV")
    args = p.parse_args(argv)

    out = args.out
    if args.flow:
        _do_flow(Path(args.flow), args.top, args.q_max, out)
        return

    df = _load_leaves(Path(args.tree_dir))
    if args.taxon:
        _do_taxon(df, args.taxon, args.limit, out)
    elif args.species:
        _do_species(df, args.species, args.limit, out)
    elif args.list_rank:
        _do_list(df, args.list_rank.lower(), args.top, out)


if __name__ == "__main__":
    main()
