"""GTDB reference: combined bacterial + archaeal tree and taxon -> node lookup.

The GTDB bac120 and ar53 trees are inferred separately.  We join them under a
synthetic root; the two root edges get a user-visible length
(``domain_edge_length``, recorded in every manifest).  Mass that moves between
domains therefore costs ``2 * domain_edge_length`` per unit; set
``include_archaea=False`` to analyse bacteria only (sensitivity analysis).
"""

from __future__ import annotations

import csv
import gzip
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from microflow.tree.core import Tree, _parse_newick_arrays

RANKS = ("d", "p", "c", "o", "f", "g", "s")
RANK_NAMES = ("domain", "phylum", "class", "order", "family", "genus", "species")
CACHE_VERSION = 2


def _open(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def parse_lineage(s: str) -> list[str]:
    """Split a lineage string into 7 rank names ('' where missing).

    Accepts GTDB (``d__X;p__Y``) and MetaPhlAn (``k__X|p__Y``) styles; ``k__``
    is read as domain.  Names are returned *with* their rank prefix
    (e.g. ``g__Bacteroides``) because GTDB names are unique only per rank.
    Strain-level parts (``t__``) are ignored.
    """
    out = [""] * 7
    if not s:
        return out
    parts = [p.strip() for p in s.replace("|", ";").split(";")]
    for p in parts:
        if len(p) < 3 or p[1:3] != "__":
            continue
        r = p[0]
        if r == "k":
            r = "d"
        if r in RANKS and len(p) > 3:
            out[RANKS.index(r)] = r + "__" + p[3:]
    return out


@dataclass
class GTDBReference:
    release: str
    tree: Tree
    leaf_node: dict[str, int]  # genome accession -> node index
    species_rep: dict[str, str]  # 's__X y' -> accession
    rep_lineage: dict[str, list[str]]  # accession -> 7 rank names
    domain_edge_length: float
    include_archaea: bool
    _taxon_nodes: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        gtdb_dir: str | Path,
        release: str = "226",
        *,
        include_archaea: bool = True,
        domain_edge_length: float = 1.0,
        cache_dir: str | Path | None = None,
    ) -> GTDBReference:
        gtdb_dir = Path(gtdb_dir)
        key = f"gtdb_r{release}_arch{int(include_archaea)}_dl{domain_edge_length:g}_v{CACHE_VERSION}.pkl"
        if cache_dir is not None:
            cpath = Path(cache_dir) / key
            if cpath.exists():
                with open(cpath, "rb") as fh:
                    return pickle.load(fh)
        ref = cls._build(gtdb_dir, release, include_archaea, domain_edge_length)
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(cache_dir) / key, "wb") as fh:
                pickle.dump(ref, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return ref

    @classmethod
    def _build(
        cls, gtdb_dir: Path, release: str, include_archaea: bool, dlen: float
    ) -> GTDBReference:
        def find(name: str) -> Path:
            for cand in (gtdb_dir / name, gtdb_dir / "auxillary_files" / name):
                for c in (cand, Path(str(cand) + ".gz")):
                    if c.exists():
                        return c
            raise FileNotFoundError(f"{name} not found under {gtdb_dir}")

        trees = [("bac120", find(f"bac120_r{release}.tree"))]
        if include_archaea:
            trees.append(("ar53", find(f"ar53_r{release}.tree")))
        parents, lengths, names = [np.array([-1])], [np.array([0.0])], [[f"GTDB_r{release}_root"]]
        offset = 1
        for _, path in trees:
            with _open(path) as fh:
                p, ln, nm = _parse_newick_arrays(fh.read())
            p = np.where(p < 0, 0, p + offset)  # sub-root attaches to synthetic root
            ln = ln.copy()
            ln[0] = dlen
            parents.append(p)
            lengths.append(ln)
            names.append(nm)
            offset += p.size
        if len(trees) == 1:
            # no synthetic root needed: use bacterial tree as is
            p, ln, nm = parents[1] - 1, lengths[1], names[1]
            p[0] = -1
            ln = ln.copy()
            ln[0] = 0.0
            tree = Tree(p, ln, np.asarray(nm, dtype=object))
        else:
            tree = Tree.from_parent(
                np.concatenate(parents),
                np.concatenate(lengths),
                np.concatenate([np.asarray(n, dtype=object) for n in names]),
            )
        leaf_node = {str(tree.name[v]): int(v) for v in tree.tip_nodes}

        species_rep: dict[str, str] = {}
        rep_lineage: dict[str, list[str]] = {}
        csv.field_size_limit(1 << 30)  # 'Clustered genomes' column can be huge
        with _open(find(f"sp_clusters_r{release}.tsv")) as fh:
            rd = csv.reader(fh, delimiter="\t")
            header = next(rd)
            i_rep = header.index("Representative genome")
            i_sp = header.index("GTDB species")
            i_tax = header.index("GTDB taxonomy")
            for row in rd:
                acc = row[i_rep]
                if acc not in leaf_node:
                    continue  # e.g. archaea when excluded
                lin = parse_lineage(row[i_tax] + ";" + row[i_sp])
                species_rep[lin[6]] = acc
                rep_lineage[acc] = lin
        return cls(f"r{release}", tree, leaf_node, species_rep, rep_lineage, dlen, include_archaea)

    # --------------------------------------------------------------- lookup
    def taxon_leaves(self, taxon: str) -> np.ndarray:
        """Leaf nodes of species representatives that belong to ``taxon`` (e.g. 'g__Bacteroides')."""
        if not self._taxon_nodes:
            buckets: dict[str, list[int]] = {}
            for acc, lin in self.rep_lineage.items():
                node = self.leaf_node[acc]
                for name in lin:
                    if name:
                        buckets.setdefault(name, []).append(node)
            self._taxon_nodes = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}
        return self._taxon_nodes.get(taxon, np.empty(0, dtype=np.int64))

    def node_for_lineage(self, lineage: list[str]) -> tuple[int, str] | None:
        """Deepest node matching a 7-rank lineage.

        Returns (node, rank_name) where rank_name is the rank at which the
        lineage was resolved, or None if not even the domain matches.
        Species resolve to the representative-genome leaf; higher ranks resolve
        to the MRCA of all representative leaves of that taxon.
        """
        sp = lineage[6]
        if sp and sp in self.species_rep:
            return self.leaf_node[self.species_rep[sp]], "species"
        for r in range(5, -1, -1):
            name = lineage[r]
            if not name:
                continue
            leaves = self.taxon_leaves(name)
            if leaves.size:
                return self.tree.mrca(leaves), RANK_NAMES[r]
        return None
