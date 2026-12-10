"""NCBI -> GTDB crosswalk built from the genomes that GTDB classifies.

Profilers that report NCBI taxa (MetaPhlAn 3 / curatedMetagenomicData, mOTUs,
GMrepo, Kraken-style tables, plain species lists) cannot be placed on the GTDB
tree directly.  GTDB's genome metadata (``bac120_metadata_r<rel>.tsv.gz`` and,
when present, ``ar53_metadata_r<rel>.tsv.gz``) lists, for every genome, both its
NCBI classification and its GTDB classification.  We therefore translate an
NCBI taxon by a *genome vote*: collect all genomes that NCBI assigns to the taxon
and look at where GTDB puts them.

Rules (the ``method`` column records which one was used):

1. ``ncbi_taxid_vote``  - the feature's NCBI species taxid (``ncbi_species_taxid``
   of the genomes; a genome's own strain taxid is used as a fallback key);
2. ``ncbi_name_vote``   - the NCBI species name (case-insensitive; underscores
   count as spaces, square brackets and a leading "Candidatus" are ignored; a
   trailing de-duplication suffix such as ``_1`` and ``subsp. ...`` are tried
   as fall-backs);
3. ``ncbi_genus_vote``  - the NCBI genus name, mapped to a GTDB genus (lineage
   truncated below genus);
4. ``unmapped``         - none of the above (empty ``gtdb_lineage``).

Voting: when the most common GTDB species (or genus) holds >= 50 % of the
genomes, that lineage is returned.  Otherwise the deepest GTDB taxon that holds
>= 90 % of the genomes is returned (later ranks left empty; a consensus LCA), so
that mass is placed no deeper than the evidence allows.  Requiring 90 % of the
genomes rather than the common ancestor of *every* top candidate keeps a handful
of mislabelled MAGs (e.g. 17 of 660 "Faecalibacterium prausnitzii" genomes that
GTDB places in *Alistipes_A*) from collapsing the answer to the domain.
``vote_share`` reports the support of the returned lineage.  A consensus that
agrees only on the domain is reported as ``unmapped``: it carries no
phylogenetic information, and when only bacterial metadata is available a few
mislabelled bacterial MAGs could otherwise put an archaeon such as
*Methanobrevibacter smithii* on the bacterial side of the tree.

The derived vote tables are cached as parquet under ``<data_root>/reference``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CROSSWALK_VERSION = 2
RANK_PREFIXES = ("d__", "p__", "c__", "o__", "f__", "g__", "s__")
_RANK_NAMES = ("domain", "phylum", "class", "order", "family", "genus", "species")
MAJORITY = 0.5
COVERAGE = 0.9
MIN_DEPTH = 2  # a consensus that agrees only on the domain is reported as unmapped

_NULL_TOKENS = {"", "nan", "none", "na", "n/a", "null", "-1", "0"}


# ------------------------------------------------------------------ names
def normalize_name(name: object) -> str:
    """Canonical comparison key for an NCBI taxon name.

    Lower case, underscores and colons as spaces, no square brackets, no dots,
    no leading "Candidatus", single spaces.  ``'[Ruminococcus]_torques'`` and
    ``'ruminococcus torques'`` give the same key, as do ``'Bacteroides sp. CAG:144'``
    and MetaPhlAn's ``'Bacteroides_sp_CAG_144'``.
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).strip().lower()
    s = s.replace("_", " ").replace(":", " ").replace("[", "").replace("]", "").replace(".", "")
    s = re.sub(r"^candidatus\s+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return "" if s in _NULL_TOKENS else s


def name_variants(name: object) -> list[str]:
    """Normalised lookup keys for a species name, most specific first."""
    base = normalize_name(name)
    if not base:
        return []
    out = [base]
    m = re.search(r"\s(subsp|serovar|str|strain|biovar|pv)\s", " " + base + " ")
    if m:
        cut = (" " + base)[: m.start()].strip()
        if cut and cut not in out:
            out.append(cut)
    raw = str(name).strip()
    m2 = re.match(r"^(.*\S)_\d+$", raw)  # de-duplication suffix, e.g. 'X y_1'
    if m2:
        v = normalize_name(m2.group(1))
        if v and v not in out:
            out.append(v)
    return out


def genus_from_name(name: object) -> str:
    """NCBI genus implied by a species name, or '' when it cannot be trusted.

    Bracketed genera (``'[Eubacterium] rectale'``) mark a misapplied genus name
    and are not used; ``'Candidatus X y'`` gives ``'Candidatus X'``; names
    starting with uncultured/unidentified/unclassified give ''.
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = re.sub(r"\s+", " ", str(name).replace("_", " ")).strip()
    if not s or s.startswith("["):
        return ""
    words = s.split(" ")
    if words[0].lower() in {
        "uncultured",
        "unidentified",
        "unclassified",
        "unknown",
        "environmental",
    }:
        return ""
    if words[0] == "Candidatus" and len(words) > 1:
        return "Candidatus " + words[1]
    w = words[0]
    if not re.fullmatch(r"[A-Z][a-z]+", w):
        return ""
    return w


def normalize_taxid(x: object) -> str:
    """Taxid as a plain integer string ('' for missing / unclassified)."""
    if x is None:
        return ""
    if isinstance(x, float):
        if not np.isfinite(x):
            return ""
        x = int(x)
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if not s.isdigit() or s.lstrip("0") == "":
        return ""
    return s.lstrip("0")


# ---------------------------------------------------------------- lineages
def _split7(lineage: str) -> list[str]:
    out = [""] * 7
    for part in str(lineage).split(";"):
        part = part.strip()
        for i, pre in enumerate(RANK_PREFIXES):
            if part.startswith(pre):
                out[i] = part[3:]
    return out


def _join7(names: list[str]) -> str:
    return ";".join(pre + n for pre, n in zip(RANK_PREFIXES, names, strict=True))


def _truncate(lineage: str, depth: int) -> str:
    """Keep ranks 0..depth-1, blank the rest (depth=7 keeps all)."""
    names = _split7(lineage)
    return _join7([n if i < depth else "" for i, n in enumerate(names)])


def _ncbi_part(tax: pd.Series, prefix: str) -> pd.Series:
    pat = r"(?:^|;)\s*" + prefix + r"([^;]*)"
    return tax.fillna("").astype(str).str.extract(pat)[0].fillna("").str.strip()


# ------------------------------------------------------------------ votes
def vote_table(keys: pd.Series, lineages: pd.Series, *, depth: int = 7) -> pd.DataFrame:
    """Majority / coverage vote of GTDB lineages per key.

    keys, lineages: aligned Series over genomes (empty keys are ignored).
    depth: 7 for species-level votes, 6 for genus-level votes (lineages are
    truncated to ``depth`` ranks before voting).
    Returns key, gtdb_lineage, vote_share, n_genomes, n_candidates, resolved_rank.
    """
    lin = lineages.fillna("").astype(str)
    if depth < 7:
        lin = lin.map(lambda s: _truncate(s, depth))
    df = pd.DataFrame({"key": keys.fillna("").astype(str).to_numpy(), "lin": lin.to_numpy()})
    df = df[(df["key"] != "") & (df["lin"] != "")]
    cols = ["key", "gtdb_lineage", "vote_share", "n_genomes", "n_candidates", "resolved_rank"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    cnt = df.groupby(["key", "lin"], sort=False).size().rename("n").reset_index()
    cnt = cnt.sort_values(["key", "n", "lin"], ascending=[True, False, True], kind="mergesort")
    tot = cnt.groupby("key", sort=False)["n"].transform("sum")
    cnt["share"] = cnt["n"] / tot
    ncand = cnt.groupby("key", sort=False)["n"].transform("size")
    cnt["ncand"] = ncand
    top = cnt.drop_duplicates("key", keep="first")
    total = top["key"].map(cnt.groupby("key")["n"].sum())
    out = pd.DataFrame(
        {
            "key": top["key"].to_numpy(),
            "gtdb_lineage": top["lin"].to_numpy(),
            "vote_share": top["share"].to_numpy(),
            "n_genomes": total.to_numpy(),
            "n_candidates": top["ncand"].to_numpy(),
        }
    )
    out["resolved_rank"] = _RANK_NAMES[depth - 1]
    weak = out["vote_share"].to_numpy() < MAJORITY
    if weak.any():
        res = _consensus_lineages(cnt[cnt["key"].isin(set(out.loc[weak, "key"]))], depth)
        idx = out.index[weak]
        keys_w = out.loc[idx, "key"].to_numpy()
        out.loc[idx, "gtdb_lineage"] = [res.get(k, ("", 0.0, ""))[0] for k in keys_w]
        out.loc[idx, "vote_share"] = [res.get(k, ("", 0.0, ""))[1] for k in keys_w]
        out.loc[idx, "resolved_rank"] = [res.get(k, ("", 0.0, ""))[2] for k in keys_w]
    return out[cols].reset_index(drop=True)


def _consensus_lineages(cnt: pd.DataFrame, depth: int) -> dict[str, tuple[str, float, str]]:
    """Deepest GTDB taxon holding >= COVERAGE of a key's genomes (consensus LCA).

    cnt: rows (key, lin, n).  Walking from the rank above ``depth`` towards the
    root, the first rank at which one taxon holds >= 90 % of the genomes wins.
    This is the >= 90 % coverage rule made robust to a few mislabelled genomes
    (e.g. MAGs deposited under a wrong NCBI name), which would otherwise pull
    the common ancestor of the top candidates down to the domain.
    """
    uniq = pd.unique(cnt["lin"])
    parts = {lin: _split7(lin) for lin in uniq}
    res: dict[str, tuple[str, float, str]] = {}
    tot = cnt.groupby("key", sort=False)["n"].sum()
    remaining = set(cnt["key"])
    for d in range(depth - 1, MIN_DEPTH - 1, -1):
        if not remaining:
            break
        sub = cnt[cnt["key"].isin(remaining)]
        pref = sub["lin"].map(lambda s, d=d: ";".join(parts[s][:d]) if all(parts[s][:d]) else "")
        g = (
            pd.DataFrame(
                {"key": sub["key"].to_numpy(), "pref": pref.to_numpy(), "n": sub["n"].to_numpy()}
            )
            .query("pref != ''")
            .groupby(["key", "pref"], sort=False)["n"]
            .sum()
            .reset_index()
        )
        if g.empty:
            continue
        g = g.sort_values(["key", "n", "pref"], ascending=[True, False, True], kind="mergesort")
        top = g.drop_duplicates("key", keep="first")
        share = top["n"].to_numpy() / tot.reindex(top["key"]).to_numpy()
        ok = share >= COVERAGE - 1e-12
        for key, p, s in zip(
            top["key"].to_numpy()[ok], top["pref"].to_numpy()[ok], share[ok], strict=True
        ):
            names = p.split(";")
            res[key] = (_join7(names + [""] * (7 - len(names))), float(s), _RANK_NAMES[d - 1])
            remaining.discard(key)
    return res


# ------------------------------------------------------------- crosswalk
_META_COLUMNS = [
    "accession",
    "gtdb_taxonomy",
    "ncbi_species_taxid",
    "ncbi_taxid",
    "ncbi_taxonomy",
    "ncbi_taxonomy_unfiltered",
]
_REQUIRED = ["accession", "gtdb_taxonomy", "ncbi_species_taxid", "ncbi_taxonomy"]


def read_gtdb_metadata(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Read the needed columns of GTDB genome metadata files (gz or plain TSV).

    Uses DuckDB so that only the selected columns of the ~235 MB file are parsed.
    ``ncbi_taxid`` and ``ncbi_taxonomy_unfiltered`` are read when present.
    """
    import duckdb

    frames = []
    for p in paths:
        p = Path(p)
        con = duckdb.connect()
        try:
            rel = (
                f"read_csv('{p.as_posix()}', delim='\\t', header=true, all_varchar=true, quote='')"
            )
            header = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()]
            missing = [c for c in _REQUIRED if c not in header]
            if missing:
                raise ValueError(
                    f"{p.name} is not a GTDB metadata file (missing columns: {', '.join(missing)})"
                )
            cols = [c for c in _META_COLUMNS if c in header]
            df = con.execute(f"SELECT {', '.join(cols)} FROM {rel}").df()
        finally:
            con.close()
        for c in _META_COLUMNS:
            if c not in df:
                df[c] = ""
        frames.append(df[_META_COLUMNS])
    if not frames:
        raise FileNotFoundError("no GTDB metadata files given")
    return pd.concat(frames, ignore_index=True)


def default_metadata_paths(release: str, root: Path | None = None) -> list[Path]:
    if root is None:
        from microflow.api import data_root

        root = data_root()
    rel = release.lstrip("r")
    d = Path(root) / "raw" / "gtdb" / f"release{rel}"
    out = []
    for stem in (f"bac120_metadata_r{rel}", f"ar53_metadata_r{rel}"):
        for cand in (
            d / f"{stem}.tsv.gz",
            d / f"{stem}.tsv",
            d / "auxillary_files" / f"{stem}.tsv.gz",
        ):
            if cand.exists():
                out.append(cand)
                break
    return out


@dataclass
class NCBICrosswalk:
    """Lookup tables NCBI taxid / species name / genus name -> GTDB lineage (by genome vote)."""

    release: str
    taxid: pd.DataFrame  # key = species taxid
    strain_taxid: pd.DataFrame  # key = genome taxid (fallback)
    name: pd.DataFrame  # key = normalised species name
    genus: pd.DataFrame  # key = normalised genus name
    sources: list[str]

    # ------------------------------------------------------------ build
    @classmethod
    def from_genomes(
        cls, genomes: pd.DataFrame, release: str = "", sources: list[str] | None = None
    ) -> NCBICrosswalk:
        """Build from a genome table with columns accession, gtdb_taxonomy, ncbi_species_taxid,
        ncbi_taxonomy (optional: ncbi_taxid, ncbi_taxonomy_unfiltered)."""
        g = genomes.copy()
        for c in _META_COLUMNS:
            if c not in g:
                g[c] = ""
        g["gtdb_taxonomy"] = g["gtdb_taxonomy"].fillna("").astype(str).str.strip()
        g = g[g["gtdb_taxonomy"].str.startswith("d__")]
        lin = g["gtdb_taxonomy"]
        sp_taxid = g["ncbi_species_taxid"].map(normalize_taxid)
        st_taxid = g["ncbi_taxid"].map(normalize_taxid)
        filt = g["ncbi_taxonomy"].fillna("").astype(str)
        unf = g["ncbi_taxonomy_unfiltered"].fillna("").astype(str)
        sp_name = _ncbi_part(unf, "s__")
        sp_name = sp_name.where(sp_name != "", _ncbi_part(filt, "s__"))
        gen_name = _ncbi_part(unf, "g__")
        gen_name = gen_name.where(gen_name != "", _ncbi_part(filt, "g__"))
        return cls(
            release=release,
            taxid=vote_table(sp_taxid, lin),
            strain_taxid=vote_table(st_taxid, lin),
            name=vote_table(sp_name.map(normalize_name), lin),
            genus=vote_table(gen_name.map(normalize_name), lin, depth=6),
            sources=sources or [],
        )

    @classmethod
    def load(
        cls,
        ref=None,
        metadata_paths: Iterable[str | Path] | None = None,
        cache_dir: str | Path | None = None,
    ) -> NCBICrosswalk:
        """Load (or build and cache) the crosswalk for a GTDB release.

        ref: a ``GTDBReference`` (its ``release`` is used), a release string such
        as ``'226'``/``'r226'``, or None (release taken from the metadata file
        names, default 226).
        metadata_paths: GTDB ``*_metadata_r<rel>.tsv(.gz)`` files; default the
        bac120 (and ar53, if present) files under ``<data_root>/raw/gtdb``.
        cache_dir: where the derived tables are cached (default
        ``<data_root>/reference``); pass ``False``-y '' to disable caching.
        """
        release = getattr(ref, "release", ref) or ""
        release = str(release)
        if metadata_paths is None:
            rel = release or "226"
            paths = default_metadata_paths(rel)
            if not paths:
                from microflow.api import data_root

                raise FileNotFoundError(
                    f"GTDB genome metadata for release {rel.lstrip('r')} not found under "
                    f"{data_root() / 'raw' / 'gtdb'}; it is needed to translate NCBI names to GTDB "
                    f"(download bac120_metadata_r{rel.lstrip('r')}.tsv.gz from gtdb.ecogenomic.org)"
                )
        else:
            paths = [Path(p) for p in metadata_paths]
        if not release:
            m = re.search(r"_r(\d+)\.tsv", paths[0].name) if paths else None
            release = m.group(1) if m else ""
        release = f"r{release.lstrip('r')}" if release else ""
        if cache_dir is None:
            from microflow.api import data_root

            cache_dir = data_root() / "reference"
        cpath = None
        if cache_dir:
            h = hashlib.sha1(f"v{CROSSWALK_VERSION}".encode())
            for p in paths:
                h.update(f"|{p.name}:{p.stat().st_size}".encode())
            cpath = (
                Path(cache_dir)
                / f"ncbi_crosswalk_{release or 'unknown'}_{h.hexdigest()[:10]}.parquet"
            )
            if cpath.exists():
                return cls._from_cache(cpath, release, [str(p) for p in paths])
        cw = cls.from_genomes(read_gtdb_metadata(paths), release, [str(p) for p in paths])
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cw._to_cache(cpath)
        return cw

    def _to_cache(self, path: Path) -> None:
        parts = []
        for kind in ("taxid", "strain_taxid", "name", "genus"):
            t = getattr(self, kind).copy()
            t.insert(0, "key_type", kind)
            parts.append(t)
        tab = pd.concat(parts, ignore_index=True)
        tab["key"] = tab["key"].astype(str)
        tmp = path.with_suffix(".tmp")
        tab.to_parquet(tmp, index=False)
        tmp.replace(path)

    @classmethod
    def _from_cache(cls, path: Path, release: str, sources: list[str]) -> NCBICrosswalk:
        tab = pd.read_parquet(path)
        parts = {
            k: g.drop(columns="key_type").reset_index(drop=True) for k, g in tab.groupby("key_type")
        }
        empty = pd.DataFrame(
            columns=[
                "key",
                "gtdb_lineage",
                "vote_share",
                "n_genomes",
                "n_candidates",
                "resolved_rank",
            ]
        )
        return cls(
            release,
            parts.get("taxid", empty),
            parts.get("strain_taxid", empty),
            parts.get("name", empty),
            parts.get("genus", empty),
            sources,
        )

    # ----------------------------------------------------------- lookup
    def _maps(self):
        if not hasattr(self, "_cache_maps"):

            def m(t):
                return dict(
                    zip(
                        t["key"].astype(str),
                        zip(t["gtdb_lineage"], t["vote_share"], t["n_genomes"], strict=True),
                        strict=True,
                    )
                )

            self._cache_maps = (m(self.taxid), m(self.strain_taxid), m(self.name), m(self.genus))
        return self._cache_maps

    def annotate(self, features: pd.DataFrame) -> pd.DataFrame:
        """Translate feature annotations to GTDB lineages.

        Uses the columns ``ncbi_taxid``, ``ncbi_name`` and ``ncbi_genus`` when present
        (when none is present, ``feature_id`` is read as a species name).  A missing
        genus is derived from the species name (see :func:`genus_from_name`).
        Returns feature_id, gtdb_lineage, method, vote_share, n_genomes, matched.
        """
        tax_m, strain_m, name_m, genus_m = self._maps()
        n = len(features)

        def col(c):
            if c in features:
                return features[c].to_numpy(dtype=object)
            return np.full(n, "", dtype=object)

        taxids = col("ncbi_taxid")
        if not any(c in features for c in ("ncbi_taxid", "ncbi_name", "ncbi_genus")):
            names = (
                features["feature_id"]
                .astype(str)
                .str.replace(r"^\w+:", "", regex=True)
                .to_numpy(dtype=object)
            )
        else:
            names = col("ncbi_name")
        genera = col("ncbi_genus")
        rows = []
        for fid, tx, nm, gn in zip(
            features["feature_id"].astype(str), taxids, names, genera, strict=True
        ):
            hit, meth, matched = None, "unmapped", ""
            t = normalize_taxid(tx)
            if t:
                hit = tax_m.get(t) or strain_m.get(t)
                if hit:
                    meth, matched = "ncbi_taxid_vote", t
            if hit is None:
                for v in name_variants(nm):
                    if v in name_m:
                        hit, meth, matched = name_m[v], "ncbi_name_vote", v
                        break
            if hit is None:
                gkey = (
                    normalize_name(gn)
                    if normalize_name(gn)
                    else normalize_name(genus_from_name(nm))
                )
                if gkey and gkey in genus_m:
                    hit, meth, matched = genus_m[gkey], "ncbi_genus_vote", gkey
            if hit is None or not hit[0]:
                rows.append((fid, "", "unmapped", np.nan, 0, matched))
            else:
                rows.append((fid, hit[0], meth, float(hit[1]), int(hit[2]), matched))
        return pd.DataFrame(
            rows,
            columns=["feature_id", "gtdb_lineage", "method", "vote_share", "n_genomes", "matched"],
        )

    def summary(self) -> dict:
        return {
            "release": self.release,
            "n_taxids": len(self.taxid),
            "n_names": len(self.name),
            "n_genera": len(self.genus),
            "sources": self.sources,
        }
