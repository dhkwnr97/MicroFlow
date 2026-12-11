"""Convert common first-processed microbiome tables into a profile table MicroFlow reads directly.

Supported inputs (``microflow convert``; see ``docs/v2/INPUT_SPEC_v2.md`` R-10):

=================  ==========================================================================
``biom``           BIOM 1.0 (JSON) or 2.1 (HDF5) feature tables, with or without a taxonomy
                   in the observation metadata
``qiime2``         QIIME 2 artifacts: ``FeatureTable[Frequency]`` (``table.qza``) plus a
                   ``FeatureData[Taxonomy]`` artifact (``taxonomy.qza``) or ``taxonomy.tsv``
``asv``            an ASV / OTU count table (TSV/CSV, either orientation, optional ``taxonomy``
                   column) plus a taxonomy table: QIIME 2 ``taxonomy.tsv`` (``Feature ID``,
                   ``Taxon``) or a DADA2 ``assignTaxonomy``/``addSpecies`` table (columns
                   Kingdom ... Genus [Species])
``kraken2``        Kraken 2 reports (``--report``; one file per sample, a folder or a glob)
``bracken``        Bracken species outputs (one file per sample, a folder or a glob)
``gtdbtk``         MAGs: GTDB-Tk ``*.summary.tsv`` plus a genome abundance table (e.g. CoverM
                   ``genome`` relative abundance)
=================  ==========================================================================

The output is a wide table (features x samples) whose feature names MicroFlow places on the GTDB
tree:

* taxonomies that already use GTDB names (GTDB r207+, Greengenes2, GTDB-Tk) become GTDB lineage
  strings ``d__...;p__...;...;s__Genus species``;
* taxonomies with NCBI-style names (SILVA, Greengenes 13_8, RDP, DADA2 with SILVA/RDP training
  sets, Kraken 2 / Bracken) become lineage strings too, but their genus and species names are
  translated to GTDB: species through the genome-based NCBI -> GTDB crosswalk (``microflow setup``
  with the default ``--ncbi``), genera through the crosswalk too, except that a genus whose vote stops above genus rank (GTDB
  split it) is kept as the GTDB genus of the same name when there is one; without the crosswalk all
  names are matched to GTDB names directly.

Uninformative names are removed so that a feature is placed at its deepest *meaningful* rank:
"uncultured", "metagenome", "unidentified", "Incertae Sedis", SILVA informal groups
("Lachnospiraceae_NK4A136_group", "UCG-002", "[Eubacterium]_hallii_group", numbered genera such
as "Ruminococcus_2") and species epithets such as "sp." or "bacterium".  Two SILVA names are
mapped to their GTDB counterparts: "Escherichia-Shigella" -> *Escherichia* and
"Clostridium_sensu_stricto_N" -> *Clostridium*.  Every decision is listed in the conversion
report written next to the output.
"""

from __future__ import annotations

import glob as _glob
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RANKS = ("d", "p", "c", "o", "f", "g", "s")
RANK_WORDS = ("domain", "phylum", "class", "order", "family", "genus", "species")
DADA2_COLUMNS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")
CONVERT_FORMATS = ("auto", "biom", "qiime2", "asv", "kraken2", "bracken", "gtdbtk")
STYLES = ("auto", "gtdb", "silva", "greengenes", "ncbi")

_UNINFORMATIVE = re.compile(
    r"uncultured|metagenome|unidentified|unknown|unclassified|unassigned|incertae[ _]sedis|"
    r"ambiguous[ _]taxa|^nan$|^none$|^na$|^$",
    re.IGNORECASE,
)
_SILVA_INFORMAL_GENUS = re.compile(
    r"\[|\]|_group$| group$|UCG[-_]?\d|^[A-Za-z]+_\d+$|^[A-Za-z]+ \d+$|^[A-Z]{1,3}\d|"
    r"_[A-Z]+\d+[A-Z\d]*_|-\d+$|^.+aceae[_ ]"
)
_GTDB_SUFFIX = re.compile(r"_[A-Z]{1,2}$")


class ConvertError(ValueError):
    def __init__(self, message: str, suggestion: str = "") -> None:
        super().__init__(message)
        self.suggestion = suggestion


@dataclass
class Converted:
    """A converted table plus a per-feature report of what was done."""

    table: pd.DataFrame  # features x samples (index = MicroFlow feature label)
    report: pd.DataFrame  # one row per input feature
    source_format: str
    style: str
    notes: list[str] = field(default_factory=list)

    def write(self, out: str | Path) -> tuple[Path, Path]:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        sep = "," if out.suffix.lower() == ".csv" else "\t"
        t = self.table.copy()
        t.index.name = "feature"
        t.to_csv(out, sep=sep)
        rep = out.with_name(out.stem + "_conversion_report.tsv")
        self.report.to_csv(rep, sep="\t", index=False)
        return out, rep


# ----------------------------------------------------------------- taxonomy strings
def _split_tokens(s: str) -> list[str]:
    return [t.strip() for t in re.split(r"[;|]", str(s)) if t.strip()]


def _token_rank(tok: str) -> tuple[str | None, str]:
    """('g', 'Bacteroides') for 'g__Bacteroides', 'D_5__Bacteroides' or 'k__Bacteria' (-> 'd')."""
    m = re.match(r"^D_(\d)__(.*)$", tok)
    if m:
        i = int(m.group(1))
        return (RANKS[i] if i < 7 else None), m.group(2).strip()
    m = re.match(r"^([kdpcofgst])__(.*)$", tok)
    if m:
        r = "d" if m.group(1) == "k" else m.group(1)
        return (r if r in RANKS else None), m.group(2).strip()
    return None, tok


def detect_style(taxa: pd.Series) -> str:
    """Guess the naming system of a set of taxonomy strings (GTDB-like or NCBI-like)."""
    s = taxa.dropna().astype(str)
    if s.empty:
        return "ncbi"
    if s.str.contains(r"(?:^|;)\s*D_\d__").mean() > 0.3:
        return "silva"
    if s.str.contains(r"(?:^|;)\s*k__").mean() > 0.3:
        return "greengenes"
    toks = s.str.split(r"\s*;\s*").explode()
    names = toks.str.replace(r"^[a-z]__", "", regex=True)
    gtdb_like = (
        names.str.contains(_GTDB_SUFFIX).mean()
        + names.str.contains(r"^sp\d{6,}$|\bsp\d{6,}\b").mean()
    )
    silva_like = names.str.contains(r"uncultured|_group$|UCG-|metagenome", case=False).mean()
    if s.str.contains(r"(?:^|;)\s*d__").mean() > 0.3:
        return "gtdb" if gtdb_like >= silva_like and gtdb_like > 0.002 else "silva"
    return "ncbi"


def _clean_genus(name: str, style: str) -> tuple[str, str]:
    """Cleaned genus name ('' if uninformative) and a note."""
    n = re.sub(r"^Candidatus[ _]", "", name.strip().strip("'\""))
    if _UNINFORMATIVE.search(n):
        return "", "uninformative genus"
    if style != "gtdb":
        if n.lower().startswith("escherichia-shigella"):
            return "Escherichia", "Escherichia-Shigella -> Escherichia"
        m = re.match(r"^Clostridium[_ ]sensu[_ ]stricto", n, re.IGNORECASE)
        if m:
            return "Clostridium", "Clostridium sensu stricto -> Clostridium"
        if _SILVA_INFORMAL_GENUS.search(n):
            return "", f"informal group '{n}' (no GTDB genus)"
        n = n.replace(" ", "_")
    return n, ""


def _clean_species(name: str, genus: str, style: str) -> tuple[str, str]:
    n = name.strip().strip("'\"")
    if style != "gtdb":
        n = n.replace("_", " ")  # SILVA / Greengenes write 'Bacteroides_fragilis'
    n = re.sub(r"\s+", " ", n)
    if not n or _UNINFORMATIVE.search(n):
        return "", ""
    low = n.lower()
    if re.search(r"\bsp\.?$|\bsp\.? |bacterium|\bspp\b|\bcf\.|\bgroup\b", low) and style != "gtdb":
        return "", f"species '{n}' is not a named species"
    if " " not in n:
        if not genus:
            return "", "species epithet without genus"
        n = f"{genus.replace('_', ' ') if style != 'gtdb' else genus} {n}"
    if style != "gtdb" and genus and n.split(" ")[0] != genus:
        # DADA2/SILVA species columns may carry several epithets ('copri/stercorea'): keep the genus only
        return "", f"species '{n}' does not match the genus"
    if "/" in n:
        return "", f"ambiguous species '{n}'"
    return n, ""


def normalize_taxonomy(s: str, style: str = "gtdb") -> tuple[list[str], list[str]]:
    """Seven rank names (with prefixes, '' where missing or uninformative) and notes."""
    out = [""] * 7
    notes: list[str] = []
    toks = _split_tokens(s)
    bare = [t for t in toks if _token_rank(t)[0] is None]
    if bare and len(bare) == len(toks):
        # unprefixed lists (e.g. 'Bacteria; Firmicutes; ...') in rank order
        toks = [f"{RANKS[i]}__{t}" for i, t in enumerate(bare[:7])]
    for t in toks:
        r, name = _token_rank(t)
        if r is None or not name:
            continue
        i = RANKS.index(r)
        if r == "g":
            name, why = _clean_genus(name, style)
            if why:
                notes.append(why)
        elif r == "s":
            continue  # handled after the genus
        elif _UNINFORMATIVE.search(name):
            notes.append(f"uninformative {RANK_WORDS[i]}")
            name = ""
        out[i] = f"{r}__{name}" if name else ""
    sp_tok = next((t for t in toks if _token_rank(t)[0] == "s"), "")
    if sp_tok:
        genus = out[5][3:] if out[5] else ""
        name, why = _clean_species(_token_rank(sp_tok)[1], genus, style)
        if why:
            notes.append(why)
        out[6] = f"s__{name}" if name else ""
    # a name below an empty rank keeps its position; ranks after the deepest kept name are cleared
    return out, notes


def lineage_string(names: list[str]) -> str:
    return ";".join(x for x in names if x)


# ----------------------------------------------------------------- GTDB / NCBI translation
class _Translator:
    """Turn cleaned 7-rank names into placeable GTDB lineages."""

    def __init__(self, ref=None, crosswalk=None) -> None:
        self.ref = ref
        self.cw = crosswalk

    def _known(self, name: str) -> bool:
        if self.ref is None or not name:
            return False
        if name.startswith("s__"):
            return name in self.ref.species_rep
        return bool(self.ref.taxon_leaves(name).size)

    def translate(self, names: list[str], style: str) -> tuple[list[str], str]:
        """(names, method).  NCBI-style genus/species names go through the crosswalk first."""
        if style != "gtdb" and self.cw is not None:
            from microflow.taxonomy.gtdb import parse_lineage
            from microflow.taxonomy.ncbi_crosswalk import name_variants, normalize_name

            _, _, name_m, genus_m = self.cw._maps()
            sp = names[6][3:] if names[6] else ""
            for v in name_variants(sp) if sp else []:
                if v in name_m and name_m[v][0]:
                    return parse_lineage(name_m[v][0]), "ncbi_species_name_vote"
            gn = names[5][3:].replace("_", " ") if names[5] else ""
            key = normalize_name(gn) if gn else ""
            if key and key in genus_m and genus_m[key][0]:
                voted = parse_lineage(genus_m[key][0])
                # when GTDB split the NCBI genus the vote can stop above genus (e.g. Roseburia ->
                # Lachnospiraceae); if GTDB keeps a genus of the same name, use it instead
                if voted[5] or not self._known(names[5]):
                    return voted, "ncbi_genus_name_vote"
        if self.ref is None:
            return names, "names"
        # deepest name that exists in GTDB; deeper names that do not exist are dropped
        keep = list(names)
        for r in range(6, -1, -1):
            if keep[r] and not self._known(keep[r]):
                keep[r] = ""
        return keep, "gtdb_names"


def _translator(ref, ncbi: bool | None) -> _Translator:
    cw = None
    if ref is not None and ncbi is not False:
        try:
            from microflow.taxonomy.ncbi_crosswalk import NCBICrosswalk

            cw = NCBICrosswalk.load(ref)
        except (FileNotFoundError, OSError):
            if ncbi:
                raise
    return _Translator(ref, cw)


# ----------------------------------------------------------------- readers
def read_biom(path: str | Path) -> tuple[pd.DataFrame, pd.Series | None]:
    """BIOM 1.0 (JSON) or 2.1 (HDF5) -> (counts features x samples, taxonomy or None)."""
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head.startswith(b"\x89HDF"):
        return _read_biom_hdf5(path)
    return _read_biom_json(json.loads(path.read_text(encoding="utf-8")))


def _read_biom_json(d: dict) -> tuple[pd.DataFrame, pd.Series | None]:
    rows = [r["id"] for r in d["rows"]]
    cols = [c["id"] for c in d["columns"]]
    nr, nc = d.get("shape", (len(rows), len(cols)))
    if d.get("matrix_type", "sparse") == "sparse":
        m = np.zeros((nr, nc))
        for i, j, v in d["data"]:
            m[int(i), int(j)] = float(v)
    else:
        m = np.asarray(d["data"], dtype=float)
    tax = []
    for r in d["rows"]:
        md = r.get("metadata") or {}
        t = md.get("taxonomy") or md.get("Taxonomy") or md.get("taxon")
        tax.append("; ".join(t) if isinstance(t, list) else (t or ""))
    t = pd.Series(tax, index=rows) if any(tax) else None
    return pd.DataFrame(m, index=rows, columns=cols), t


def _decode(a) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in np.asarray(a).ravel()]


def _read_biom_hdf5(path: Path) -> tuple[pd.DataFrame, pd.Series | None]:
    try:
        import h5py
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ConvertError(
            "This BIOM file is in HDF5 format, which needs the h5py package.",
            'Install it with: pip install "microflow-bio[formats]"  (or: pip install h5py)',
        ) from e
    import scipy.sparse as sps

    with h5py.File(path, "r") as f:
        obs = _decode(f["observation/ids"][:])
        smp = _decode(f["sample/ids"][:])
        g = f["observation/matrix"]
        m = sps.csr_matrix(
            (g["data"][:], g["indices"][:], g["indptr"][:]), shape=(len(obs), len(smp))
        )
        tax = None
        key = "observation/metadata/taxonomy"
        if key in f:
            arr = f[key][:]
            if arr.ndim == 2:
                tax = ["; ".join(x for x in _decode(r) if x) for r in arr]
            else:
                tax = _decode(arr)
    t = pd.Series(tax, index=obs) if tax is not None and any(tax) else None
    return pd.DataFrame(m.toarray(), index=obs, columns=smp), t


def _qza_member(path: Path, suffixes: tuple[str, ...]) -> tuple[str, bytes, str]:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        meta = next((n for n in names if n.endswith("/metadata.yaml")), None)
        typ = ""
        if meta:
            m = re.search(r"type:\s*(.+)", z.read(meta).decode("utf-8", "replace"))
            typ = m.group(1).strip() if m else ""
        data = [n for n in names if "/data/" in n and n.endswith(suffixes)]
        if not data:
            raise ConvertError(
                f"{path.name} does not contain a {' / '.join(suffixes)} file.",
                "Give a FeatureTable[Frequency] artifact (table.qza) and a FeatureData[Taxonomy] "
                "artifact (taxonomy.qza).",
            )
        return data[0], z.read(data[0]), typ


def read_qza_table(path: str | Path) -> tuple[pd.DataFrame, pd.Series | None]:
    name, blob, typ = _qza_member(Path(path), (".biom",))
    if typ and "FeatureTable" not in typ:
        raise ConvertError(f"{Path(path).name} is a {typ} artifact, not a feature table.")
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".biom", delete=False) as tmp:
        tmp.write(blob)
        tmp_path = Path(tmp.name)
    try:
        return read_biom(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def read_taxonomy(path: str | Path) -> pd.Series:
    """Taxonomy table -> Series (feature id -> taxonomy string).

    Accepts QIIME 2 ``taxonomy.tsv`` / ``taxonomy.qza`` (``Feature ID``, ``Taxon``), DADA2 tables
    (rank columns Kingdom ... Species, feature ids or sequences as row names) and two-column tables.
    """
    path = Path(path)
    if path.suffix.lower() == ".qza":
        _, blob, _ = _qza_member(path, (".tsv",))
        df = pd.read_csv(io.BytesIO(blob), sep="\t", dtype=str, comment=None)
    else:
        sep = "," if path.suffix.lower() == ".csv" else "\t"
        df = pd.read_csv(path, sep=sep, dtype=str)
    df = df[~df.iloc[:, 0].astype(str).str.startswith("#q2:")]
    lower = {c.lower().strip(): c for c in df.columns}
    tax_col = next(
        (lower[k] for k in ("taxon", "taxonomy", "consensus lineage") if k in lower), None
    )
    if tax_col:
        idc = next(
            (lower[k] for k in ("feature id", "featureid", "#otuid", "otu id", "id") if k in lower),
            df.columns[0],
        )
        return pd.Series(df[tax_col].fillna("").to_numpy(), index=df[idc].astype(str).to_numpy())
    ranks = [lower[k] for k in DADA2_COLUMNS if k in lower]
    if len(ranks) >= 2:
        idc = df.columns[0] if df.columns[0] not in ranks else None
        ids = df[idc].astype(str) if idc else pd.Series(df.index.astype(str))
        strings = []
        for _, r in df.iterrows():
            parts = []
            for k in DADA2_COLUMNS:
                if k in lower:
                    v = r[lower[k]]
                    v = "" if pd.isna(v) else str(v)
                    parts.append(f"{RANKS[DADA2_COLUMNS.index(k)]}__{v}")
            strings.append(";".join(parts))
        return pd.Series(strings, index=ids.to_numpy())
    if df.shape[1] == 2:
        return pd.Series(
            df.iloc[:, 1].fillna("").to_numpy(), index=df.iloc[:, 0].astype(str).to_numpy()
        )
    raise ConvertError(
        f"Could not find a taxonomy column in {path.name}.",
        "Expected a 'Taxon' column (QIIME 2), rank columns Kingdom ... Genus (DADA2), or two columns "
        "(feature id, taxonomy string).",
    )


def read_count_table(path: str | Path) -> tuple[pd.DataFrame, pd.Series | None]:
    """ASV/OTU table (TSV/CSV/XLSX, '# Constructed from biom file' allowed) -> features x samples."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        lines = [ln for ln in lines if not ln.startswith("# Constructed")]
        sep = "," if lines and lines[0].count(",") > lines[0].count("\t") else "\t"
        df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep)
    df.columns = [str(c).lstrip("#").strip() for c in df.columns]
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    tax = None
    tcol = next(
        (c for c in df.columns if c.lower() in ("taxonomy", "taxon", "consensus lineage")), None
    )
    if tcol:
        tax = df[tcol].fillna("").astype(str)
        df = df.drop(columns=[tcol])
    vals = df.apply(pd.to_numeric, errors="coerce")
    vals = vals.loc[:, vals.notna().mean() > 0.9].fillna(0.0)
    return vals, tax


def _per_sample_files(path: str | Path, patterns: tuple[str, ...]) -> list[Path]:
    p = Path(path)
    if p.is_dir():
        files = sorted(f for pat in patterns for f in p.glob(pat))
    elif any(ch in str(path) for ch in "*?["):
        files = sorted(Path(x) for x in _glob.glob(str(path)))
    else:
        files = [p]
    if not files:
        raise ConvertError(f"No input files found at {path}.")
    return files


def _sample_name(f: Path) -> str:
    n = f.name
    for suf in (".kreport2", ".kreport", ".k2report", ".report", ".bracken", ".txt", ".tsv", ".gz"):
        if n.endswith(suf):
            n = n[: -len(suf)]
    return n


def read_kraken2(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Kraken 2 reports -> species (clade reads) and genus-only reads per sample, NCBI names."""
    cols = {}
    names: dict[str, str] = {}
    for f in _per_sample_files(path, ("*.kreport*", "*.k2report", "*.report", "*.txt")):
        df = pd.read_csv(f, sep="\t", header=None, dtype=str, comment="#")
        if df.shape[1] < 6:
            raise ConvertError(
                f"{f.name} is not a Kraken 2 report (6 tab-separated columns expected)."
            )
        df = df.iloc[:, -6:]
        df.columns = ["pct", "clade", "direct", "rank", "taxid", "name"]
        df["name"] = df["name"].str.strip()
        clade = pd.to_numeric(df["clade"], errors="coerce").fillna(0)
        direct = pd.to_numeric(df["direct"], errors="coerce").fillna(0)
        val = {}
        lineage: list[tuple[str, str]] = []
        for rk, nm, c, d in zip(df["rank"], df["name"], clade, direct, strict=True):
            r0 = rk[:1]
            if r0 in "DPCOFGS" and rk in ("D", "P", "C", "O", "F", "G", "S"):
                level = "DPCOFGS".index(r0)
                lineage = [x for x in lineage if "DPCOFGS".index(x[0]) < level] + [(r0, nm)]
                if rk == "S" and c > 0:
                    key = "s:" + nm
                    val[key] = val.get(key, 0) + c
                    names[key] = ";".join(
                        f"{'dpcofgs'['DPCOFGS'.index(a)]}__{b}" for a, b in lineage
                    )
                elif rk == "G" and d > 0:
                    key = "g:" + nm
                    val[key] = val.get(key, 0) + d
                    names[key] = ";".join(
                        f"{'dpcofgs'['DPCOFGS'.index(a)]}__{b}" for a, b in lineage
                    )
        cols[_sample_name(f)] = pd.Series(val, dtype=float)
    tab = pd.DataFrame(cols).fillna(0.0)
    return tab, pd.Series({k: names[k] for k in tab.index})


def read_bracken(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    cols = {}
    names: dict[str, str] = {}
    for f in _per_sample_files(path, ("*.bracken", "*.tsv", "*.txt")):
        df = pd.read_csv(f, sep="\t")
        need = {"name", "taxonomy_lvl", "new_est_reads"}
        if not need.issubset(df.columns):
            raise ConvertError(
                f"{f.name} is not a Bracken output (columns name, taxonomy_lvl, new_est_reads expected)."
            )
        df = df[df["taxonomy_lvl"].astype(str).isin(["S", "G"])]
        s = {}
        for nm, lvl, v in zip(
            df["name"].astype(str).str.strip(), df["taxonomy_lvl"], df["new_est_reads"], strict=True
        ):
            key = ("s:" if lvl == "S" else "g:") + nm
            s[key] = s.get(key, 0.0) + float(v)
            names[key] = f"g__{nm.split(' ')[0]};s__{nm}" if lvl == "S" else f"g__{nm}"
        cols[_sample_name(f)] = pd.Series(s, dtype=float)
    tab = pd.DataFrame(cols).fillna(0.0)
    return tab, pd.Series({k: names[k] for k in tab.index})


def read_gtdbtk(summary: str | Path, abundance: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """GTDB-Tk summary(ies) + a genome x sample abundance table (CoverM 'genome' output)."""
    parts = []
    for f in _per_sample_files(summary, ("*.summary.tsv",)):
        d = pd.read_csv(f, sep="\t", dtype=str)
        if not {"user_genome", "classification"}.issubset(d.columns):
            raise ConvertError(f"{f.name} is not a GTDB-Tk summary (user_genome, classification).")
        parts.append(d[["user_genome", "classification"]])
    cls = pd.concat(parts).drop_duplicates("user_genome").set_index("user_genome")["classification"]
    ab, _ = read_count_table(abundance)
    ab.columns = [
        re.sub(r"\s*Relative Abundance \(%\)\s*$", "", str(c)).strip() for c in ab.columns
    ]
    ab = ab[~ab.index.str.lower().isin(["unmapped", "unassigned"])]
    ab.index = [re.sub(r"\.(fa|fna|fasta)(\.gz)?$", "", x) for x in ab.index]
    tax = pd.Series({g: cls.get(g, "") for g in ab.index})
    return ab, tax


# ----------------------------------------------------------------- main entry
def detect_input(
    path: str | Path, taxonomy: str | Path | None, abundance: str | Path | None
) -> str:
    p = Path(path)
    if abundance is not None:
        return "gtdbtk"
    if p.suffix.lower() == ".qza":
        return "qiime2"
    if p.suffix.lower() in (".biom", ".hdf5", ".h5"):
        return "biom"
    probe = sorted(p.iterdir())[0] if p.is_dir() and any(p.iterdir()) else p
    if probe.is_file():
        with open(probe, "rb") as fh:
            head = fh.read(4096)
        if head.startswith(b"\x89HDF") or head.lstrip().startswith(b"{"):
            return "biom"
        text = head.decode("utf-8", "replace")
        first = text.splitlines()[0] if text else ""
        if first.startswith("name\ttaxonomy_id\ttaxonomy_lvl"):
            return "bracken"
        if re.match(r"^\s*\d+(\.\d+)?\t\d+\t\d+\t[URDPCOFGS]\d*\t\d+\t", first):
            return "kraken2"
    return "asv"


def convert(
    path: str | Path,
    *,
    taxonomy: str | Path | None = None,
    abundance: str | Path | None = None,
    fmt: str = "auto",
    style: str = "auto",
    ref=None,
    ncbi: bool | None = None,
) -> Converted:
    """Convert a first-processed table into a MicroFlow profile table (see the module docstring).

    ref: a loaded ``GTDBReference`` to check names against GTDB r226 (recommended); without it the
    cleaned names are written as they are.  ncbi: use the NCBI -> GTDB crosswalk for NCBI-style
    names (None = when available, True = required, False = never).
    """
    fmt = detect_input(path, taxonomy, abundance) if fmt == "auto" else fmt
    notes: list[str] = []
    if fmt == "biom":
        tab, tax = read_biom(path)
    elif fmt == "qiime2":
        tab, tax = read_qza_table(path)
    elif fmt == "asv":
        tab, tax = read_count_table(path)
    elif fmt == "kraken2":
        tab, tax = read_kraken2(path)
        style = "ncbi" if style == "auto" else style
    elif fmt == "bracken":
        tab, tax = read_bracken(path)
        style = "ncbi" if style == "auto" else style
    elif fmt == "gtdbtk":
        if abundance is None:
            raise ConvertError(
                "GTDB-Tk input needs --abundance (a genome x sample abundance table)."
            )
        tab, tax = read_gtdbtk(path, abundance)
        style = "gtdb" if style == "auto" else style
    else:
        raise ConvertError(
            f"Unknown input format {fmt!r}; choose one of {', '.join(CONVERT_FORMATS)}."
        )
    if taxonomy is not None:
        tax = read_taxonomy(taxonomy)
    if tax is None:
        raise ConvertError(
            "The table has no taxonomy.",
            "Give the taxonomy with --taxonomy (QIIME 2 taxonomy.qza/.tsv or a DADA2 taxonomy table).",
        )
    tab = _orient(tab, tax)
    tax = tax.reindex(tab.index)
    missing = int(tax.isna().sum())
    if missing:
        notes.append(f"{missing} feature(s) of the table have no taxonomy and were left out.")
        tab, tax = tab[tax.notna()], tax[tax.notna()]
    st = detect_style(tax) if style == "auto" else style
    tr = _translator(ref, ncbi if st != "gtdb" else False)
    if st != "gtdb" and tr.cw is None and ref is not None:
        notes.append(
            "The NCBI -> GTDB crosswalk is not available (run 'microflow setup' with the default "
            "--ncbi); genus and species names were matched to GTDB names directly, which is "
            "approximate for genera that GTDB splits or renames."
        )
    rows, labels = [], []
    for fid, t in tax.items():
        names, why = normalize_taxonomy(t, st)
        names2, method = tr.translate(names, st)
        lab = lineage_string(names2)
        deepest = next((RANK_WORDS[i] for i in range(6, -1, -1) if names2[i]), "none")
        rows.append(
            {
                "feature_id": fid,
                "input_taxonomy": t,
                "microflow_feature": lab,
                "resolved_rank": deepest,
                "method": method if lab else "unplaced",
                "notes": "; ".join(why),
            }
        )
        labels.append(lab if lab else "Unclassified")
    report = pd.DataFrame(rows)
    out = tab.copy()
    out.index = labels
    out = out.groupby(level=0, sort=False).sum()
    counts = report["resolved_rank"].value_counts()
    notes.append(
        "Features resolved to: "
        + ", ".join(
            f"{k} {int(counts.get(k, 0))}" for k in (*RANK_WORDS[::-1], "none") if counts.get(k, 0)
        )
        + f" (naming system: {st})."
    )
    return Converted(out, report, fmt, st, notes)


def _orient(tab: pd.DataFrame, tax: pd.Series) -> pd.DataFrame:
    """Features as rows: transpose when the taxonomy ids match the columns rather than the rows."""
    ids = set(tax.index.astype(str))
    rows = np.mean([str(x) in ids for x in tab.index]) if len(tab.index) else 0
    cols = np.mean([str(x) in ids for x in tab.columns]) if len(tab.columns) else 0
    t = tab.T if cols > rows else tab
    t.index = t.index.astype(str)
    return t
