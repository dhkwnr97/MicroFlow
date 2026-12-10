"""Read microbiome profile tables (plus sample metadata) into a :class:`ProfileSet`.

Supported inputs (detected automatically; force one with ``fmt=``):

``metaphlan4``
    MetaPhlAn 4.x output.  Single-sample files start with ``#`` header lines such
    as ``#mpa_vJan26_CHOCOPhlAnSGB_202611`` and
    ``#clade_name<TAB>NCBI_tax_id<TAB>relative_abundance<TAB>additional_species``.
    A directory or glob of such files is read as one table (sample id = file
    name without extension and without a trailing ``_profile``).  Tables merged
    with ``merge_metaphlan_tables.py`` (first column ``clade_name``, optional
    ``clade_taxid``/``NCBI_tax_id`` column, then one column per sample) are read
    too.  MetaPhlAn reports every rank; only the leaves are kept so that nothing
    is counted twice: the SGB rows (``...|t__SGB4121``; feature id ``t__SGB4121``)
    when present, otherwise the species rows (``...|s__X``).
``metaphlan3``
    MetaPhlAn 2/3 and curatedMetagenomicData tables with lineage rows like
    ``k__Bacteria|p__...|s__Bacteroides_dorei`` (samples as columns, or the
    transposed orientation).
``cmd``
    curatedMetagenomicData exports with short row names ``species:Bacteroides dorei``
    / ``genus:Streptococcus`` (counts or relative abundances).
``motus``
    mOTUs 2/3 profiles: rows ``Bacteroides vulgatus [ref_mOTU_v3_00001]`` plus an
    ``unassigned`` row; an ``NCBI_tax_id`` column is used when present.
``gmrepo``
    GMrepo species abundance tables (``accession_id``/``run_id``,
    ``ncbi_taxon_id``, ``taxon_rank_level``, ``relative_abundance``); species rows
    are kept, taxon id -1 is the unclassified fraction.
``long``
    Long tables with a sample column, a feature column and a value column.
``wide``
    Any other CSV / TSV / XLSX table of samples x features or features x
    samples.  Feature names may be GTDB lineages (``d__...;...;s__...``, placed
    directly), MetaPhlAn-style lineages, NCBI taxids, or plain species names.
``bundle``
    A MicroFlow bundle folder (see :mod:`microflow.io.bundle`).

Values become relative abundances in [0, 1]: percentages are divided by 100,
count tables are divided by each sample's total, fractions are kept.  Eukaryotic
and viral rows (MicroFlow's tree covers Bacteria and Archaea) and unclassified
rows are excluded from ``X``; their per-sample fractions are kept in the sample
table (``eukaryote_fraction``, ``unclassified_fraction``).  Nothing is dropped
silently: every excluded row category is counted in ``source["dropped"]`` and
explained in plain language in ``source["notes"]`` / ``source["warnings"]``.
"""

from __future__ import annotations

import glob as _glob
import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.io.profiles import ProfileSet
from microflow.taxonomy.ncbi_crosswalk import genus_from_name, normalize_taxid

__all__ = [
    "ProfileReadError",
    "read_any",
    "read_metaphlan",
    "read_motus",
    "read_gmrepo",
    "read_long",
    "read_wide",
    "read_metadata",
    "FORMATS",
]

FORMATS = (
    "auto",
    "metaphlan",
    "metaphlan4",
    "metaphlan3",
    "cmd",
    "motus",
    "gmrepo",
    "long",
    "wide",
    "bundle",
)

_TEXT_SUFFIXES = {".txt", ".tsv", ".csv", ".tab", ".profile", ".gz", ".mpa", ".out"}
_EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}
_UNCLASSIFIED = {
    "unclassified",
    "unassigned",
    "unknown",
    "-1",
    "no hit",
    "no_hit",
    "unmapped",
    "unclassified reads",
}
_NONBACTERIAL = ("k__Eukaryota", "k__Viruses", "d__Eukaryota", "d__Viruses", "k__Viroids")
_TAXID_COL = re.compile(r"^(ncbi[_ ]?)?(clade_)?tax(on)?[_ ]?id$|^ncbi_tax_id$|^taxid$", re.I)
_ANNOT_COLS = {
    "additional_species",
    "taxonomy",
    "lineage",
    "scientific_name",
    "name",
    "rank",
    "taxon_rank_level",
    "taxon_rank",
    "kingdom",
    "description",
}
_SAMPLE_COLS = (
    "sample_id",
    "sample",
    "sampleid",
    "sample_name",
    "sample_alias",
    "run_id",
    "run",
    "accession_id",
    "accession",
    "sample_accession",
    "srs",
    "srr",
    "id",
)
_FEATURE_COLS = (
    "feature_id",
    "feature",
    "taxon",
    "taxonomy",
    "clade_name",
    "clade",
    "species",
    "taxon_name",
    "lineage",
    "otu",
    "asv",
    "sgb",
    "ncbi_taxon_id",
    "taxid",
    "tax_id",
    "scientific_name",
    "name",
)
_VALUE_COLS = (
    "value",
    "abundance",
    "relative_abundance",
    "rel_abund",
    "rel_ab",
    "relab",
    "count",
    "counts",
    "reads",
    "read_count",
    "fraction",
    "percent",
    "percentage",
    "proportion",
)
_NUMERICISH = re.compile(
    r"^\s*(?:[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[\d|]+|NA|NaN|nan|-|)\s*$"
)
_TAXON_LIKE = re.compile(
    r"(__|\||;|\[(?:ref|meta|ext)_mOTU|^(?:species|genus|family|order|class|phylum|kingdom|domain|strain):"
    r"|^[A-Z][a-z]+[ _](?:[a-z]{3,}|sp\.?|bacterium)\b|^Candidatus\s|^\[[A-Z][a-z]+\]\s|^unclassified$"
    r"|^unassigned$)"
)
_MOTU_RE = re.compile(r"^(.*?)\s*\[((?:ref|meta|ext)_mOTU_v\d+_\d+)\]\s*$")
_RANK_PREFIX_RE = re.compile(
    r"^(species|genus|family|order|class|phylum|kingdom|domain|strain)\s*:\s*(.+)$", re.I
)
_ID_SUFFIXES = re.compile(
    r"([._-](?:metaphlan\d?|mpa\d?|motus\d?)?[._-]?(?:profile|profiled|bugs_list|taxonomic_profile|"
    r"metaphlan\d?|mpa\d?|motus\d?|rel_ab))$",
    re.I,
)


class ProfileReadError(ValueError):
    """A profile or metadata file could not be read; ``suggestion`` says how to fix it."""

    def __init__(self, message: str, suggestion: str = "") -> None:
        super().__init__(message)
        self.suggestion = suggestion


# ===================================================================== raw tables
@dataclass
class _Raw:
    """A parsed table before leaf selection and scaling (features x samples)."""

    values: pd.DataFrame  # index: raw feature label, columns: sample ids
    fmt: str
    layout: str
    orientation: str = "features_x_samples"
    files: list[str] = field(default_factory=list)
    database: str = ""
    profiler: str = ""
    taxid: dict[str, str] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    unclassified: pd.Series | None = None  # per sample, raw scale (formats with explicit fields)
    expected_scale: str = ""
    scheme: str = ""
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)
    filled: int = 0


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _head_lines(path: Path, n: int = 400) -> list[str]:
    out = []
    with _open_text(path) as fh:
        for i, line in enumerate(fh):
            if i >= n:
                break
            out.append(line.rstrip("\n").rstrip("\r"))
    return out


def _sniff_sep(path: Path, lines: list[str]) -> str:
    name = path.name.lower().removesuffix(".gz")
    body = [ln for ln in lines if ln and not ln.startswith("#")][:50] or lines[:50]
    tabs = sum(ln.count("\t") for ln in body)
    commas = sum(ln.count(",") for ln in body)
    if name.endswith(".csv"):
        return "," if commas >= tabs or tabs == 0 else "\t"
    if tabs:
        return "\t"
    if commas:
        return ","
    return (
        r"\s+"
        if any(";" not in ln and " " in ln for ln in body) and not any("|" in ln for ln in body)
        else "\t"
    )


def _is_headerish(cells: list[str]) -> bool:
    return any(c.strip() and not _NUMERICISH.match(c) for c in cells[1:])


def _parse_table(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read a text or Excel table as strings; returns (table, leading '#' comment lines).

    The header is the first non-comment line when it looks like a header,
    otherwise the last comment line (MetaPhlAn single-sample files, mOTUs).
    """
    suffix = path.suffix.lower()
    if suffix in _EXCEL_SUFFIXES:
        try:
            df = pd.read_excel(path, sheet_name=0, dtype=str)
        except ImportError as e:
            raise ProfileReadError(
                f"Reading Excel files needs the 'openpyxl' package ({path.name}).",
                "Install it with: pip install 'microflow[excel]'  (or save the sheet as CSV).",
            ) from e
        df = df.fillna("")
        df.columns = [str(c).strip() for c in df.columns]
        return df, []
    if suffix == ".parquet":
        df = pd.read_parquet(path)
        return df.astype(str).replace({"nan": "", "None": ""}), []
    lines = _head_lines(path)
    if not lines:
        raise ProfileReadError(
            f"{path.name} is empty.", "Check that the file was written completely."
        )
    comments: list[str] = []
    for ln in lines:
        if ln.startswith("#"):
            comments.append(ln)
        else:
            break
    rest = lines[len(comments) :]
    sep = _sniff_sep(path, lines)
    splitter = (
        (lambda s: re.split(r"\s+", s.strip())) if sep == r"\s+" else (lambda s: s.split(sep))
    )
    header_from_comment = bool(comments) and (not rest or not _is_headerish(splitter(rest[0])))
    kw = dict(
        sep=sep,
        dtype=str,
        keep_default_na=False,
        na_values=[],
        skip_blank_lines=True,
        engine="python" if sep == r"\s+" else "c",
        index_col=False,
    )
    try:
        if header_from_comment:
            names = [c.strip() for c in splitter(comments[-1].lstrip("#").strip())]
            ncols = max((len(splitter(r)) for r in rest[:200] if r.strip()), default=len(names))
            if ncols > len(names):
                names += [f"column_{i}" for i in range(len(names), ncols)]
            df = pd.read_csv(path, skiprows=len(comments), header=None, names=names, **kw)
        else:
            df = pd.read_csv(path, skiprows=len(comments), header=0, **kw)
    except Exception as e:  # pandas raises many parser errors
        raise ProfileReadError(
            f"Could not read {path.name} as a table ({type(e).__name__}: {e}).",
            "Save the file as a tab- or comma-separated table with one header row.",
        ) from e
    df.columns = [str(c).strip().lstrip("#").strip() for c in df.columns]
    if len(df.columns) and df.columns[0] == "":
        df = df.rename(columns={"": "feature_id"})
    return df, comments


def _database(comments: list[str]) -> str:
    for c in comments:
        m = re.match(r"#\s*(mpa_\S+)", c)
        if m:
            return m.group(1)
    return ""


def _to_numeric(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Numeric copy of a string table; returns (table, number of empty/NA cells set to 0)."""
    out = (
        df.apply(lambda s: pd.to_numeric(s, errors="coerce"))
        if len(df.columns)
        else df.astype(float)
    )
    out = out.astype(float)
    n_na = int(out.isna().to_numpy().sum())
    return out.fillna(0.0), n_na


def _numeric_fraction(s: pd.Series) -> float:
    v = s.astype(str).str.strip()
    v = v[(v != "") & (~v.str.upper().isin(["NA", "NAN", "-"]))]
    if v.empty:
        return 1.0
    return float(pd.to_numeric(v, errors="coerce").notna().mean())


def _taxon_score(labels) -> float:
    lab = pd.Series([str(x) for x in labels])
    if lab.empty:
        return 0.0
    return float(lab.map(lambda s: bool(_TAXON_LIKE.search(s.strip()))).mean())


def _sample_stem(path: Path) -> str:
    name = path.name
    for suf in (".gz", ".bz2"):
        name = name.removesuffix(suf)
    p = Path(name)
    stem = p.stem if p.suffix.lower() in _TEXT_SUFFIXES | {".txt"} else name
    for suf in (
        "_profile",
        ".profile",
        "_metaphlan",
        ".metaphlan",
        "_bugs_list",
        "_motus",
        ".motus",
    ):
        if stem.endswith(suf) and len(stem) > len(suf):
            stem = stem[: -len(suf)]
    return stem


def _dedupe_index(values: pd.DataFrame, raw: _Raw, what: str = "rows") -> pd.DataFrame:
    dup = values.index.duplicated(keep=False)
    if dup.any():
        n = int(values.index.duplicated().sum())
        raw.notes.append(f"{n} {what} had the same name as another row and were added together.")
        raw.dropped["duplicate_rows_summed"] = raw.dropped.get("duplicate_rows_summed", 0) + n
        values = values.groupby(level=0, sort=False).sum()
    return values


# --------------------------------------------------------------- classification
def _first_col(df: pd.DataFrame) -> pd.Series:
    return df.iloc[:, 0].astype(str).str.strip()


def _looks_metaphlan_labels(labels: pd.Series) -> bool:
    lab = labels.astype(str)
    return (
        bool(len(lab)) and float(lab.str.contains(r"(?:^|\|)[kpcofgst]__", regex=True).mean()) > 0.5
    )


def _col_lookup(df: pd.DataFrame, candidates) -> str | None:
    low = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in low:
            return low[cand]
    return None


def _classify(df: pd.DataFrame, comments: list[str]) -> str:
    cols = [c.lower().strip() for c in df.columns]
    text = "\n".join(comments).lower()
    if (
        "ncbi_taxon_id" in cols
        and "relative_abundance" in cols
        and any(
            c in cols
            for c in ("accession_id", "run_id", "run", "sample_id", "accession", "project_id")
        )
    ):
        return "gmrepo"
    first = _first_col(df) if len(df.columns) else pd.Series([], dtype=str)
    if (
        "motus" in text
        or (cols and cols[0] == "consensus_taxonomy")
        or (len(first) and float(first.str.contains(r"_mOTU_v\d", regex=True).mean()) > 0.2)
    ):
        return "motus"
    if _long_columns(df) is not None:
        return "long"
    if "#mpa_" in text or (cols and cols[0] == "clade_name") or _looks_metaphlan_labels(first):
        return "metaphlan"
    if len(df.columns) > 1 and _looks_metaphlan_labels(pd.Series(df.columns[1:])):
        return "metaphlan"
    return "wide"


def _long_columns(df: pd.DataFrame) -> tuple[str, str, str] | None:
    s = _col_lookup(df, _SAMPLE_COLS)
    f = _col_lookup(df, [c for c in _FEATURE_COLS])
    v = _col_lookup(df, _VALUE_COLS)
    if not (s and f and v) or len({s, f, v}) < 3:
        return None
    if len(df.columns) > 8:  # long tables have few columns
        return None
    if df[s].nunique() >= len(df):  # every row a different sample: not long
        return None
    if _numeric_fraction(df[v]) < 0.9:
        return None
    return s, f, v


# ================================================================ per-format readers
def read_metaphlan(path: str | Path) -> _Raw:
    """Parse one MetaPhlAn file (single-sample output or merged table)."""
    path = Path(path)
    df, comments = _parse_table(path)
    return _metaphlan_from_table(df, comments, path)


def _metaphlan_from_table(df: pd.DataFrame, comments: list[str], path: Path) -> _Raw:
    db = _database(comments)
    cols_low = [c.lower() for c in df.columns]
    label_col = df.columns[0]
    taxcol = next((c for c in df.columns[1:] if _TAXID_COL.match(c.strip())), None)
    raw = _Raw(
        values=pd.DataFrame(),
        fmt="metaphlan",
        layout="merged",
        files=[str(path)],
        database=db,
        expected_scale="percent",
    )
    if "relative_abundance" in cols_low:  # single-sample output
        vcol = df.columns[cols_low.index("relative_abundance")]
        sid = _sample_stem(path)
        vals, nna = _to_numeric(df[[vcol]])
        vals.columns = [sid]
        raw.layout = "single"
    elif (
        len(df.columns) == 2
        and comments
        and _numeric_fraction(df.iloc[:, 1]) > 0.9
        and not _is_merged_header(df.columns[1])
    ):
        vals, nna = _to_numeric(df.iloc[:, [1]])  # MetaPhlAn 2 style two-column output
        vals.columns = [_sample_stem(path)]
        raw.layout = "single"
    else:
        sample_cols = [c for c in df.columns[1:] if c != taxcol and c.lower() not in _ANNOT_COLS]
        nonnum = [c for c in sample_cols if _numeric_fraction(df[c]) < 0.5]
        if nonnum:
            raw.notes.append(f"Ignored non-numeric column(s): {', '.join(map(str, nonnum[:5]))}.")
            raw.dropped["non_numeric_columns"] = len(nonnum)
        sample_cols = [c for c in sample_cols if c not in nonnum]
        labels_are_rows = _looks_metaphlan_labels(_first_col(df))
        if not labels_are_rows and _looks_metaphlan_labels(pd.Series(df.columns[1:])):
            return _transposed_lineage_table(df, raw)
        vals, nna = _to_numeric(df[sample_cols])
        vals.columns = [_strip_profile_suffix(str(c)) for c in sample_cols]
    labels = df[label_col].astype(str).str.strip()
    vals.index = pd.Index(labels, name="label")
    raw.filled = nna
    if taxcol is not None:
        raw.taxid = dict(zip(labels, df[taxcol].astype(str).str.strip(), strict=True))
    raw.values = _dedupe_index(vals, raw)
    return raw


def _is_merged_header(name: str) -> bool:
    return name.lower() not in (
        "metaphlan_analysis",
        "metaphlan2_analysis",
        "metaphlan3_analysis",
        "relative_abundance",
    )


def _strip_profile_suffix(s: str) -> str:
    for suf in ("_profile", ".profile"):
        if s.endswith(suf) and len(s) > len(suf):
            return s[: -len(suf)]
    return s


def _transposed_lineage_table(df: pd.DataFrame, raw: _Raw) -> _Raw:
    ids = _first_col(df)
    feat_cols = [c for c in df.columns[1:] if _TAXON_LIKE.search(str(c))]
    other = [c for c in df.columns[1:] if c not in feat_cols]
    if other:
        raw.notes.append(
            f"Set aside {len(other)} column(s) that are not taxa: {', '.join(map(str, other[:5]))}."
        )
        raw.dropped["non_taxon_columns"] = len(other)
    vals, nna = _to_numeric(df[feat_cols])
    vals.index = ids
    raw.values = _dedupe_index(vals.T, raw)
    raw.values.columns = [str(c) for c in raw.values.columns]
    raw.orientation = "samples_x_features"
    raw.filled = nna
    return raw


def read_motus(path: str | Path) -> _Raw:
    """Parse an mOTUs 2/3 profile (single or merged); the 'unassigned' row is the unclassified part."""
    path = Path(path)
    df, comments = _parse_table(path)
    return _motus_from_table(df, comments, path)


def _motus_from_table(df: pd.DataFrame, comments: list[str], path: Path) -> _Raw:
    raw = _Raw(
        values=pd.DataFrame(), fmt="motus", layout="merged", files=[str(path)], profiler="mOTUs"
    )
    m = re.search(r"motus version (\S+)", "\n".join(comments), re.I)
    if m:
        raw.profiler = f"mOTUs {m.group(1)}"
        raw.database = f"mOTUs {m.group(1)}"
    label_col = df.columns[0]
    taxcol = next((c for c in df.columns[1:] if _TAXID_COL.match(c.strip())), None)
    sample_cols = [c for c in df.columns[1:] if c != taxcol and c.lower() not in _ANNOT_COLS]
    nonnum = [c for c in sample_cols if _numeric_fraction(df[c]) < 0.5]
    sample_cols = [c for c in sample_cols if c not in nonnum]
    if nonnum:
        raw.notes.append(f"Ignored non-numeric column(s): {', '.join(map(str, nonnum[:5]))}.")
    vals, nna = _to_numeric(df[sample_cols])
    if len(sample_cols) == 1 and sample_cols[0].lower() in (
        "sample",
        "unnamed",
        "unnamed sample",
        "column_2",
        "column_1",
        "",
    ):
        vals.columns = [_sample_stem(path)]
        raw.layout = "single"
    else:
        vals.columns = [str(c) for c in sample_cols]
        raw.layout = "single" if len(sample_cols) == 1 else "merged"
    labels = df[label_col].astype(str).str.strip()
    vals.index = pd.Index(labels, name="label")
    if taxcol is not None:
        raw.taxid = dict(zip(labels, df[taxcol].astype(str).str.strip(), strict=True))
    raw.filled = nna
    raw.values = _dedupe_index(vals, raw)
    raw.scheme = "motus"
    return raw


def read_gmrepo(path: str | Path) -> _Raw:
    """Parse a GMrepo species abundance table (long format)."""
    path = Path(path)
    df, _ = _parse_table(path)
    return _gmrepo_from_table(df, path)


def _gmrepo_from_table(df: pd.DataFrame, path: Path) -> _Raw:
    low = {c.lower().strip(): c for c in df.columns}
    scol = next(
        low[c] for c in ("accession_id", "run_id", "run", "sample_id", "accession") if c in low
    )
    tcol, vcol = low["ncbi_taxon_id"], low["relative_abundance"]
    rcol = low.get("taxon_rank_level") or low.get("taxon_rank") or low.get("rank")
    ncol = low.get("scientific_name") or low.get("taxon_name") or low.get("name")
    raw = _Raw(
        values=pd.DataFrame(),
        fmt="gmrepo",
        layout="long",
        files=[str(path)],
        profiler="GMrepo",
        expected_scale="percent",
        scheme="taxid",
    )
    tax = df[tcol].map(normalize_taxid)
    tax_raw = df[tcol].astype(str).str.strip()
    unc = tax_raw.isin(["-1", "-1.0"])
    rank = (
        df[rcol].astype(str).str.lower().str.strip()
        if rcol
        else pd.Series("species", index=df.index)
    )
    species = rank == "species"
    val = pd.to_numeric(df[vcol], errors="coerce")
    raw.filled = int(val.isna().sum())
    val = val.fillna(0.0)
    sid = df[scol].astype(str).str.strip()
    keep = species & ~unc & (tax != "")
    n_other = int((~species & ~unc).sum())
    if n_other:
        raw.dropped["higher_rank_rows"] = n_other
        raw.notes.append(
            f"Used the species rows; {n_other} rows at other ranks (genus, family, ...) were "
            "not needed because they summarise the species rows."
        )
    n_bad = int((species & ~unc & (tax == "")).sum())
    if n_bad:
        raw.dropped["rows_without_taxid"] = n_bad
        raw.warnings.append(f"{n_bad} species rows had no usable NCBI taxon id and were left out.")
    long = pd.DataFrame({"s": sid[keep], "f": tax[keep], "v": val[keep]})
    vals = long.groupby(["f", "s"], sort=False)["v"].sum().unstack(fill_value=0.0)
    order = pd.unique(sid)
    vals = vals.reindex(columns=order, fill_value=0.0)
    vals.index = pd.Index(vals.index.astype(str), name="label")
    vals.columns = [str(c) for c in vals.columns]
    if unc.any():
        u = pd.DataFrame({"s": sid[unc], "v": val[unc], "sp": species[unc]})
        u_sp = u[u["sp"]].groupby("s")["v"].sum()
        u_any = u.groupby("s")["v"].max()
        uncl = u_sp.reindex(order).fillna(u_any.reindex(order)).fillna(0.0)
        raw.unclassified = uncl.reindex(vals.columns).fillna(0.0)
        raw.dropped["unclassified_rows"] = int(unc.sum())
    if ncol:
        raw.names = dict(zip(tax[keep], df.loc[keep, ncol].astype(str).str.strip(), strict=True))
    raw.values = vals.astype(float)
    return raw


def read_long(path: str | Path, columns: tuple[str, str, str] | None = None) -> _Raw:
    """Parse a long table (one row per sample x feature)."""
    path = Path(path)
    df, _ = _parse_table(path)
    return _long_from_table(df, path, columns)


def _long_from_table(
    df: pd.DataFrame, path: Path, columns: tuple[str, str, str] | None = None
) -> _Raw:
    cols = columns or _long_columns(df)
    if cols is None:
        raise ProfileReadError(
            f"{path.name} does not look like a long table (need a sample column, a feature column and a "
            f"value column; found columns: {', '.join(map(str, df.columns[:10]))}).",
            "Name the columns e.g. 'sample', 'feature', 'value', or use a wide table.",
        )
    s, f, v = cols
    raw = _Raw(values=pd.DataFrame(), fmt="long", layout="long", files=[str(path)])
    val = pd.to_numeric(df[v], errors="coerce")
    raw.filled = int(val.isna().sum())
    long = pd.DataFrame(
        {
            "s": df[s].astype(str).str.strip(),
            "f": df[f].astype(str).str.strip(),
            "v": val.fillna(0.0),
        }
    )
    n_dup = int(long.duplicated(["s", "f"]).sum())
    if n_dup:
        raw.notes.append(f"{n_dup} repeated sample/feature pairs were added together.")
        raw.dropped["duplicate_rows_summed"] = n_dup
    vals = long.groupby(["f", "s"], sort=False)["v"].sum().unstack(fill_value=0.0)
    vals = vals.reindex(columns=pd.unique(long["s"]), fill_value=0.0)
    vals.index = pd.Index(vals.index.astype(str), name="label")
    vals.columns = [str(c) for c in vals.columns]
    raw.values = vals.astype(float)
    raw.notes.append(
        f"Read as a long table (samples from '{s}', taxa from '{f}', values from '{v}')."
    )
    return raw


def read_wide(path: str | Path, meta_ids: set[str] | None = None) -> _Raw:
    """Parse a generic wide table (either orientation)."""
    path = Path(path)
    df, _ = _parse_table(path)
    return _wide_from_table(df, path, meta_ids)


def _wide_from_table(df: pd.DataFrame, path: Path, meta_ids: set[str] | None) -> _Raw:
    raw = _Raw(values=pd.DataFrame(), fmt="wide", layout="wide", files=[str(path)])
    if len(df.columns) < 2:
        raise ProfileReadError(
            f"{path.name} has only one column.",
            "A profile table needs taxon names plus one column per sample (or the reverse).",
        )
    rows = _first_col(df)
    data_cols = [
        c
        for c in df.columns[1:]
        if not _TAXID_COL.match(str(c).strip()) and str(c).lower().strip() not in _ANNOT_COLS
    ]
    orient = _orientation(rows, pd.Series([str(c) for c in data_cols]), meta_ids)
    if orient == "samples_x_features":
        num = [c for c in data_cols if _numeric_fraction(df[c]) >= 0.5]
        nonnum = [c for c in data_cols if c not in num]
        if nonnum:
            raw.notes.append(
                f"Set aside {len(nonnum)} non-numeric column(s) (probably metadata): "
                f"{', '.join(map(str, nonnum[:5]))}."
            )
            raw.dropped["non_numeric_columns"] = len(nonnum)
        taxonlike = [c for c in num if _TAXON_LIKE.search(str(c).strip())]
        if num and len(taxonlike) >= 0.8 * len(num) and len(taxonlike) < len(num):
            other = [c for c in num if c not in taxonlike]
            raw.warnings.append(
                f"Set aside {len(other)} numeric column(s) whose names do not look like taxa: "
                f"{', '.join(map(str, other[:5]))}. Put metadata in a separate file."
            )
            raw.dropped["non_taxon_columns"] = len(other)
            num = taxonlike
        vals, nna = _to_numeric(df[num])
        vals.index = rows
        vals = vals.T
        vals.index = pd.Index([str(c).strip() for c in vals.index], name="label")
        vals.columns = [str(c) for c in vals.columns]
        raw.orientation = orient
    else:
        taxcol = next((c for c in df.columns[1:] if _TAXID_COL.match(str(c).strip())), None)
        num = [c for c in data_cols if _numeric_fraction(df[c]) >= 0.5]
        nonnum = [c for c in data_cols if c not in num]
        if nonnum:
            raw.notes.append(
                f"Ignored {len(nonnum)} non-numeric column(s): {', '.join(map(str, nonnum[:5]))}."
            )
            raw.dropped["non_numeric_columns"] = len(nonnum)
        vals, nna = _to_numeric(df[num])
        vals.index = pd.Index(rows, name="label")
        vals.columns = [str(c).strip() for c in num]
        if taxcol is not None:
            raw.taxid = dict(zip(rows, df[taxcol].astype(str).str.strip(), strict=True))
        ncol = _col_lookup(df, ("scientific_name", "name", "taxon_name"))
        if ncol is not None and ncol != df.columns[0]:
            raw.names = dict(zip(rows, df[ncol].astype(str).str.strip(), strict=True))
    raw.filled = nna
    raw.values = _dedupe_index(vals, raw)
    return raw


def _orientation(row_labels: pd.Series, col_labels: pd.Series, meta_ids: set[str] | None) -> str:
    if meta_ids:
        keys = {_id_key(x) for x in meta_ids}
        r = (
            float(row_labels.map(lambda x: x in meta_ids or _id_key(x) in keys).mean())
            if len(row_labels)
            else 0
        )
        c = (
            float(col_labels.map(lambda x: x in meta_ids or _id_key(x) in keys).mean())
            if len(col_labels)
            else 0
        )
        if r > c and r > 0:
            return "samples_x_features"
        if c > 0:
            return "features_x_samples"
    sr, sc = _taxon_score(row_labels), _taxon_score(col_labels)
    if sc > sr + 0.2:
        return "samples_x_features"
    if sr > sc + 0.2:
        return "features_x_samples"
    if row_labels.str.fullmatch(r"\d+").mean() > 0.9:  # NCBI taxids as row names
        return "features_x_samples"
    if col_labels.str.fullmatch(r"\d+").mean() > 0.9:
        return "samples_x_features"
    return "features_x_samples"


# ======================================================== leaf selection & annotation
@dataclass
class _Processed:
    features: pd.DataFrame
    kept: pd.DataFrame  # features x samples (raw scale), aligned with features
    unclassified: pd.Series  # per sample (raw scale)
    excluded: pd.Series  # per sample (raw scale), eukaryotes / viruses
    leaf_rank: str
    scheme: str
    eukaryote_features: list[str]


def _is_unclassified(label: str) -> bool:
    s = label.strip()
    return s.lower() in _UNCLASSIFIED or s == "UNCLASSIFIED"


def _scheme(labels: pd.Series) -> str:
    lab = labels.astype(str).str.strip()
    lab = lab[~lab.map(_is_unclassified)]
    if lab.empty:
        return "names"
    if float(lab.str.contains(r"_mOTU_v\d", regex=True).mean()) > 0.5:
        return "motus"
    if float(lab.str.contains(r"(?:^|[|;])\s*d__", regex=True).mean()) > 0.5:
        return "gtdb"
    if float(lab.str.contains(r"(?:^|\|)[kpcofgst]__", regex=True).mean()) > 0.5:
        return "metaphlan"
    if float(lab.str.fullmatch(r"\d+").mean()) > 0.9:
        return "taxid"
    return "names"


def _process(raw: _Raw) -> _Processed:
    vals = raw.values
    labels = pd.Series(vals.index.astype(str), index=vals.index)
    scheme = raw.scheme or _scheme(labels)
    unc_mask = labels.map(_is_unclassified).to_numpy()
    unclassified = vals[unc_mask].sum(axis=0)
    if raw.unclassified is not None:
        unclassified = unclassified.add(
            raw.unclassified.reindex(vals.columns).fillna(0.0), fill_value=0.0
        )
    if unc_mask.any():
        raw.dropped["unclassified_rows"] = raw.dropped.get("unclassified_rows", 0) + int(
            unc_mask.sum()
        )
    rest = vals[~unc_mask]
    rlab = labels[~unc_mask]
    if scheme == "metaphlan":
        proc = _process_metaphlan(rest, rlab, raw)
    elif scheme == "gtdb":
        proc = _process_gtdb(rest, rlab, raw)
    elif scheme == "motus":
        proc = _process_motus(rest, rlab, raw)
    elif scheme == "taxid":
        proc = _process_taxid(rest, rlab, raw)
    else:
        proc = _process_names(rest, rlab, raw)
    proc.unclassified = unclassified.reindex(vals.columns).fillna(0.0)
    proc.scheme = scheme
    return proc


def _ancestor_rows(tokens: list[tuple[str, ...]]) -> np.ndarray:
    """True for rows whose lineage is a strict prefix of another row's lineage."""
    prefixes: set[tuple[str, ...]] = set()
    for t in tokens:
        for k in range(1, len(t)):
            prefixes.add(t[:k])
    return np.array([t in prefixes for t in tokens], dtype=bool)


def _rank_of(token: str) -> str:
    return (
        {
            "k": "domain",
            "d": "domain",
            "p": "phylum",
            "c": "class",
            "o": "order",
            "f": "family",
            "g": "genus",
            "s": "species",
            "t": "strain",
        }.get(token[:1], "unknown")
        if token[1:3] == "__"
        else "unknown"
    )


def _clean_mpa_name(tok: str) -> str:
    """'s__Bacteroides_dorei' -> 'Bacteroides dorei'; '' for unnamed (GGB/SGB) or *_unclassified."""
    if len(tok) < 4 or tok[1:3] != "__":
        return ""
    name = tok[3:]
    if re.search(r"(?:^|_)(?:GGB|SGB|EGB|GFB|FGB|OFGB|CFGB|PFGB)\d+", name) or name.endswith(
        "_unclassified"
    ):
        return ""
    return name.replace("_", " ").strip()


def _taxid_at(path: str, idx: int) -> str:
    parts = str(path).split("|")
    if len(parts) > idx:
        return normalize_taxid(parts[idx])
    return ""


def _process_metaphlan(vals: pd.DataFrame, labels: pd.Series, raw: _Raw) -> _Processed:
    parts = labels.str.split("|")
    last = parts.str[-1].str.strip()
    first = parts.str[0].str.strip()
    nonbact = (first.isin(_NONBACTERIAL) | last.str.startswith("t__EGB")).to_numpy()
    if last.str.startswith("t__SGB").any():
        leaf = last.str.startswith("t__").to_numpy()
        leaf_rank = "SGB"
    elif last.str.startswith("s__").any():
        leaf = (last.str.startswith("s__") & ~labels.str.contains("|t__", regex=False)).to_numpy()
        leaf_rank = "species"
    else:
        toks = [tuple(p) for p in parts]
        leaf = ~_ancestor_rows(toks)
        ranks = pd.Series([_rank_of(t[-1]) for t, keep in zip(toks, leaf, strict=True) if keep])
        leaf_rank = ranks.mode().iloc[0] if len(ranks) else "unknown"
    n_higher = int((~leaf).sum())
    if n_higher:
        raw.dropped["higher_rank_rows"] = n_higher
        raw.notes.append(
            f"Used the {leaf_rank} rows (the most detailed level). {n_higher} rows for higher "
            "ranks were skipped because they are sums of those rows; counting them would "
            "count the same reads twice."
        )
    euk = leaf & nonbact
    keep = leaf & ~nonbact
    eukaryote_features = labels[euk].tolist()
    excluded = vals[euk].sum(axis=0)
    if euk.any():
        raw.dropped["eukaryote_or_virus_rows"] = int(euk.sum())
        raw.notes.append(
            f"Set aside {int(euk.sum())} eukaryotic/viral profile(s) (e.g. "
            f"{_short(eukaryote_features[0])}); MicroFlow's tree covers bacteria and archaea only. "
            "Their share is kept per sample in 'eukaryote_fraction'."
        )
    kl = labels[keep]
    kparts = parts[keep]
    klast = last[keep]
    fid = klast.copy()
    if fid.duplicated().any():
        fid = kl.copy()
    feats = pd.DataFrame({"feature_id": fid.to_numpy(), "clade_name": kl.to_numpy()})
    feats["domain"] = kparts.str[0].str[3:].to_numpy()

    def tok(pfx):
        return kparts.map(lambda p, pfx=pfx: next((t for t in p if t.startswith(pfx)), ""))

    feats["ncbi_name"] = tok("s__").map(_clean_mpa_name).to_numpy()
    feats["ncbi_genus"] = tok("g__").map(_clean_mpa_name).to_numpy()
    if raw.taxid:
        feats["ncbi_taxid"] = [_taxid_at(raw.taxid.get(lb, ""), 6) for lb in kl]
    if leaf_rank == "SGB":
        feats["sgb"] = klast.str.extract(r"(SGB\d+(?:_group)?)")[0].fillna("").to_numpy()
    kept = vals[keep]
    kept.index = pd.Index(feats["feature_id"].to_numpy(), name="feature_id")
    return _Processed(
        feats, kept, pd.Series(dtype=float), excluded, leaf_rank, "metaphlan", eukaryote_features
    )


def _short(label: str) -> str:
    return label.split("|")[-1] if "|" in label else label


def _process_gtdb(vals: pd.DataFrame, labels: pd.Series, raw: _Raw) -> _Processed:
    toks = [tuple(t.strip() for t in re.split(r"[;|]", s) if t.strip()) for s in labels]
    anc = _ancestor_rows(toks)
    keep = np.ones(len(toks), dtype=bool)
    leaf_rank = "species"
    if anc.any():
        # hierarchical (cumulative) tables: an ancestor row equals the sum of the leaves below it
        leaves = ~anc
        arr = vals.to_numpy(dtype=float)
        n_cum, n_anc = 0, int(anc.sum())
        for i in np.flatnonzero(anc):
            t = toks[i]
            below = [j for j in np.flatnonzero(leaves) if toks[j][: len(t)] == t]
            s = arr[below].sum(axis=0)
            if np.allclose(arr[i], s, rtol=0.02, atol=1e-9 * max(1.0, float(arr[i].max()))):
                n_cum += 1
        if n_cum >= 0.8 * n_anc:
            keep = leaves
            raw.dropped["higher_rank_rows"] = n_anc
            raw.notes.append(
                f"Used the most detailed rows; {n_anc} higher-rank rows were skipped because they "
                "are sums of the rows below them."
            )
        else:
            raw.notes.append(
                f"{n_anc} rows name a higher rank (e.g. a genus) next to rows below it; they were "
                "kept as reads that could not be assigned further down."
            )
    kept_toks = [t for t, k in zip(toks, keep, strict=True) if k]
    ranks = pd.Series([_rank_of(t[-1]) for t in kept_toks if t])
    if len(ranks):
        leaf_rank = ranks.mode().iloc[0]

    def lineage(t):
        return ";".join(x for x in t if x[:1] in "dpcofgs" and x[1:3] == "__")

    kl = labels[keep]
    feats = pd.DataFrame(
        {"feature_id": kl.to_numpy(), "gtdb_lineage": [lineage(t) for t in kept_toks]}
    )
    kept = vals[keep]
    kept.index = pd.Index(feats["feature_id"].to_numpy(), name="feature_id")
    return _Processed(
        feats,
        kept,
        pd.Series(dtype=float),
        pd.Series(0.0, index=vals.columns),
        leaf_rank,
        "gtdb",
        [],
    )


def _species_fields(name: str) -> tuple[str, str, str]:
    """(rank, ncbi_name, ncbi_genus) from a plain or 'rank:Name' label."""
    s = name.strip()
    m = _RANK_PREFIX_RE.match(s)
    rank = "species"
    if m:
        rank, s = m.group(1).lower(), m.group(2).strip()
    elif re.match(r"^s__", s):
        s = s[3:]
    elif re.match(r"^g__", s):
        rank, s = "genus", s[3:]
    if " " not in s:
        s = s.replace("_", " ")
    if rank in ("species", "strain"):
        return rank, s, genus_from_name(s)
    if rank == "genus":
        return rank, "", s
    return rank, "", ""


def _process_names(vals: pd.DataFrame, labels: pd.Series, raw: _Raw) -> _Processed:
    fields = [_species_fields(s) for s in labels]
    feats = pd.DataFrame(
        {
            "feature_id": labels.to_numpy(),
            "ncbi_name": [f[1] for f in fields],
            "ncbi_genus": [f[2] for f in fields],
        }
    )
    if raw.names:
        nm = [raw.names.get(lb, "") for lb in labels]
        feats["ncbi_name"] = [a or b for a, b in zip(nm, feats["ncbi_name"], strict=True)]
    if raw.taxid:
        feats["ncbi_taxid"] = [normalize_taxid(raw.taxid.get(lb, "")) for lb in labels]
    ranks = pd.Series([f[0] for f in fields])
    higher = ranks[~ranks.isin(["species", "strain", "genus"])]
    if len(higher):
        raw.warnings.append(
            f"{len(higher)} row(s) name a rank above genus (e.g. {labels.iloc[int(higher.index[0])]}); "
            "they cannot be matched to the GTDB tree from their name and will count as unplaced."
        )
    n_genus = int((ranks == "genus").sum())
    if n_genus:
        raw.notes.append(
            f"{n_genus} row(s) are genus-level (reads not assigned to a species); they are placed at "
            "the genus."
        )
    kept = vals.copy()
    kept.index = pd.Index(feats["feature_id"].to_numpy(), name="feature_id")
    leaf_rank = ranks.mode().iloc[0] if len(ranks) else "species"
    return _Processed(
        feats,
        kept,
        pd.Series(dtype=float),
        pd.Series(0.0, index=vals.columns),
        leaf_rank,
        "names",
        [],
    )


def _process_taxid(vals: pd.DataFrame, labels: pd.Series, raw: _Raw) -> _Processed:
    feats = pd.DataFrame(
        {"feature_id": labels.to_numpy(), "ncbi_taxid": labels.map(normalize_taxid).to_numpy()}
    )
    if raw.names:
        nm = [raw.names.get(lb, "") for lb in labels]
        feats["ncbi_name"] = nm
        feats["ncbi_genus"] = [genus_from_name(n) for n in nm]
    kept = vals.copy()
    kept.index = pd.Index(feats["feature_id"].to_numpy(), name="feature_id")
    return _Processed(
        feats,
        kept,
        pd.Series(dtype=float),
        pd.Series(0.0, index=vals.columns),
        "species",
        "taxid",
        [],
    )


def _process_motus(vals: pd.DataFrame, labels: pd.Series, raw: _Raw) -> _Processed:
    names, ids = [], []
    for s in labels:
        m = _MOTU_RE.match(s)
        if m:
            names.append(m.group(1).strip())
            ids.append(m.group(2))
        elif "|" in s and "_mOTU_v" in s:
            parts = s.split("|")
            ids.append(parts[-1].strip())
            sp = next((p for p in parts if p.startswith("s__")), "")
            names.append(sp[3:].replace("_", " ") if sp else "")
        else:
            names.append(s)
            ids.append(s)
    fid = pd.Series(ids)
    if fid.duplicated().any():
        fid = labels.reset_index(drop=True)
    feats = pd.DataFrame(
        {
            "feature_id": fid.to_numpy(),
            "motus_id": ids,
            "ncbi_name": names,
            "ncbi_genus": [genus_from_name(n) if " " in n else "" for n in names],
        }
    )
    if raw.taxid:
        feats["ncbi_taxid"] = [normalize_taxid(raw.taxid.get(lb, "")) for lb in labels]
    kept = vals.copy()
    kept.index = pd.Index(feats["feature_id"].to_numpy(), name="feature_id")
    return _Processed(
        feats,
        kept,
        pd.Series(dtype=float),
        pd.Series(0.0, index=vals.columns),
        "species (mOTU)",
        "motus",
        [],
    )


# ============================================================================ scale
def _detect_scale(table: np.ndarray) -> tuple[str, float, float]:
    """('percent'|'fraction'|'counts', max value, median sample total) of a features x samples table."""
    if table.size == 0:
        return "fraction", 0.0, 0.0
    mx = float(np.max(table))
    sums = table.sum(axis=0)
    med = float(np.median(sums)) if sums.size else 0.0
    integral = bool(np.all(np.abs(table - np.round(table)) < 1e-9))
    if integral and (mx > 100 or med > 100.5):
        return "counts", mx, med
    if mx <= 1.0 + 1e-6:
        return "fraction", mx, med
    if mx <= 100.0 + 1e-6 and med <= 100.5:
        return "percent", mx, med
    return "counts", mx, med


# ========================================================================= metadata
def _id_key(s: object) -> str:
    k = str(s).strip()
    for suf in (".gz", ".txt", ".tsv", ".csv"):
        k = k.removesuffix(suf)
    prev = None
    while prev != k:
        prev = k
        k = _ID_SUFFIXES.sub("", k)
    return k.lower()


def _read_meta_table(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(typed table, string table) of a metadata file (CSV / TSV / XLSX; QIIME-style '#' headers ok)."""
    suffix = path.suffix.lower()
    if suffix in _EXCEL_SUFFIXES:
        try:
            typed = pd.read_excel(path, sheet_name=0)
            strs = pd.read_excel(path, sheet_name=0, dtype=str).fillna("")
        except ImportError as e:
            raise ProfileReadError(
                "Reading Excel metadata needs the 'openpyxl' package.",
                "Install it with: pip install 'microflow[excel]' (or save as CSV).",
            ) from e
    else:
        lines = _head_lines(path, 50)
        if not lines:
            raise ProfileReadError(f"The metadata file {path.name} is empty.", "Check the file.")
        sep = _sniff_sep(path, [ln.lstrip("#") for ln in lines])
        kw = dict(sep=sep, engine="python" if sep == r"\s+" else "c")
        try:
            typed = pd.read_csv(path, **kw)
            strs = pd.read_csv(path, dtype=str, keep_default_na=False, **kw)
        except Exception as e:
            raise ProfileReadError(
                f"Could not read the metadata file {path.name} ({e}).",
                "Save it as a CSV or tab-separated table with one header row.",
            ) from e
    for df in (typed, strs):
        df.columns = [str(c).strip().lstrip("#").strip() for c in df.columns]
    if len(strs) and strs.iloc[:, 0].astype(str).str.startswith("#q2:").any():
        bad = strs.iloc[:, 0].astype(str).str.startswith("#q2:").to_numpy()
        strs, typed = strs[~bad].reset_index(drop=True), typed[~bad].reset_index(drop=True)
        typed = typed.apply(_maybe_numeric)
    strs = strs.apply(lambda s: s.astype(str).str.strip())
    return typed, strs


def _maybe_numeric(s: pd.Series) -> pd.Series:
    """Numeric version of a column when every non-empty value is a number, else unchanged."""
    if pd.api.types.is_numeric_dtype(s):
        return s
    conv = pd.to_numeric(s.replace("", np.nan), errors="coerce")
    nonempty = s.notna() & (s.astype(str).str.strip() != "")
    return conv if bool(conv[nonempty].notna().all()) else s


def read_metadata(path: str | Path) -> pd.DataFrame:
    """Read a metadata table as is (typed columns)."""
    return _read_meta_table(Path(path))[0]


def _attach_metadata(
    sample_ids: list[str], metadata_path: str | Path | None, sample_column: str | None, source: dict
) -> tuple[pd.DataFrame, list[str]]:
    """Sample table indexed by (possibly renamed) sample ids; returns (samples, final ids)."""
    warnings = source.setdefault("warnings", [])
    if metadata_path is None:
        return pd.DataFrame(index=pd.Index(sample_ids, name="sample_id")), sample_ids
    path = Path(metadata_path)
    if not path.exists():
        raise ProfileReadError(f"Metadata file not found: {path}", "Check the path and file name.")
    typed, strs = _read_meta_table(path)
    pids = list(sample_ids)
    pset = set(pids)
    if sample_column is not None:
        if sample_column not in strs.columns:
            import difflib

            close = difflib.get_close_matches(sample_column, list(strs.columns), n=3)
            raise ProfileReadError(
                f"The metadata has no column named '{sample_column}'.",
                f"Available columns include: {', '.join(map(str, strs.columns[:12]))}"
                + (f". Did you mean {', '.join(close)}?" if close else "."),
            )
        best, mode = sample_column, "exact"
    else:
        exact = {c: len(set(strs[c]) & pset) / max(len(pset), 1) for c in strs.columns}
        best = max(exact, key=exact.get) if exact else None
        mode = "exact"
        if best is None or exact[best] < 0.5:
            pkeys = {_id_key(p) for p in pids}
            fuzzy = {
                c: len({_id_key(v) for v in strs[c]} & pkeys) / max(len(pkeys), 1)
                for c in strs.columns
            }
            fb = max(fuzzy, key=fuzzy.get) if fuzzy else None
            if fb is not None and fuzzy[fb] > (exact[best] if best is not None else 0):
                best, mode = fb, "normalised"
        score = (exact.get(best, 0) if mode == "exact" else 1) if best is not None else 0
        if best is None or score == 0:
            ex = ", ".join(pids[:3])
            raise ProfileReadError(
                f"None of the {len(pids)} sample names in the profile table (e.g. {ex}) appear in any column of "
                f"the metadata file {path.name} (columns: {', '.join(map(str, strs.columns[:10]))}).",
                "Make sure one metadata column holds exactly the sample names used in the profile table, "
                "or name that column with --sample-column.",
            )
    col = strs[best]
    dup = col.duplicated() & (col != "")
    if dup.any():
        warnings.append(
            f"{int(dup.sum())} sample name(s) appear more than once in the metadata column "
            f"'{best}'; the first row was used for each."
        )
    keep_rows = ~dup.to_numpy() & (col != "").to_numpy()
    meta = typed.loc[keep_rows].copy()
    meta.index = pd.Index(col[keep_rows].to_numpy(), name="sample_id")
    meta = meta.drop(columns=[best])
    # profile names without an exact match are matched ignoring case and file-name endings
    key_to_meta: dict[str, str] = {}
    ambiguous = set()
    for v in meta.index:
        k = _id_key(v)
        if k in key_to_meta:
            ambiguous.add(k)
        key_to_meta[k] = v
    mset = set(meta.index)
    final_ids = []
    renamed: list[tuple[str, str]] = []
    for p in pids:
        k = _id_key(p)
        if p not in mset and k in key_to_meta and k not in ambiguous:
            final_ids.append(key_to_meta[k])
            renamed.append((p, key_to_meta[k]))
        else:
            final_ids.append(p)
    if renamed:
        source.setdefault("notes", []).append(
            f"Matched {len(renamed)} sample name(s) to the metadata after ignoring case and file-name endings "
            f"such as '_profile' (e.g. {renamed[0][0]} -> {renamed[0][1]})."
        )
    missing = [p for p in final_ids if p not in meta.index]
    extra = [m for m in meta.index if m not in set(final_ids)]
    if missing:
        warnings.append(
            f"{len(missing)} of {len(final_ids)} profiled sample(s) have no row in the metadata (e.g. "
            f"{', '.join(missing[:5])}); they are kept but cannot be assigned to a group."
        )
    if extra:
        warnings.append(
            f"{len(extra)} sample(s) in the metadata have no profile (e.g. {', '.join(map(str, extra[:5]))})"
            " and were ignored."
        )
    samples = meta.reindex(pd.Index(final_ids, name="sample_id"))
    source["metadata"] = {
        "path": str(path),
        "sample_column": best,
        "id_matching": mode,
        "n_matched": len(final_ids) - len(missing),
        "n_missing_metadata": len(missing),
        "n_metadata_only": len(extra),
    }
    return samples, final_ids


# ============================================================================ main
def _resolve_inputs(profile_path: str | Path) -> tuple[list[Path], str]:
    p = Path(profile_path)
    s = str(profile_path)
    if p.is_dir():
        if (p / "manifest.json").exists() and (p / "abundance.parquet").exists():
            return [p], "bundle"
        files = sorted(
            f
            for f in p.iterdir()
            if f.is_file()
            and not f.name.startswith(".")
            and (f.suffix.lower() in _TEXT_SUFFIXES)
            and "readme" not in f.name.lower()
        )
        if not files:
            raise ProfileReadError(
                f"The folder {p} contains no profile files (.txt, .tsv, .csv, .gz).",
                "Put one MetaPhlAn/mOTUs output file per sample into the folder.",
            )
        return files, "directory"
    if any(ch in s for ch in "*?["):
        files = sorted(Path(f) for f in _glob.glob(s) if Path(f).is_file())
        if not files:
            raise ProfileReadError(
                f"No files match the pattern {s}.", "Check the pattern and folder."
            )
        return files, "directory"
    if not p.exists():
        raise ProfileReadError(
            f"Profile file not found: {p}",
            "Check the path and file name (and the folder you run the command from).",
        )
    return [p], "file"


def _load_raw(path: Path, fmt: str, meta_ids: set[str] | None) -> _Raw:
    df, comments = _parse_table(path)
    kind = fmt
    if fmt in ("auto",):
        kind = _classify(df, comments)
    elif fmt in ("metaphlan4", "metaphlan3"):
        kind = "metaphlan"
    elif fmt == "cmd":
        kind = "wide"
    if kind == "gmrepo":
        return _gmrepo_from_table(df, path)
    if kind == "motus":
        return _motus_from_table(df, comments, path)
    if kind == "long":
        return _long_from_table(df, path)
    if kind == "metaphlan":
        return _metaphlan_from_table(df, comments, path)
    if kind == "wide":
        return _wide_from_table(df, path, meta_ids)
    raise ProfileReadError(f"Unknown format '{fmt}'.", f"Use one of: {', '.join(FORMATS)}.")


def _combine(raws: list[_Raw]) -> _Raw:
    if len(raws) == 1:
        return raws[0]
    fmts = {r.fmt for r in raws}
    if len(fmts) > 1:
        raise ProfileReadError(
            f"The folder mixes different file types ({', '.join(sorted(fmts))}).",
            "Keep only one kind of profile file (e.g. MetaPhlAn outputs) in the folder.",
        )
    base = raws[0]
    vals = pd.concat([r.values for r in raws], axis=1, join="outer").fillna(0.0)
    out = _Raw(
        values=vals,
        fmt=base.fmt,
        layout="directory",
        orientation=base.orientation,
        files=[f for r in raws for f in r.files],
        expected_scale=base.expected_scale,
        scheme=base.scheme,
    )
    dbs = sorted({r.database for r in raws if r.database})
    out.database = dbs[0] if len(dbs) == 1 else ";".join(dbs)
    if len(dbs) > 1:
        out.warnings.append(
            f"The files come from different MetaPhlAn databases ({', '.join(dbs)}); results mix "
            "database versions."
        )
    out.profiler = base.profiler
    for r in raws:
        out.taxid.update(r.taxid)
        out.names.update(r.names)
        out.notes.extend(n for n in r.notes if n not in out.notes)
        out.warnings.extend(w for w in r.warnings if w not in out.warnings)
        for k, v in r.dropped.items():
            out.dropped[k] = out.dropped.get(k, 0) + v
        out.filled += r.filled
    if any(r.unclassified is not None for r in raws):
        out.unclassified = pd.concat([r.unclassified for r in raws if r.unclassified is not None])
    dup = vals.columns[vals.columns.duplicated()].tolist()
    if dup:
        out.warnings.append(
            f"{len(dup)} sample name(s) occur in more than one file (e.g. {dup[0]})."
        )
    return out


def _finish_format(raw: _Raw, proc: _Processed, fmt_req: str) -> tuple[str, str]:
    """Final (format, profiler) labels."""
    fmt, profiler = raw.fmt, raw.profiler
    if fmt == "metaphlan" or (fmt in ("long", "wide") and proc.scheme == "metaphlan"):
        db = raw.database
        v4 = "CHOCOPhlAnSGB" in db or proc.leaf_rank == "SGB"
        if fmt == "metaphlan" or fmt_req.startswith("metaphlan"):
            fmt = "metaphlan4" if v4 else "metaphlan3"
        profiler = "MetaPhlAn 4" if v4 else ("MetaPhlAn 2" if "v20" in db else "MetaPhlAn 3")
        if raw.fmt == "metaphlan" and not db and not v4:
            profiler = "MetaPhlAn 3 / curatedMetagenomicData"
    if fmt == "wide" and (
        fmt_req == "cmd"
        or (
            proc.scheme == "names"
            and proc.features["feature_id"].astype(str).str.match(r"^(species|genus):").mean() > 0.5
        )
    ):
        fmt, profiler = "cmd", "MetaPhlAn 3 via curatedMetagenomicData"
    if fmt == "wide" and proc.scheme == "gtdb":
        profiler = profiler or "GTDB-based profiler"
    return fmt, profiler


def read_any(
    profile_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    fmt: str = "auto",
    sample_column: str | None = None,
) -> ProfileSet:
    """Read any supported profile table (+ optional metadata) into a ProfileSet.

    profile_path: file, folder of single-sample files, glob pattern, or bundle folder.
    metadata_path: CSV / TSV / XLSX with one row per sample; the sample-id column is
        detected as the column whose values best match the profile's sample names
        (or given as ``sample_column``).
    fmt: 'auto' or one of :data:`FORMATS`.
    """
    if fmt not in FORMATS:
        raise ProfileReadError(f"Unknown format '{fmt}'.", f"Use one of: {', '.join(FORMATS)}.")
    files, how = _resolve_inputs(profile_path)
    if how == "bundle" or fmt == "bundle":
        from microflow.io.bundle import read_bundle

        prof = read_bundle(files[0])
        if metadata_path is not None:
            src = dict(prof.source)
            samples, ids = _attach_metadata(
                list(prof.samples.index.astype(str)), metadata_path, sample_column, src
            )
            extra = prof.samples[
                [c for c in ("unclassified_fraction", "eukaryote_fraction") if c in prof.samples]
            ]
            for c in extra.columns:
                samples[c] = extra[c].to_numpy()
            prof = ProfileSet(samples, prof.features, prof.X, src)
        return prof
    meta_ids: set[str] | None = None
    if metadata_path is not None and Path(metadata_path).exists():
        try:
            _, strs = _read_meta_table(Path(metadata_path))
            meta_ids = set(strs.to_numpy().ravel().tolist()) - {""}
        except ProfileReadError:
            meta_ids = None
    raws = []
    skipped = []
    for f in files:
        try:
            raws.append(_load_raw(f, fmt, meta_ids))
        except ProfileReadError:
            if how != "directory":
                raise
            skipped.append(f.name)
    if not raws:
        raise ProfileReadError(
            f"None of the files in {profile_path} could be read as profiles.",
            "Check that the folder holds MetaPhlAn or mOTUs output files.",
        )
    raw = _combine(raws)
    if skipped:
        raw.warnings.append(
            f"Skipped {len(skipped)} file(s) that are not profiles: {', '.join(skipped[:5])}."
        )
    if raw.values.shape[1] == 0:
        raise ProfileReadError(
            "The table has no sample columns with numbers.",
            "Check that each sample is a column (or row) of numeric abundances.",
        )
    if raw.values.shape[0] == 0:
        raise ProfileReadError(
            "The table has no taxon rows.", "Check that the file contains abundance rows."
        )
    arr = raw.values.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ProfileReadError(
            "The table contains infinite values.",
            "Replace them by numbers; abundances must be finite.",
        )
    if np.any(arr < 0):
        r, c = np.argwhere(arr < 0)[0]
        raise ProfileReadError(
            f"The table contains negative numbers (e.g. sample {raw.values.columns[c]}, "
            f"taxon {_short(str(raw.values.index[r]))}: {arr[r, c]:.4g}). Abundances cannot be negative.",
            "Use the profiler's raw output, not a transformed (log, CLR, z-score) table.",
        )
    proc = _process(raw)
    # ------------------------------------------------------------------ scale
    kept = proc.kept.to_numpy(dtype=float)
    unc = proc.unclassified.reindex(raw.values.columns).fillna(0.0).to_numpy(dtype=float)
    exc = (
        proc.excluded.reindex(raw.values.columns).fillna(0.0).to_numpy(dtype=float)
        if len(proc.excluded)
        else np.zeros(kept.shape[1])
    )
    full = np.vstack([kept, unc[None, :], exc[None, :]])
    scale, mx, med = _detect_scale(full)
    if scale == "counts":
        total = full.sum(axis=0)
        denom = np.where(total > 0, total, 1.0)
    elif scale == "percent":
        denom = np.full(kept.shape[1], 100.0)
    else:
        denom = np.ones(kept.shape[1])
    X = (kept / denom).T
    unc_frac = unc / denom
    exc_frac = exc / denom
    fmt_final, profiler = _finish_format(raw, proc, fmt)
    expected = raw.expected_scale or ("percent" if fmt_final.startswith("metaphlan") else "")
    inferred = scale != expected
    notes = list(raw.notes)
    if scale == "percent":
        notes.append(f"Values are percentages (largest {mx:.3g}); they were divided by 100.")
    elif scale == "counts":
        notes.append(
            f"Values look like read counts (largest {mx:.4g}); each sample was divided by its total so "
            "that it sums to 1."
        )
    else:
        notes.append("Values are already fractions between 0 and 1.")
    if raw.filled:
        notes.append(f"{raw.filled} empty or 'NA' cell(s) were read as 0 (taxon not detected).")
    source: dict = {
        "path": str(profile_path),
        "files": raw.files,
        "format": fmt_final,
        "profiler": profiler,
        "database": raw.database,
        "layout": raw.layout,
        "orientation": raw.orientation,
        "feature_naming": proc.scheme,
        "leaf_rank": proc.leaf_rank,
        "value_scale": scale,
        "scale_inferred": bool(inferred),
        "raw_max_value": mx,
        "raw_sample_sum_median": med,
        "dropped": dict(raw.dropped),
        "eukaryote_features": proc.eukaryote_features,
        "filled_missing_values": int(raw.filled),
        "notes": notes,
        "warnings": list(raw.warnings),
    }
    sample_ids = [str(c) for c in raw.values.columns]
    samples, final_ids = _attach_metadata(sample_ids, metadata_path, sample_column, source)
    has_unc = bool(raw.dropped.get("unclassified_rows")) or raw.unclassified is not None
    if has_unc:
        if "unclassified_fraction" in samples.columns:
            source["warnings"].append(
                "The metadata already has a column 'unclassified_fraction'; it was replaced "
                "by the value from the profile table."
            )
        samples["unclassified_fraction"] = unc_frac
        source["unclassified_fraction_median"] = float(np.median(unc_frac))
    if proc.eukaryote_features:
        samples["eukaryote_fraction"] = exc_frac
    feats = proc.features.reset_index(drop=True)
    for c in feats.columns:
        if c != "feature_id":
            feats[c] = feats[c].fillna("").astype(str)
    feats["feature_id"] = feats["feature_id"].astype(str)
    source["n_samples"], source["n_features"] = len(final_ids), len(feats)
    return ProfileSet(samples, feats, np.ascontiguousarray(X, dtype=float), source)
