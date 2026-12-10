"""Shared helpers for reports, figures and tool outputs: number formatting, plain-language
direction words, contrast context and run loading.

Formatting rules (used everywhere so that the HTML report, the Markdown summary, the MCP
tools and the Analyst guardrails agree):

* missing / non-finite values render as ``"n/a"`` (never ``"nan"``);
* flows are differences in *relative* abundance (fractions of the placed community), shown
  as percentage points (``pp``): flow 0.154 -> ``+15.4 pp``;
* p- and q-values keep two significant digits; values below 0.0001 use ``3.4e-6`` notation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microflow.results import RunResult, slug

RANKS = ("domain", "phylum", "class", "order", "family", "genus", "species")
RANK_PREFIX = {
    "d": "domain",
    "p": "phylum",
    "c": "class",
    "o": "order",
    "f": "family",
    "g": "genus",
    "s": "species",
}
DEPTH_ORDER = ("root", "domain", "phylum", "class", "order", "family", "genus", "species")
# words for the depth profile: label r = deepest rank shared by every member of the branch
DEPTH_WORDS = {
    "root": "branches spanning more than one domain",
    "domain": "branches within one domain that span several phyla",
    "phylum": "branches within one phylum that span several classes",
    "class": "branches within one class that span several orders",
    "order": "branches within one order that span several families",
    "family": "branches within one family that span several genera",
    "genus": "branches within one genus that span several species",
    "species": "branches within a single species (mostly individual taxa)",
}
DEPTH_TICKS = {
    "root": "across\ndomains",
    "domain": "within\ndomain",
    "phylum": "within\nphylum",
    "class": "within\nclass",
    "order": "within\norder",
    "family": "within\nfamily",
    "genus": "within\ngenus",
    "species": "within\nspecies",
}

# colour-blind-safe diverging pair (ColorBrewer RdBu ends) + neutral grey
COLOR_UP = "#b2182b"
COLOR_DOWN = "#2166ac"
COLOR_NS = "#c4c4c4"
NA = "n/a"


# ------------------------------------------------------------------ numbers
def is_num(x: Any) -> bool:
    try:
        return x is not None and not isinstance(x, bool) and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _sci(x: float, sig: int = 2) -> str:
    m, e = f"{x:.{sig - 1}e}".split("e")
    return f"{m}e{int(e)}"


def fmt_p(p: Any) -> str:
    """p- or q-value with two significant digits (``0.005``, ``0.12``, ``0.0001``, ``3.4e-6``)."""
    if not is_num(p):
        return NA
    p = float(p)
    if p <= 0:
        return "0"
    if p >= 1e-4:
        s = f"{p:.2g}"
        return _sci(p) if "e" in s else s
    return _sci(p)


def fmt_num(x: Any, sig: int = 3) -> str:
    if not is_num(x):
        return NA
    x = float(x)
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e6:
        d = max(0, sig - 1 - int(math.floor(math.log10(abs(x)))))
        return f"{x:.{d}f}"
    return _sci(x, sig)


def fmt_int(n: Any) -> str:
    if not is_num(n):
        return NA
    return f"{int(round(float(n))):,}"


def fmt_share(x: Any) -> str:
    """Fraction in [0, 1] as a percentage (``0.77 -> 77%``, ``0.004 -> 0.4%``)."""
    if not is_num(x):
        return NA
    v = 100.0 * float(x)
    if v == 0:
        return "0%"
    if abs(v) >= 1:
        return f"{v:.0f}%"
    if abs(v) >= 0.1:
        return f"{v:.1f}%"
    return f"{v:.2g}%"  # small abundances keep two significant digits (0.0012%)


def pp_value(x: Any) -> float | None:
    return 100.0 * float(x) if is_num(x) else None


def fmt_pp(x: Any, *, unit: str = " pp", signed: bool = True) -> str:
    """Relative-abundance difference (fraction) in percentage points."""
    if not is_num(x):
        return NA
    v = 100.0 * float(x)
    a = abs(v)
    if a == 0:
        body = "0"
    elif a >= 10:
        body = f"{a:.1f}"
    elif a >= 1:
        body = f"{a:.2f}"
    elif a >= 0.001:
        body = fmt_num(a, 2)
    else:
        body = _sci(a)
    sign = ("+" if v > 0 else "−" if v < 0 else "") if signed else ("−" if v < 0 else "")
    return f"{sign}{body}{unit}"


# ------------------------------------------------------------------ taxa
def strip_rank(name: str) -> str:
    s = str(name)
    if len(s) > 3 and s[1:3] == "__":
        return s[3:]
    return s


def rank_of(name: str) -> str | None:
    s = str(name)
    if len(s) > 3 and s[1:3] == "__":
        return RANK_PREFIX.get(s[0])
    return None


def clade_display(label: Any) -> str:
    """Readable clade label: ``g__Blautia`` -> ``Blautia (genus)``; ``~f__X [12 tips]`` ->
    ``part of X (family; 12 tips)``."""
    if label is None or (isinstance(label, float) and not math.isfinite(label)):
        return "unnamed clade"
    s = str(label).strip()
    if not s:
        return "unnamed clade"
    if s == "(cross-domain)":
        return "cross-domain clade"
    if s.startswith("~"):
        body, _, rest = s[1:].partition(" [")
        n = rest.rstrip("]").replace(" tips", "").strip()
        rk = rank_of(body)
        inner = f"{rk}; {n} tips" if rk else f"{n} tips"
        return f"part of {strip_rank(body)} ({inner})"
    rk = rank_of(s)
    return f"{strip_rank(s)} ({rk})" if rk else s


# ------------------------------------------------------------------ contrasts
@dataclass
class ContrastContext:
    """Everything needed to word a contrast in plain language."""

    name: str
    slug: str
    kind: str = "binary"
    variable: str = ""
    case_values: list[str] = field(default_factory=list)
    control_values: list[str] = field(default_factory=list)
    levels: list[str] = field(default_factory=list)
    stratum: str | None = None
    covariates: list[str] = field(default_factory=list)
    fdr: float = 0.05
    alpha: float = 0.05

    @property
    def up(self) -> str:
        return direction_words(1, self)

    @property
    def down(self) -> str:
        return direction_words(-1, self)

    @property
    def per_unit(self) -> str:
        if self.kind == "continuous":
            return f" per unit of {self.variable}" if self.variable else " per unit"
        if self.kind == "ordinal":
            return " per step up the ordered levels"
        return ""

    @property
    def comparison(self) -> str:
        if self.kind == "continuous":
            return f"along {self.variable}" if self.variable else "along the continuous variable"
        if self.kind == "ordinal":
            return f"across the ordered levels of {self.variable}"
        if self.kind == "paired":
            return "between the two time points"
        return "between cases and controls"

    @property
    def groups_text(self) -> str:
        if self.kind == "binary" and self.case_values:
            return (
                f"cases = {self.variable} in {{{', '.join(self.case_values)}}}; "
                f"controls = {self.variable} in {{{', '.join(self.control_values)}}}"
            )
        if self.kind == "paired" and self.case_values:
            return (
                f"later time point = {', '.join(self.case_values)}; "
                f"earlier time point = {', '.join(self.control_values)}; subject column = {self.stratum}"
            )
        if self.kind == "ordinal" and self.levels:
            return f"{self.variable}: " + " < ".join(self.levels)
        if self.kind == "continuous":
            return f"{self.variable} (continuous)"
        return ""


def direction_words(sign: float, ctx: ContrastContext | None = None) -> str:
    kind = ctx.kind if ctx else "binary"
    var = (ctx.variable if ctx else "") or "the variable"
    hi = "higher" if sign > 0 else "lower"
    if kind == "continuous":
        return f"{hi} with increasing {var}"
    if kind == "ordinal":
        return f"{hi} at higher levels of {var}"
    if kind == "paired":
        return f"{hi} at the later time point"
    return f"{hi} in cases"


def contrast_context(manifest: dict, summary: dict, name: str) -> ContrastContext:
    spec = (manifest or {}).get("spec") or {}
    cs = next((c for c in spec.get("contrasts", []) if c.get("name") == name), {})
    s = (summary or {}).get("contrasts", {}).get(name, {})
    return ContrastContext(
        name=name,
        slug=s.get("slug", slug(name)),
        kind=s.get("kind", cs.get("kind", "binary")),
        variable=cs.get("variable", ""),
        case_values=list(cs.get("case_values", [])),
        control_values=list(cs.get("control_values", [])),
        levels=list(cs.get("levels", [])),
        stratum=cs.get("stratum"),
        covariates=list(s.get("covariates", cs.get("covariates", [])) or []),
        fdr=float(s.get("fdr") or spec.get("fdr") or spec.get("alpha") or 0.05),
        alpha=float(s.get("alpha") or spec.get("alpha") or 0.05),
    )


def as_run(run: RunResult | str | Path) -> RunResult:
    return run if isinstance(run, RunResult) else RunResult.load(run)


def resolve_contrast(run: RunResult, contrast: str) -> str:
    """Map a contrast name, slug or case-insensitive name to the stored contrast name."""
    names = run.contrast_names
    if contrast in names:
        return contrast
    low = str(contrast).strip().lower()
    for n in names:
        if n.lower() == low or slug(n) == slug(str(contrast)):
            return n
    raise KeyError(f"unknown contrast {contrast!r}; available: {', '.join(names)}")


# ------------------------------------------------------------------ clade descriptions
def tip_lineage_matrix(tips: pd.DataFrame, tree) -> np.ndarray:
    """(n_tips, 7) lineage strings aligned with ``tree``'s tip order ('' when unknown).

    Matches rows by the ``tip`` column; extra columns (e.g. ``delta::<contrast>``) are ignored.
    """
    cols = [c for c in RANKS if c in tips.columns]
    lin = np.full((tree.n_tips, 7), "", dtype=object)
    if not cols:
        return lin
    vals = tips[cols].astype(object).where(tips[cols].notna(), "").astype(str).to_numpy()
    names = np.array([str(x) for x in tree.tip_names])
    tip_col = tips["tip"].astype(str).to_numpy() if "tip" in tips.columns else None
    if tip_col is not None and tip_col.size == names.size and np.array_equal(tip_col, names):
        rows = np.arange(names.size)
    elif tip_col is not None:
        pos = {n: i for i, n in enumerate(tip_col)}
        rows = np.array([pos.get(n, -1) for n in names])
    else:
        rows = np.arange(names.size) if len(tips) == names.size else np.full(names.size, -1)
    ok = rows >= 0
    for j, c in enumerate(cols):
        lin[ok, RANKS.index(c)] = vals[rows[ok], j]
    lin[(lin == "nan") | (lin == "None")] = ""
    return lin


def describe_clades(tree, lineage: np.ndarray, labels) -> np.ndarray:
    """Readable description per edge (edge k <-> node k+1).

    Partial clades of a high rank (``~d__Bacteria [1477 tips]``) are described by their dominant taxon one rank
    down, counted from the tips: ``Bacteria: mostly Bacteroidota (1,402/1,477 tips)``.
    """
    labels = [str(x) for x in labels]
    out = np.empty(len(labels), dtype=object)
    codes, uniq = {}, {}
    for r in range(1, 6):  # next ranks phylum..genus
        col = np.array([str(x) for x in lineage[:, r]])
        u, inv = np.unique(col, return_inverse=True)
        codes[r] = np.where(col != "", inv, -1)
        uniq[r] = u
    lo, hi = tree.tip_lo, tree.tip_hi
    for k, lab in enumerate(labels):
        out[k] = clade_display(lab)
        if not lab.startswith("~"):
            continue
        base = lab[1:].partition(" [")[0]
        rk = rank_of(base)
        if rk not in ("domain", "phylum", "class", "order", "family"):
            continue
        nxt = RANKS.index(rk) + 1
        v = k + 1
        if v >= tree.n_nodes:
            continue
        sl = codes[nxt][lo[v] : hi[v]]
        sl = sl[sl >= 0]
        if not sl.size:
            continue
        cnt = np.bincount(sl)
        j = int(np.argmax(cnt))
        n_all = int(hi[v] - lo[v])
        out[k] = (
            f"{strip_rank(base)}: mostly {strip_rank(uniq[nxt][j])} ({int(cnt[j]):,}/{n_all:,} tips)"
        )
    return out


def run_clade_descriptions(run: RunResult) -> np.ndarray:
    """:func:`describe_clades` for a saved run (indexed by edge)."""
    from microflow.tree.core import Tree

    tree = Tree.from_newick(run.tree_newick)
    lin = tip_lineage_matrix(run.tips, tree)
    labels = run.flows.sort_values("edge")["clade"].tolist()
    return describe_clades(tree, lin, labels)


def readable(row) -> str:
    """Readable clade of an edge-table row (uses ``clade_readable`` when present)."""
    v = row.get("clade_readable") if hasattr(row, "get") else None
    return str(v) if isinstance(v, str) and v else clade_display(row["clade"])


def with_readable(df: pd.DataFrame | None, desc) -> pd.DataFrame | None:
    """Copy of an edge-indexed table with a ``clade_readable`` column from :func:`describe_clades`."""
    if df is None or desc is None or "edge" not in df:
        return df
    out = df.copy()
    idx = out["edge"].to_numpy()
    out["clade_readable"] = [str(desc[i]) if 0 <= i < len(desc) else None for i in idx]
    return out
