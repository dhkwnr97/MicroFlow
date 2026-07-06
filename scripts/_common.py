"""Shared utilities for raw -> MicroFlow ETL scripts.

These helpers are intentionally small and dependency-light (pandas, tomli_w,
hashlib only) so they can be imported by any of the prepare_*.py scripts
without dragging in the MicroFlow runtime.

Mathematical note on relative_to_pseudocount:
    MicroFlow's OTUTable schema requires non-negative integer counts.
    GMrepo / HMC / MetaPhlAn outputs are floating-point relative abundance.
    Because the CLR transform downstream is scale-invariant
        clr_i(kappa * c) = log(kappa*c_i + delta) - mean(log(kappa*c_j + delta))
                         = clr_i(c) + log(kappa) - log(kappa)   (when delta << kappa*c)
    we may convert relative abundance to integers via
        count = int(round(rel * scale))
    without distorting the CLR result. The scale factor is recorded in
    every manifest.toml so the choice is auditable and reproducible.

Mathematical note on collapse_to_genus:
    Summing relative abundances of species within a genus is the correct
    aggregation for the simplex: if (p_s1, ..., p_sK) sum to the
    genus-level mass p_g, then sum_{k} p_sk = p_g by definition. The
    integer rounding step is applied AFTER aggregation so we don't lose
    precision to repeated rounding.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import tomli_w
except ImportError as exc:  # pragma: no cover - dev env should have it
    raise ImportError(
        "tomli_w not available; install with `uv add --dev tomli-w` or use a "
        "Python >= 3.11 environment that has it."
    ) from exc


__all__ = [
    "PSEUDOCOUNT_SCALE_DEFAULT",
    "SEED_DEFAULT",
    "build_logger",
    "canonical_disease_from_text",
    "collapse_species_to_genus_long",
    "compute_sha256",
    "parse_metaphlan_lineage",
    "parse_taxonomy_string_to_genus",
    "relative_to_pseudocount",
    "stratified_downsample",
    "write_manifest",
]


PSEUDOCOUNT_SCALE_DEFAULT: int = 100_000
"""Default scale factor for relative -> integer pseudo-count conversion.

100k chosen to give 1e-5 quantization granularity for relative abundance,
which is well below typical microbiome detection limits (~1e-4) and comfortably
representable in int64.
"""

SEED_DEFAULT: int = 20_260_514
"""Global seed for any stochastic step (down-sampling, splits).

Documented in CLAUDE.md / paper2_latentflow/CLAUDE.md as the program-wide seed.
"""


def build_logger(name: str) -> logging.Logger:
    """Configure a stderr logger with a consistent ETL-friendly format."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def compute_sha256(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, computed in chunks (chunk_size = 1 MiB)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_to_pseudocount(s: pd.Series, *, scale: int = PSEUDOCOUNT_SCALE_DEFAULT) -> pd.Series:
    """Convert a float relative-abundance Series to integer pseudo-counts.

    Negative values raise (sequencing pipelines must not produce negative
    relative abundance). NaN values are treated as zero (and will be dropped
    by the caller before writing to the long table).
    """
    if (s < 0).any():
        bad = s[s < 0].head(3).tolist()
        raise ValueError(
            f"relative_to_pseudocount: found negative values {bad}; "
            "raw input is corrupt or mis-parsed."
        )
    out = (s.fillna(0.0) * scale).round().astype("int64")
    return out


_METAPHLAN_RE = re.compile(r"(?P<rank>[kpcofgst])__(?P<name>[^|]+)")


def parse_metaphlan_lineage(lineage: str) -> dict[str, str]:
    """Parse a MetaPhlAn-style lineage string into rank -> name dict.

    Input:  "k__Bacteria|p__Bacillota|c__Clostridia|...|g__Bacteroides|s__Bacteroides_uniformis"
    Output: {"k": "Bacteria", "p": "Bacillota", ..., "g": "Bacteroides", "s": "Bacteroides_uniformis"}

    Rank labels follow MetaPhlAn convention: k(ingdom) p(hylum) c(lass)
    o(rder) f(amily) g(enus) s(pecies) t(strain).
    """
    out: dict[str, str] = {}
    for match in _METAPHLAN_RE.finditer(lineage):
        out[match.group("rank")] = match.group("name").strip()
    return out


def parse_taxonomy_string_to_genus(
    s: str, *, sep: str = ".", placeholder: str = "NA"
) -> str | None:
    """Parse a HMC-style dotted taxonomy string and return the genus segment.

    HMC column headers look like
        "Bacteria.Bacillota.Bacilli.Lactobacillales.Lactobacillaceae.Lactiplantibacillus"
    i.e., kingdom.phylum.class.order.family.genus (6 levels, no rank prefix).
    Some headers tail with "Incertae Sedis" or "NA"; in that case we return
    None so the caller can drop the column (or sink unmappable mass into an
    "unclassified_genus" bucket).
    """
    parts = [p.strip() for p in s.split(sep)]
    if len(parts) < 6:
        return None
    genus = parts[5]
    if not genus or genus.lower() in {placeholder.lower(), "incertae sedis"}:
        return None
    return genus


def collapse_species_to_genus_long(
    df: pd.DataFrame,
    *,
    lineage_col: str = "lineage",
    sample_col: str = "sample_id",
    value_col: str = "relative_abundance",
) -> pd.DataFrame:
    """Collapse a long table of (sample, MetaPhlAn lineage, value) to genus level.

    Returns a long DataFrame with columns
        (sample_id, feature_id, relative_abundance)
    where feature_id is the genus name. Species-rank rows are summed up into
    the parent genus. Rows that have no g__ token in the lineage (e.g.,
    kingdom-only or unclassified) are dropped silently — these are typically
    <1% of the input and rarely informative.
    """
    parsed = df[lineage_col].map(parse_metaphlan_lineage)
    genus = parsed.map(lambda d: d.get("g"))
    mask = genus.notna() & (genus != "")
    out = pd.DataFrame(
        {
            "sample_id": df.loc[mask, sample_col].to_numpy(),
            "feature_id": genus[mask].to_numpy(),
            "relative_abundance": df.loc[mask, value_col].to_numpy(),
        }
    )
    return out.groupby(["sample_id", "feature_id"], as_index=False)["relative_abundance"].sum()


# ---------------------------------------------------------------------------
# Disease label normalization
# ---------------------------------------------------------------------------

_IBD_TOKENS = re.compile(
    r"\b(ibd|crohn|crohn'?s|ulcerative\s+colitis|inflammatory\s+bowel)\b",
    re.IGNORECASE,
)
_HEALTHY_TOKENS = re.compile(r"\bhealthy\b|\bcontrol\b|\bnormal\b", re.IGNORECASE)
_EXCLUDE_TOKENS = re.compile(
    r"\b(cancer|carcinoma|tumor|tumour|adenoma|colorectal|crc|t1d|t2d|diabetes|obesity|covid|hiv|cirrhosis)\b",
    re.IGNORECASE,
)


def canonical_disease_from_text(text: str | None) -> str | None:
    """Map a free-text disease/condition description to a MicroFlow canonical label.

    Returns one of "ibd", "healthy", or None (when the text is ambiguous
    or mentions an excluded disease alongside the target).

    The exclude rule is conservative: a project tagged
    "colorectal cancer + healthy controls" is rejected wholesale rather than
    cherry-picking the healthy arm, because the surrounding cohort selection
    bias (CRC-cohort recruitment) confounds the controls.
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None

    has_ibd = bool(_IBD_TOKENS.search(s))
    has_healthy = bool(_HEALTHY_TOKENS.search(s))
    has_excluded = bool(_EXCLUDE_TOKENS.search(s))

    if has_excluded:
        return None
    if has_ibd and not has_healthy:
        return "ibd"
    if has_healthy and not has_ibd:
        return "healthy"
    if has_ibd and has_healthy:
        return None
    return None


def stratified_downsample(
    df: pd.DataFrame,
    *,
    label_col: str,
    target_ratio: dict[str, float],
    seed: int = SEED_DEFAULT,
) -> pd.DataFrame:
    """Down-sample df so per-label fractions approximate target_ratio.

    target_ratio is normalized internally; e.g., {"ibd": 1.0, "healthy": 1.5}
    keeps every IBD row and samples 1.5x as many healthy rows (if available).
    """
    if not target_ratio:
        raise ValueError("target_ratio must be a non-empty dict.")
    if any(v <= 0 for v in target_ratio.values()):
        raise ValueError(f"target_ratio values must be positive, got {target_ratio}.")
    counts = {lbl: int((df[label_col] == lbl).sum()) for lbl in target_ratio}
    binding = min(counts[lbl] / target_ratio[lbl] for lbl in target_ratio)
    rng = pd.Series(range(len(df))).sample(frac=1, random_state=seed).reset_index(drop=True)
    _ = rng  # the rng is implicit in DataFrame.sample below; this line documents seed use
    pieces = []
    for lbl, ratio in target_ratio.items():
        n_target = min(counts[lbl], int(round(binding * ratio)))
        sub = df[df[label_col] == lbl].sample(n=n_target, random_state=seed)
        pieces.append(sub)
    return pd.concat(pieces, ignore_index=True)


def write_manifest(
    out_dir: str | Path,
    *,
    source_name: str,
    inputs: dict[str, str | Path],
    outputs: dict[str, str | Path],
    n_samples: int,
    n_features: int,
    pseudocount_scale: int,
    seed: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a manifest.toml documenting a prepare_* run.

    Layout (top-level keys are TOML tables / values):
        source_name  = "..."
        created_utc  = "2026-..."
        seed         = 20260514
        pseudocount_scale = 100000
        n_samples    = ...
        n_features   = ...
        [inputs]   # path -> sha256
        [outputs]  # path -> sha256
        [extra]    # caller-provided

    Returns the manifest path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "source_name": source_name,
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": int(seed),
        "pseudocount_scale": int(pseudocount_scale),
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "inputs": {str(k): compute_sha256(v) for k, v in inputs.items()},
        "outputs": {str(k): compute_sha256(v) for k, v in outputs.items()},
    }
    if extra:
        payload["extra"] = _toml_safe(extra)

    manifest_path = out_dir / "manifest.toml"
    with manifest_path.open("wb") as fh:
        tomli_w.dump(payload, fh)
    return manifest_path


def _toml_safe(obj: Any) -> Any:
    """Coerce numpy / pandas scalars to plain Python types tomli_w can serialize."""
    if isinstance(obj, dict):
        return {str(k): _toml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_toml_safe(x) for x in obj]
    if isinstance(obj, Iterable) and not isinstance(obj, (str, bytes)):
        return [_toml_safe(x) for x in obj]
    if hasattr(obj, "item"):  # numpy scalar
        return obj.item()
    return obj
