"""Describe a profile file in plain language before analysing it (CLI ``inspect``, MCP)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from microflow.io.readers import ProfileReadError, read_any

_FORMAT_TEXT = {
    "metaphlan4": "a MetaPhlAn 4 profile",
    "metaphlan3": "a MetaPhlAn 2/3 (or curatedMetagenomicData) profile",
    "cmd": "a curatedMetagenomicData table (MetaPhlAn 3)",
    "motus": "an mOTUs profile",
    "gmrepo": "a GMrepo species abundance table",
    "long": "a long table (one row per sample and taxon)",
    "wide": "a table of taxa and samples",
    "bundle": "a MicroFlow bundle",
}
_NAMING_TEXT = {
    "metaphlan": "MetaPhlAn lineage names (k__...|s__...)",
    "gtdb": "GTDB lineages (d__...;s__...), which are placed on the tree directly",
    "motus": "mOTUs names",
    "taxid": "NCBI taxon ids",
    "names": "species names, which are translated from NCBI to GTDB names",
}
_DROPPED_TEXT = {
    "higher_rank_rows": "higher-rank summary rows skipped (no double counting)",
    "unclassified_rows": "unclassified rows set aside (kept as 'unclassified_fraction')",
    "eukaryote_or_virus_rows": "eukaryotic/viral rows set aside (kept as 'eukaryote_fraction')",
    "duplicate_rows_summed": "repeated rows added together",
    "non_numeric_columns": "non-numeric columns ignored",
    "non_taxon_columns": "columns that are not taxa set aside",
    "rows_without_taxid": "rows without a usable taxon id left out",
}


def inspect_file(path: str | Path) -> dict:
    """Summarise a profile file without metadata.

    Returns a dict with keys format, orientation, n_samples, n_features,
    value_scale ('percent' | 'fraction' | 'counts'), leaf_rank, database,
    example_features (5 most abundant), notes (plain-language list), plus
    ok (False when the file could not be read), profiler, dropped and
    suggestion (only when not ok).
    """
    try:
        prof = read_any(path)
    except (ProfileReadError, FileNotFoundError) as e:
        return {
            "ok": False,
            "path": str(path),
            "format": "unrecognised",
            "orientation": "",
            "n_samples": 0,
            "n_features": 0,
            "value_scale": "",
            "leaf_rank": "",
            "database": "",
            "example_features": [],
            "profiler": "",
            "dropped": {},
            "notes": [str(e)],
            "suggestion": getattr(e, "suggestion", "") or "Check the file path and format.",
        }
    src = prof.source
    fmt = src.get("format", "")
    mean = prof.X.mean(axis=0) if prof.X.size else np.zeros(0)
    order = np.argsort(-mean)[:5]
    feats = prof.features
    label_col = next((c for c in ("ncbi_name", "gtdb_lineage") if c in feats), None)
    examples = []
    for i in order:
        fid = str(feats["feature_id"].iloc[i])
        lab = str(feats[label_col].iloc[i]) if label_col else ""
        if label_col == "gtdb_lineage" and lab:
            lab = lab.split(";")[-1] if lab.split(";")[-1][3:] else lab
        examples.append(f"{fid} ({lab})" if lab and lab != fid else fid)
    notes = []
    what = _FORMAT_TEXT.get(fmt, "a profile table")
    prof_txt = (
        f" from {src['profiler']}"
        if src.get("profiler") and fmt not in ("metaphlan4", "metaphlan3", "cmd")
        else ""
    )
    db = f" (database {src['database']})" if src.get("database") else ""
    notes.append(
        f"This looks like {what}{prof_txt}{db} with {prof.X.shape[0]} sample(s) and "
        f"{prof.X.shape[1]} taxa."
    )
    orient = src.get("orientation", "")
    if orient == "samples_x_features":
        notes.append("Samples are in rows and taxa in columns.")
    elif orient:
        notes.append("Taxa are in rows and samples in columns.")
    if src.get("feature_naming"):
        notes.append(
            f"Taxa are named by {_NAMING_TEXT.get(src['feature_naming'], src['feature_naming'])}."
        )
    for k, v in (src.get("dropped") or {}).items():
        notes.append(f"{v} {_DROPPED_TEXT.get(k, k.replace('_', ' '))}.")
    if "unclassified_fraction_median" in src:
        notes.append(
            f"Median unclassified share per sample: {100 * src['unclassified_fraction_median']:.1f}%."
        )
    notes.extend(n for n in src.get("notes", []) if n not in notes)
    notes.extend(src.get("warnings", []))
    return {
        "ok": True,
        "path": str(path),
        "format": fmt,
        "orientation": orient,
        "n_samples": int(prof.X.shape[0]),
        "n_features": int(prof.X.shape[1]),
        "value_scale": src.get("value_scale", ""),
        "leaf_rank": src.get("leaf_rank", ""),
        "database": src.get("database", ""),
        "example_features": examples,
        "profiler": src.get("profiler", ""),
        "dropped": dict(src.get("dropped") or {}),
        "notes": notes,
    }
