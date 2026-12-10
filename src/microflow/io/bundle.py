"""The MicroFlow bundle: one folder that holds a harmonised profile set.

Layout::

    <bundle>/
        abundance.parquet   long table: sample_id, feature_id, value (> 0, float64)
        features.tsv        feature_id + annotation columns (ncbi_name, gtdb_lineage, ...)
        samples.tsv         sample_id (first column) + metadata columns
        manifest.json       value_type, profiler, database, created time, SHA-256 of the
                            source files, MicroFlow version, reader notes

Bundles are what the CLI ``bundle`` command writes and what an analysis can be
re-run from: they are small (zeros are not stored), self-describing and
independent of the original profiler's file format.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.io.profiles import ProfileSet
from microflow.version import __version__

BUNDLE_VERSION = 1
__all__ = ["write_bundle", "read_bundle", "is_bundle", "BUNDLE_VERSION"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple | set):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, str | int | float | bool) or o is None:
        return o
    return str(o)


def is_bundle(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "manifest.json").exists() and (p / "abundance.parquet").exists()


def write_bundle(
    profiles: ProfileSet, out_dir: str | Path, source_files: list[str | Path] | None = None
) -> Path:
    """Write ``profiles`` as a bundle folder; returns the folder path.

    source_files: original files (profile table, metadata) whose SHA-256 is
    recorded in the manifest for provenance.
    """
    out = Path(out_dir)
    sids = pd.Index(profiles.samples.index.astype(str))
    fids = pd.Index(profiles.features["feature_id"].astype(str))
    if sids.has_duplicates:
        dup = sids[sids.duplicated()].unique()[:3].tolist()
        raise ValueError(
            f"cannot write a bundle: sample names occur more than once ({', '.join(dup)})"
        )
    if fids.has_duplicates:
        dup = fids[fids.duplicated()].unique()[:3].tolist()
        raise ValueError(
            f"cannot write a bundle: feature names occur more than once ({', '.join(dup)})"
        )
    out.mkdir(parents=True, exist_ok=True)
    X = np.asarray(profiles.X, dtype=np.float64)
    r, c = np.nonzero(X > 0)
    long = pd.DataFrame(
        {
            "sample_id": sids.to_numpy()[r],
            "feature_id": fids.to_numpy()[c],
            "value": X[r, c].astype(np.float64),
        }
    )
    long.to_parquet(out / "abundance.parquet", index=False)
    feats = profiles.features.copy()
    feats["feature_id"] = fids.to_numpy()
    feats.to_csv(out / "features.tsv", sep="\t", index=False)
    samples = profiles.samples.copy()
    samples.index = sids
    samples.index.name = "sample_id"
    if "sample_id" in samples.columns:
        samples = samples.rename(columns={"sample_id": "sample_id_metadata"})
    samples.reset_index().to_csv(out / "samples.tsv", sep="\t", index=False)
    src = profiles.source or {}
    files = []
    for f in source_files or []:
        p = Path(f)
        if p.is_file():
            files.append(
                {"path": str(p), "name": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)}
            )
        elif p.is_dir():
            for q in sorted(x for x in p.rglob("*") if x.is_file()):
                files.append(
                    {
                        "path": str(q),
                        "name": q.name,
                        "bytes": q.stat().st_size,
                        "sha256": _sha256(q),
                    }
                )
    manifest = {
        "kind": "microflow-bundle",
        "bundle_version": BUNDLE_VERSION,
        "microflow_version": __version__,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "value_type": "relative_abundance",
        "value_note": "fraction of all reads in the sample (unclassified and eukaryotic reads excluded from the "
        "table, see samples.tsv); rows may sum to less than 1",
        "profiler": src.get("profiler", ""),
        "database": src.get("database", ""),
        "format": src.get("format", ""),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_nonzero": int(len(long)),
        "source_files": files,
        "reader": _jsonable({k: v for k, v in src.items() if k not in ("files",)}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def read_bundle(path: str | Path) -> ProfileSet:
    """Read a bundle folder back into a ProfileSet (exactly the matrix that was written)."""
    d = Path(path)
    if not is_bundle(d):
        raise FileNotFoundError(
            f"{d} is not a MicroFlow bundle (needs manifest.json and abundance.parquet)"
        )
    manifest = json.loads((d / "manifest.json").read_text())
    feats = pd.read_csv(d / "features.tsv", sep="\t", dtype=str, keep_default_na=False)
    samples = pd.read_csv(d / "samples.tsv", sep="\t", dtype={"sample_id": str}, low_memory=False)
    samples = samples.set_index("sample_id")
    samples.index = samples.index.astype(str)
    long = pd.read_parquet(d / "abundance.parquet")
    sidx = pd.Index(samples.index)
    fidx = pd.Index(feats["feature_id"].astype(str))
    r = sidx.get_indexer(long["sample_id"].astype(str))
    c = fidx.get_indexer(long["feature_id"].astype(str))
    if (r < 0).any() or (c < 0).any():
        raise ValueError(
            f"bundle {d} is inconsistent: abundance.parquet names samples or features that are not "
            "listed in samples.tsv / features.tsv"
        )
    X = np.zeros((len(sidx), len(fidx)), dtype=np.float64)
    X[r, c] = long["value"].to_numpy(dtype=np.float64)
    source = dict(manifest.get("reader") or {})
    source.update(
        {
            "path": str(d),
            "format": "bundle",
            "bundle_manifest": {
                k: manifest.get(k)
                for k in (
                    "bundle_version",
                    "microflow_version",
                    "created_utc",
                    "profiler",
                    "database",
                    "format",
                    "source_files",
                )
            },
        }
    )
    source.setdefault("notes", [])
    source.setdefault("warnings", [])
    return ProfileSet(samples, feats, X, source)
