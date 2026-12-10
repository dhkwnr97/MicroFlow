"""Public Python API (PRD FR-14).

Typical use::

    import microflow as mf
    ref = mf.api.load_reference()                      # GTDB r226 (cached)
    prof = mf.api.read_profiles("profiles.tsv", "metadata.csv")
    placement = mf.api.place(prof, ref)
    spec = mf.api.AnalysisSpec(contrasts=[mf.api.ContrastSpec(
        name="CRC", variable="disease", case_values=["CRC"], control_values=["control"], stratum="study")])
    run_dir = mf.api.run(prof, spec, placement, "runs/crc")
    mf.api.report(run_dir)                             # HTML report
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pandas as pd

from microflow.analyze import AnalysisData, MultiAnalysis, analyze_many, prepare
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.io.profiles import ProfileSet
from microflow.results import RunResult, save_run
from microflow.taxonomy.gtdb import GTDBReference
from microflow.taxonomy.placement import Placement, place_lineages

__all__ = [
    "AnalysisSpec",
    "ContrastSpec",
    "ProfileSet",
    "load_reference",
    "read_profiles",
    "place",
    "run",
    "report",
    "RunResult",
    "data_root",
]


def data_root() -> Path:
    """Root of MicroFlow data: $MICROFLOW_DATA or ./microflow_data."""
    return Path(os.environ.get("MICROFLOW_DATA", "microflow_data"))


def load_reference(
    gtdb_dir: str | Path | None = None,
    release: str = "226",
    *,
    include_archaea: bool = True,
    cache_dir: str | Path | None = None,
) -> GTDBReference:
    root = data_root()
    gtdb_dir = Path(gtdb_dir) if gtdb_dir else root / "raw" / "gtdb" / f"release{release}"
    cache_dir = Path(cache_dir) if cache_dir else root / "reference"
    return GTDBReference.load(
        gtdb_dir, release, include_archaea=include_archaea, cache_dir=cache_dir
    )


def read_profiles(
    profile_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    fmt: str = "auto",
    sample_column: str | None = None,
) -> ProfileSet:
    """Read a profile table (+ metadata) in any supported format; see microflow.io.readers."""
    from microflow.io.readers import read_any

    return read_any(profile_path, metadata_path, fmt=fmt, sample_column=sample_column)


def place(
    profiles: ProfileSet, ref: GTDBReference, *, metaphlan_utils: str | Path | None = None
) -> Placement:
    """Place features on the reference tree, choosing the method from the feature annotation.

    * ``gtdb_lineage`` column present             -> direct placement
    * SGB identifiers (MetaPhlAn 4)              -> MetaPhlAn SGB2GTDB tables (r226 first)
    * ``ncbi_taxid`` / ``ncbi_name`` columns      -> genome-based NCBI -> GTDB crosswalk
    """
    feats = profiles.features.copy()
    if "gtdb_lineage" in feats and feats["gtdb_lineage"].fillna("").astype(bool).any():
        return place_lineages(ref, feats, method_col="method" if "method" in feats else None)
    ids = feats["feature_id"].astype(str)
    if ids.str.contains(r"SGB\d+").mean() > 0.5:
        from microflow.taxonomy.sgb2gtdb import find_tables, load_sgb_table, sgb_lineages

        udir = (
            Path(metaphlan_utils)
            if metaphlan_utils
            else data_root() / "raw" / "MetaPhlAn-master" / "metaphlan" / "utils"
        )
        tabs = find_tables(udir)
        if not tabs:
            raise FileNotFoundError(
                f"no MetaPhlAn SGB2GTDB tables in {udir}; run 'microflow setup' to download them"
            )
        target = f"r{ref.release.lstrip('r')}"
        ordered = sorted(tabs, key=lambda k: (not k.endswith(target), k), reverse=False)
        prim_key = ordered[0]
        fallbacks = [(f"sgb2gtdb_{k}", load_sgb_table(tabs[k])) for k in ordered[1:]]
        sgb = ids.str.extract(r"(SGB\d+(?:_group)?)")[0].fillna(ids)
        lin = sgb_lineages(
            list(sgb),
            load_sgb_table(tabs[prim_key]),
            fallbacks,
            primary_name=f"sgb2gtdb_{prim_key}",
        )
        lin["feature_id"] = ids.to_numpy()
        return place_lineages(ref, lin, method_col="method")
    from microflow.taxonomy.ncbi_crosswalk import NCBICrosswalk

    cw = NCBICrosswalk.load(ref)
    return place_lineages(ref, cw.annotate(feats), method_col="method")


def run(
    profiles: ProfileSet,
    spec: AnalysisSpec,
    placement: Placement,
    out_dir: str | Path,
    *,
    inputs: dict | None = None,
    **kw,
) -> Path:
    started = time.time()
    data: AnalysisData = prepare(profiles, placement, min_placed_fraction=spec.min_placed_fraction)
    multi: MultiAnalysis = analyze_many(data, spec, **kw)
    return save_run(out_dir, multi, data, spec, inputs=inputs, started=started)


def report(run_dir: str | Path, out: str | Path | None = None, **kw) -> Path:
    from microflow.report.html import render_report

    return render_report(run_dir, out, **kw)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_run(run_dir: str | Path) -> RunResult:
    return RunResult.load(run_dir)


def read_table(path: str | Path) -> pd.DataFrame:
    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    sep = "," if p.endswith(".csv") else "\t"
    return pd.read_csv(p, sep=sep)
