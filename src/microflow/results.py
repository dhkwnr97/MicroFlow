"""Serialisation of analysis runs (one folder per run) and loading for reports/projection.

Layout of ``<run_dir>/``::

    manifest.json            versions, seeds, spec, input hashes, timing
    summary.json             per-contrast summaries + consensus + nosology extras
    tree.nwk                 analysis tree (pruned GTDB + pseudo-tips), preorder
    tips.parquet             tip name, 7-rank lineage, mean abundance, prevalence, and
                             ``delta::<contrast>`` tip effects (the flow is their edge transform)
    flows.parquet            edge table: edge, clade, n_tips, branch_length, one column per contrast
    contrast/<slug>/edges.parquet | taxa.parquet | modules.parquet | strata.parquet
    shared_edges.parquet     consensus flows and partial-conjunction tests (>= 2 contrasts)
    distances.parquet        KR distances between contrast flows
    pcoa.parquet             sqrt-distance PCoA coordinates (>= 3 contrasts)
    placement.parquet        feature -> tip placement table
"""

from __future__ import annotations

import json
import platform
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.version import __version__


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return s or "contrast"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_run(
    run_dir: str | Path,
    multi,
    data,
    spec,
    *,
    inputs: dict | None = None,
    started: float | None = None,
) -> Path:
    """Write a MultiAnalysis (see microflow.analyze) to ``run_dir``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sp = data.space
    (run_dir / "tree.nwk").write_text(sp.tree.to_newick())
    lin = np.asarray(data.tip_lineage, dtype=object)
    tips = pd.DataFrame(
        lin, columns=["domain", "phylum", "class", "order", "family", "genus", "species"]
    )
    tips.insert(0, "tip", [str(x) for x in sp.tree.tip_names])
    tips["mean_abundance"] = data.X.mean(axis=0)
    tips["prevalence"] = (data.X > 0).mean(axis=0)
    flows = pd.DataFrame(
        {
            "edge": np.arange(sp.n_edges),
            "node": np.arange(1, sp.n_edges + 1),
            "clade": data.edge_label,
            "n_tips": sp.hi - sp.lo,
            "branch_length": sp.b,
        }
    )
    summaries = {}
    for name, ca in multi.contrasts.items():
        flows[name] = ca.flow
        tips[f"delta::{name}"] = ca.tip_flow
        d = run_dir / "contrast" / slug(name)
        d.mkdir(parents=True, exist_ok=True)
        ca.edges.to_parquet(d / "edges.parquet")
        ca.taxa.to_parquet(d / "taxa.parquet")
        ca.modules.to_parquet(d / "modules.parquet")
        ca.strata.to_parquet(d / "strata.parquet")
        if "prediction_scale" not in ca.summary:
            (d / "prediction.parquet").unlink(missing_ok=True)
        if not ca.summary.get("allocation"):
            (d / "allocation.parquet").unlink(missing_ok=True)
        if ca.summary.get("allocation"):
            pd.DataFrame(ca.summary["allocation"]).to_parquet(d / "allocation.parquet", index=False)
        if "prediction_scale" in ca.summary:
            pd.DataFrame(
                {"edge": flows["edge"], "predicted_flow": ca.flow * ca.summary["prediction_scale"]}
            ).to_parquet(d / "prediction.parquet", index=False)
        summaries[name] = {**ca.summary, "depth_profile": ca.depth, "slug": slug(name)}
    flows.to_parquet(run_dir / "flows.parquet")
    if "g_lp" in multi.shared_edges:
        multi.shared_edges.to_parquet(run_dir / "shared_edges.parquet")
        tips["delta::consensus_lp"] = sp.tip_values(multi.shared_edges["g_lp"].to_numpy())
        tips["delta::consensus_core"] = sp.tip_values(multi.shared_edges["g_core"].to_numpy())
    tips.to_parquet(run_dir / "tips.parquet")
    multi.distances.to_parquet(run_dir / "distances.parquet")
    if not multi.pcoa.empty:
        multi.pcoa.to_parquet(run_dir / "pcoa.parquet")
    data.placement.table.drop(columns=["lineage"], errors="ignore").to_parquet(
        run_dir / "placement.parquet"
    )
    summary = {
        "contrasts": summaries,
        "consensus_lp": multi.consensus_lp,
        "consensus_core": multi.consensus_core,
        "nosology": multi.extras,
        "n_samples_total": int(data.X.shape[0]),
        "n_tips": int(sp.n_tips),
        "n_edges": int(sp.n_edges),
        "placed_fraction_median": float(np.median(data.placed_fraction)),
        "placed_fraction_p10": float(np.quantile(data.placed_fraction, 0.1)),
    }
    (run_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2))
    manifest = {
        "microflow_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": None if started is None else round(time.time() - started, 1),
        "reference": data.placement.reference_release,
        "spec": json.loads(spec.model_dump_json()),
        "inputs": inputs or {},
        "library_versions": _versions(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2))
    return run_dir


def _versions() -> dict:
    out = {}
    for mod in ("numpy", "scipy", "pandas", "pyarrow", "duckdb", "pydantic"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


@dataclass
class RunResult:
    run_dir: Path
    manifest: dict
    summary: dict
    flows: pd.DataFrame
    tips: pd.DataFrame
    tree_newick: str

    @classmethod
    def load(cls, run_dir: str | Path) -> RunResult:
        d = Path(run_dir)
        return cls(
            d,
            json.loads((d / "manifest.json").read_text()),
            json.loads((d / "summary.json").read_text()),
            pd.read_parquet(d / "flows.parquet"),
            pd.read_parquet(d / "tips.parquet"),
            (d / "tree.nwk").read_text(),
        )

    @property
    def contrast_names(self) -> list[str]:
        return list(self.summary["contrasts"])

    def table(self, contrast: str, kind: str) -> pd.DataFrame:
        s = self.summary["contrasts"][contrast]["slug"]
        return pd.read_parquet(self.run_dir / "contrast" / s / f"{kind}.parquet")

    def optional(self, name: str) -> pd.DataFrame | None:
        p = self.run_dir / f"{name}.parquet"
        return pd.read_parquet(p) if p.exists() else None
