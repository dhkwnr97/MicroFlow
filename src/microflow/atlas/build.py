"""Package a finished multi-contrast run into a distributable atlas."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd

from microflow.results import RunResult
from microflow.version import __version__

FLOW_COLUMNS = [
    "edge",
    "clade",
    "n_tips",
    "branch_length",
    "flow",
    "se",
    "z",
    "p_gpd",
    "q_bh",
    "q_by",
    "p_pos",
    "p_neg",
    "kr_contribution",
    "top_clade",
]


def build_atlas(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    samples: pd.DataFrame | None = None,
    license: str = "ODbL-1.0",
    source: str = "",
    description: str = "",
    overwrite: bool = False,
) -> Path:
    """Write an atlas folder from ``run_dir`` (a run saved by :func:`microflow.results.save_run`).

    samples: optional table (index = sample id) with columns ``study`` and ``contrast``,
        stored so that users' data overlapping the atlas can be detected.
    """
    run = RunResult.load(run_dir)
    out = Path(out_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite=True")
        shutil.rmtree(out)
    (out / "flows").mkdir(parents=True)
    shutil.copy(run.run_dir / "tree.nwk", out / "tree.nwk")
    run.tips.to_parquet(out / "tips.parquet")
    contrasts, depth_rows, module_rows = {}, [], []
    for name in run.contrast_names:
        summ = run.summary["contrasts"][name]
        e = run.table(name, "edges")
        e[[c for c in FLOW_COLUMNS if c in e.columns]].to_parquet(
            out / "flows" / f"{summ['slug']}.parquet"
        )
        strata = run.table(name, "strata")
        contrasts[name] = {
            "slug": summ["slug"],
            "kind": summ.get("kind"),
            "n_samples": summ.get("n_samples"),
            "n_strata": summ.get("n_strata"),
            "kr_norm": summ.get("kr_norm"),
            "kr_norm_crossfit": summ.get("kr_norm_crossfit"),
            "p_omnibus": summ.get("p_omnibus"),
            "n_edges_q05": summ.get("n_edges_q05"),
            "covariates": summ.get("covariates"),
            "strata": strata.to_dict(orient="records"),
        }
        for rank, share in (summ.get("depth_profile") or {}).items():
            depth_rows.append({"contrast": name, "rank": rank, "share": share})
        m = run.table(name, "modules")
        if m is not None and len(m):
            module_rows.append(m.assign(contrast=name))
    pd.DataFrame(depth_rows).to_parquet(out / "depth_profiles.parquet")
    if module_rows:
        pd.concat(module_rows, ignore_index=True).to_parquet(out / "modules.parquet")
    shared = run.optional("shared_edges")
    if shared is not None:
        shared.to_parquet(out / "consensus.parquet")
    dist = run.optional("distances")
    if dist is not None:
        pco = run.optional("pcoa")
        nos = dist.copy()
        if pco is not None and len(pco):
            nos = nos.join(pco)
        nos.to_parquet(out / "nosology.parquet")
    if samples is not None:
        s = samples.copy()
        s.index = s.index.astype(str)
        s.index.name = "sample_id"
        s.reset_index().to_parquet(out / "samples.parquet")
    manifest = {
        "atlas_format": 1,
        "microflow_version": __version__,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference": run.manifest.get("reference"),
        "license": license,
        "source": source,
        "description": description,
        "contrasts": contrasts,
        "consensus": {k: run.summary.get(k) for k in ("consensus_lp", "consensus_core")},
        "nosology": run.summary.get("nosology"),
        "source_run_manifest": run.manifest,
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str))
    return out
