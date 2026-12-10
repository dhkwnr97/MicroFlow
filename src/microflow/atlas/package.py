"""The MicroFlow reference atlas package (PRD section 8.4).

An atlas is a folder::

    MANIFEST.json              reference release, contrasts, studies, license, source run manifest
    tips.parquet               tip key, 7-rank lineage, delta::<contrast> tip effects (+ consensus)
    tree.nwk                   the atlas analysis tree (pruned reference), for display
    flows/<slug>.parquet       per contrast: edge, clade, n_tips, branch_length, flow, se, q_bh, p_pos, p_neg
    consensus.parquet          shared edge flows g_LP, g_core and partial-conjunction tests
    depth_profiles.parquet     share of transport by deepest shared rank
    modules.parquet            pre-specified module influx per contrast
    nosology.parquet           KR distances between contrast flows (+ PCoA coordinates)
    samples.parquet            sample id, study, contrast (to detect overlap with a user's data)

Tip keys are reference leaf accessions or pseudo-tip labels ``@<taxon>#<reference node>``;
both are stable for a given reference build, which is how a user's flows are
placed on a common tree with the atlas (see :mod:`microflow.atlas.project`).
Atlases built from Metalog inherit its ODbL-1.0 license.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LINEAGE_COLUMNS = ["domain", "phylum", "class", "order", "family", "genus", "species"]


@dataclass
class Atlas:
    path: Path
    manifest: dict
    tips: pd.DataFrame

    @classmethod
    def load(cls, path: str | Path) -> Atlas:
        p = Path(path)
        if not (p / "MANIFEST.json").exists():
            raise FileNotFoundError(f"{p} is not a MicroFlow atlas (MANIFEST.json missing)")
        return cls(
            p, json.loads((p / "MANIFEST.json").read_text()), pd.read_parquet(p / "tips.parquet")
        )

    @property
    def contrasts(self) -> list[str]:
        return list(self.manifest["contrasts"])

    @property
    def reference(self) -> str:
        return self.manifest["reference"]

    def tip_effects(self, include_consensus: bool = True) -> pd.DataFrame:
        cols = [c for c in self.tips.columns if c.startswith("delta::")]
        if not include_consensus:
            cols = [c for c in cols if not c.startswith("delta::consensus")]
        out = self.tips.set_index("tip")[cols]
        out.columns = [c.split("::", 1)[1] for c in cols]
        return out

    def table(self, name: str) -> pd.DataFrame | None:
        f = self.path / f"{name}.parquet"
        return pd.read_parquet(f) if f.exists() else None

    def flows(self, contrast: str) -> pd.DataFrame:
        slug = self.manifest["contrasts"][contrast]["slug"]
        return pd.read_parquet(self.path / "flows" / f"{slug}.parquet")

    def samples(self) -> pd.DataFrame | None:
        return self.table("samples")
