"""Synthetic end-to-end run for tests of reports, CLI and MCP tools (no external data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from microflow.analyze import analyze_many, prepare
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.io.profiles import ProfileSet
from microflow.results import save_run
from microflow.taxonomy.placement import Placement
from tests.helpers import random_profiles, random_tree

GENERA = [
    "Bacteroides",
    "Faecalibacterium",
    "Streptococcus",
    "Veillonella",
    "Fusobacterium",
    "Parvimonas",
    "Blautia",
    "Escherichia",
]
PHYLA = {
    "Bacteroides": "Bacteroidota",
    "Faecalibacterium": "Bacillota_A",
    "Streptococcus": "Bacillota",
    "Veillonella": "Bacillota_C",
    "Fusobacterium": "Fusobacteriota",
    "Parvimonas": "Bacillota_A",
    "Blautia": "Bacillota_A",
    "Escherichia": "Pseudomonadota",
}


def synthetic_placement(n_tips: int = 40, seed: int = 0) -> Placement:
    rng = np.random.default_rng(seed)
    t = random_tree(n_tips, rng)
    lin = []
    for i in range(t.n_tips):
        g = GENERA[i % len(GENERA)]
        p = PHYLA[g]
        lin.append(
            [
                "d__Bacteria",
                f"p__{p}",
                f"c__C_{p}",
                f"o__O_{p}",
                f"f__F_{g}",
                f"g__{g}",
                f"s__{g} sp{i}",
            ]
        )
    table = pd.DataFrame(
        {
            "feature_id": [str(n) for n in t.tip_names],
            "target_node": t.tip_nodes,
            "resolved_rank": "species",
            "method": "synthetic",
            "lineage": lin,
            "tip": [str(n) for n in t.tip_names],
        }
    )
    return Placement(table, t, np.asarray(lin, dtype=object), "synthetic")


def synthetic_profiles(placement: Placement, n: int = 160, seed: int = 0) -> ProfileSet:
    rng = np.random.default_rng(seed)
    X = random_profiles(n, placement.tree.n_tips, rng)
    study = np.where(np.arange(n) < n // 2, "studyA", "studyB")
    dz = np.where(rng.random(n) < 0.5, "case", "control")
    X[dz == "case", 2] += 0.2  # planted signal
    X /= X.sum(1, keepdims=True)
    samples = pd.DataFrame(
        {
            "study": study,
            "disease": dz,
            "disease2": np.where(rng.random(n) < 0.5, "case", "control"),
            "age": rng.normal(55, 10, n),
        },
        index=[f"S{i}" for i in range(n)],
    )
    feats = pd.DataFrame({"feature_id": placement.table["feature_id"]})
    return ProfileSet(samples, feats, X)


def make_synthetic_run(out_dir: str | Path, *, B: int = 199) -> Path:
    pl = synthetic_placement()
    ps = synthetic_profiles(pl)
    spec = AnalysisSpec(
        contrasts=[
            ContrastSpec(
                name="Disease A",
                variable="disease",
                case_values=["case"],
                control_values=["control"],
                stratum="study",
                covariates=["age"],
            ),
            ContrastSpec(
                name="Disease B",
                variable="disease2",
                case_values=["case"],
                control_values=["control"],
                stratum="study",
            ),
            ContrastSpec(name="Age", variable="age", kind="continuous", stratum="study"),
        ],
        permutations=B,
        concentration_permutations=99,
        crossfit_splits=2,
    )
    data = prepare(ps, pl)
    multi = analyze_many(data, spec)
    return save_run(out_dir, multi, data, spec)
