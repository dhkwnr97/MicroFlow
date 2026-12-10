"""Score blinded runs against the pre-registered literature directions (after unblinding only).

Usage: python scripts/validation/score_blind.py --blind runs/blind [--out runs/blind/out] > scores.tsv

For every true-label dataset with a signal, each pre-registered genus is looked up among the
TreeBH-selected taxa (genus rank) and, failing that, among the BH-significant branches whose clade is
exactly that genus. A genus counts as concordant when every reported match moves in the expected
direction, discordant otherwise; genera the run does not report are "not evaluable". GTDB suffixed
genera (``Blautia_A``) count as the expected genus (``Blautia``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LACTO = [
    "Lactobacillus",
    "Ligilactobacillus",
    "Limosilactobacillus",
    "Lacticaseibacillus",
    "Lactiplantibacillus",
    "Latilactobacillus",
    "Lentilactobacillus",
    "Levilactobacillus",
]
EXPECT = {  # EXPECTATIONS.md and EXPECTATIONS_ROUND2.md (genus level)
    "CRC": (
        [
            "Fusobacterium",
            "Parvimonas",
            "Peptostreptococcus",
            "Porphyromonas",
            "Gemella",
            "Solobacterium",
        ],
        [],
    ),
    "IBD": (
        ["Escherichia", "Mediterraneibacter", "Enterocloster"],
        ["Roseburia", "Dorea", "Blautia", "Faecalibacterium"],
    ),
    "ESRD": (
        ["Eggerthella", "Flavonifractor", "Alistipes", "Fusobacterium"],
        ["Prevotella", "Roseburia", "Faecalibacterium", "Agathobacter"],
    ),
    "gastrectomy": (
        [
            "Streptococcus",
            "Veillonella",
            "Prevotella",
            *LACTO,
            "Escherichia",
            "Enterococcus",
            "Enterobacter",
            "Atopobium",
        ],
        ["Blautia", "Coprobacillus", "Eggerthella", "Bifidobacterium"],
    ),
}


def disease_of(source: str) -> str | None:
    for key, d in (
        ("CRC", "CRC"),
        ("IBD", "IBD"),
        ("ESRD", "ESRD"),
        ("gastrectomy", "gastrectomy"),
    ):
        if key in source:
            return d
    return None


def genus_matches(name: str, g: str) -> bool:
    n = name.removeprefix("g__")
    return n == g or n.startswith(g + "_")


def score(run: Path, case_group: str, disease: str) -> dict:
    s = json.loads((run / "summary.json").read_text())["contrasts"]["B_vs_A"]
    d = run / "contrast" / s["slug"]
    taxa = pd.read_parquet(d / "taxa.parquet")
    edges = pd.read_parquet(d / "edges.parquet")
    flip = 1.0 if case_group == "B" else -1.0  # flows are B minus A
    gen = taxa[(taxa["rank"] == "genus") & taxa.treebh_selected]
    sig = edges[(edges.q_bh <= 0.05) & edges.clade.str.startswith("g__")]
    up, down = EXPECT[disease]
    items = [(g, +1.0) for g in up] + [(g, -1.0) for g in down]
    detail, conc, evaluable = [], 0, 0
    for g, want in items:
        signs = [
            flip * np.sign(v)
            for t, v in zip(gen.taxon, gen.net_mass_change, strict=True)
            if genus_matches(t, g)
        ]
        src = "TreeBH"
        if not signs:
            signs = [
                flip * np.sign(v)
                for c, v in zip(sig.clade, sig.flow, strict=True)
                if genus_matches(c, g)
            ]
            src = "BH"
        if not signs:
            continue
        evaluable += 1
        ok = all(x == want for x in signs)
        conc += ok
        detail.append(f"{g}{'+' if np.mean(signs) > 0 else '-'}({src}){'' if ok else '!'}")
    return {
        "evaluable": evaluable,
        "concordant": conc,
        "concordance": round(conc / evaluable, 2) if evaluable else np.nan,
        "detail": " ".join(detail),
        "n_treebh": int(taxa.treebh_selected.sum()),
        "treebh_phyla": " ".join(taxa[(taxa["rank"] == "phylum") & taxa.treebh_selected].taxon),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", default="runs/blind")
    ap.add_argument("--out", default=None, help="run folders (default <blind>/out)")
    a = ap.parse_args()
    root = Path(a.blind)
    out = Path(a.out) if a.out else root / "out"
    key = json.loads((root / ".key.json").read_text())
    rows = []
    for code, k in sorted(key.items()):
        row = {
            "code": code,
            "source": k["source"],
            "labels": k["labels"],
            "case_group": k["case_group"],
        }
        dis = disease_of(k["source"])
        if k["labels"] == "true" and dis and (out / code / "summary.json").exists():
            row.update(score(out / code, k["case_group"], dis))
        rows.append(row)
    pd.DataFrame(rows).to_csv(__import__("sys").stdout, sep="\t", index=False)


if __name__ == "__main__":
    main()
