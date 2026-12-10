"""Run every blinded dataset exactly as a user would (CLI), then compare it with the atlas.

Usage: python scripts/validation/run_blind.py --blind runs/blind --atlas runs/atlas_discovery_v2.0/atlas
Writes runs/blind/out/<code>/ (run folder + report.html) and runs/blind/calls_input.tsv: the numbers
the blinded calls are made from.  Does not read the key.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.agent.wizard import write_design_toml
from microflow.concepts.design import AnalysisSpec, ContrastSpec

GENERA_UP = {
    "oral_periodontal": [
        "Fusobacterium",
        "Parvimonas",
        "Peptostreptococcus",
        "Porphyromonas",
        "Gemella",
    ],
    "oral_upperGI": ["Streptococcus", "Veillonella", "Actinomyces", "Rothia", "Haemophilus_D"],
    "facultative": ["Escherichia", "Enterococcus", "Klebsiella", "Enterobacter"],
}
GENERA_DOWN = [
    "Faecalibacterium",
    "Roseburia",
    "Agathobacter",
    "Blautia_A",
    "Anaerostipes",
    "Coprococcus",
    "Lachnospira",
    "Ruminococcus_E",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", default="runs/blind")
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--B", type=int, default=9999)
    ap.add_argument("--B-atlas", type=int, default=999)
    a = ap.parse_args()
    root = Path(a.blind)
    rows = []
    from microflow.analyze import prepare
    from microflow.api import load_reference, place, read_profiles
    from microflow.atlas import Atlas, compare_with_null

    ref = load_reference()
    atlas = Atlas.load(a.atlas)
    for d in sorted((root / "data").iterdir()):
        t0 = time.time()
        code = d.name
        out = root / "out" / code
        prof = d / "profile.tsv"
        meta = d / "metadata.csv"
        insp = subprocess.run(
            [sys.executable, "-m", "microflow.cli.main", "inspect", str(prof)],
            capture_output=True,
            text=True,
        )
        spec = AnalysisSpec(
            contrasts=[
                ContrastSpec(
                    name="B_vs_A",
                    variable="group",
                    case_values=["B"],
                    control_values=["A"],
                    stratum="study",
                )
            ],
            permutations=a.B,
        )
        write_design_toml(spec, d / "design.toml")
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "microflow.cli.main",
                "analyze",
                str(prof),
                "-m",
                str(meta),
                "-d",
                str(d / "design.toml"),
                "-o",
                str(out),
                "--overwrite",
            ],
            capture_output=True,
            text=True,
        )
        (root / "out").mkdir(exist_ok=True)
        (root / "out" / f"{code}.cli.log").write_text(
            insp.stdout + insp.stderr + "\n----\n" + r.stdout + r.stderr
        )
        if r.returncode != 0:
            rows.append({"code": code, "status": f"cli_failed({r.returncode})"})
            continue
        summ = json.loads((out / "summary.json").read_text())["contrasts"]["B_vs_A"]
        edges = pd.read_parquet(out / "contrast" / summ["slug"] / "edges.parquet")
        taxa = pd.read_parquet(out / "contrast" / summ["slug"] / "taxa.parquet")
        mods = pd.read_parquet(out / "contrast" / summ["slug"] / "modules.parquet")
        gen = taxa[(taxa["rank"] == "genus") & taxa.treebh_selected]
        gsign = {
            str(g).replace("g__", ""): float(np.sign(v))
            for g, v in zip(gen.taxon, gen.net_mass_change, strict=True)
        }
        row = {
            "code": code,
            "status": "ok",
            "n": summ["n_samples"],
            "strata": summ["n_strata"],
            "p_omnibus": summ["p_omnibus"],
            "p_global_mean": summ.get("p_global_mean_shift"),
            "n_edges_q05": summ["n_edges_q05"],
            "n_taxa_treebh": summ["n_taxa_treebh"],
            "dispersion_ratio_B_vs_A": summ.get("dispersion_ratio_case_vs_control"),
            "coherence_p_cal": summ.get("coherence_p_calibrated"),
            "p_omnibus_rank": summ.get("p_omnibus_rank"),
            "p_omnibus_combined": summ.get("p_omnibus_combined"),
            "n_edges_q05_rank": summ.get("n_edges_q05_rank"),
        }
        rep = (edges.q_bh <= 0.05) | (edges.q_rank <= 0.05 if "q_rank" in edges else False)
        if "possible_technical" in edges:
            row["n_reported_technical"] = int(
                (rep & edges.possible_technical).sum()
                + (taxa.treebh_selected & taxa.possible_technical).sum()
            )
        for _, m in mods.iterrows():
            if "z_rank" in mods:
                row[f"zrank_{m.module}"] = float(m.z_rank)
                row[f"prank_{m.module}"] = float(m.p_rank)
        gl = [
            "Fusobacterium",
            "Porphyromonas",
            "Atopobium",
            "Escherichia",
            "Mediterraneibacter",
            "Faecalibacterium",
            "Streptococcus",
            "Veillonella",
            "Roseburia",
            "Blautia",
        ]
        row["genus_evidence"] = (
            "; ".join(
                f"{g}:t={r.t:+.1f},q={r.q_bh:.2g},Z={r.z_rank:+.1f},qr={r.q_rank:.2g}"
                for g in gl
                for _, r in edges[edges.clade == f"g__{g}"].head(1).iterrows()
            )
            if "z_rank" in edges
            else ""
        )
        for _, m in mods.iterrows():
            row[f"t_{m.module}"] = float(m.t)
        for grp, gl in GENERA_UP.items():
            row[f"up_{grp}"] = ",".join(
                f"{g}{'+' if gsign[g] > 0 else '-'}" for g in gl if g in gsign
            )
        row["butyrate"] = ",".join(
            f"{g}{'+' if gsign[g] > 0 else '-'}" for g in GENERA_DOWN if g in gsign
        )
        top = edges[edges.top_clade].sort_values("kr_contribution", ascending=False).head(8)
        row["top_clades"] = "; ".join(
            f"{c} {'+' if f > 0 else '-'}" for c, f in zip(top.clade, top.flow, strict=True)
        )
        # atlas comparison with permutation calibration
        try:
            ps = read_profiles(prof, meta)
            pl = place(ps, ref)
            data = prepare(ps, pl)
            cmp = compare_with_null(data, spec.contrasts[0], atlas, ref, B=a.B_atlas, seed=1)
            cmp.to_csv(out / "atlas_comparison.tsv", sep="\t", index=False)
            best = cmp.sort_values("explained", ascending=False).iloc[0]
            row["atlas_best"] = best.atlas_contrast
            row["atlas_best_S"] = float(best.explained)
            row["atlas_best_q"] = float(best.q_explained)
            row["atlas_all"] = "; ".join(
                f"{x.atlas_contrast}:S={x.explained:.2f},q={x.q_explained:.3f}"
                for x in cmp.sort_values("explained", ascending=False).itertuples()
            )
        except Exception as exc:  # noqa: BLE001
            row["atlas_best"] = f"error: {exc}"
        row["seconds"] = round(time.time() - t0)
        rows.append(row)
        print(
            code,
            row.get("p_omnibus"),
            row.get("n_edges_q05"),
            row.get("atlas_best"),
            row["seconds"],
            flush=True,
        )
    pd.DataFrame(rows).to_csv(root / "calls_input.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
