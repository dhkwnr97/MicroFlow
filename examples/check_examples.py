"""Run the bundled examples and check that the results are what they should be.

    python examples/check_examples.py            # run all three examples into examples_check/ and check
    python examples/check_examples.py --keep     # keep the run folders (open their report.html)

Needs MicroFlow installed and `microflow setup` done once (the GTDB reference). Takes about a
minute. Every check prints PASS or FAIL; the script exits with status 1 if any check fails.
The last check compares the selected clades and their effect sizes with the reference outputs of
version 2.1.1 in examples/expected/ (written by scripts/validation/make_example_expected.py).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PERIODONTAL = {
    "g__Fusobacterium",
    "g__Gemella",
    "g__Parvimonas",
    "g__Peptostreptococcus",
    "g__Porphyromonas",
}
BUTYRATE = ("g__Faecalibacterium", "g__Roseburia", "g__Agathobacter")
EXAMPLES = {
    # name: (input, extra conversion step, sample sheet / design folder)
    "toy_metaphlan4": ("toy/profiles_metaphlan4_merged.tsv", None, "toy"),
    "toy_gtdb_lineages": ("toy/profiles_gtdb_lineages.tsv", None, "toy"),
    "toy_16s_silva": ("toy_16s/asv_table.tsv", "toy_16s/taxonomy.tsv", "toy_16s"),
}


def microflow(*args: str) -> subprocess.CompletedProcess:
    exe = shutil.which("microflow")
    if exe is None:
        sys.exit(
            "The 'microflow' command was not found: install MicroFlow first (pip install microflow-bio)."
        )
    return subprocess.run([exe, *args], capture_output=True, text=True)


def compare_expected(name: str, taxa: pd.DataFrame) -> tuple[str, bool, str]:
    """Same TreeBH-selected clades as the 2.1.1 reference, and effect sizes within 1e-4."""
    ref_f = HERE / "expected" / name / "taxa_selected_treebh.tsv"
    if not ref_f.exists():
        return ("matches examples/expected", True, "no reference file, skipped")
    ref = pd.read_csv(ref_f, sep="\t").set_index("taxon")["net_mass_change"]
    got = taxa[taxa["treebh_selected"]].set_index("taxon")["net_mass_change"]
    missing, extra = set(ref.index) - set(got.index), set(got.index) - set(ref.index)
    common = ref.index.intersection(got.index)
    dmax = float((ref[common] - got[common]).abs().max()) if len(common) else 0.0
    ok = not missing and not extra and dmax < 1e-4
    return (
        "selected clades and effect sizes match examples/expected",
        ok,
        f"{len(got)} clades, {len(missing)} missing, {len(extra)} extra, max |diff| {dmax:.1e}",
    )


def checks(run: Path, name: str) -> list[tuple[str, bool, str]]:
    s = json.loads((run / "summary.json").read_text())["contrasts"]["CRC vs control"]
    cdir = next((run / "contrast").iterdir())
    taxa = pd.read_parquet(cdir / "taxa.parquet")
    mods = pd.read_parquet(cdir / "modules.parquet").set_index("module")
    sel = taxa[(taxa["rank"] == "genus") & taxa["treebh_selected"]]
    up = set(sel.loc[sel["net_mass_change"] > 0, "taxon"])
    net = taxa.set_index("taxon")["net_mass_change"]
    out = [
        ("120 samples analysed", s["n_samples"] == 120, str(s["n_samples"])),
        (
            "overall difference found (combined p <= 0.01)",
            s["p_omnibus_combined"] <= 0.01,
            str(s["p_omnibus_combined"]),
        ),
        (
            "genera selected as higher in CRC = the 5 planted periodontal genera",
            up == PERIODONTAL,
            ", ".join(sorted(up)),
        ),
        (
            "butyrate producers lower in CRC",
            all(net.get(g, 0) < 0 for g in BUTYRATE),
            ", ".join(f"{g} {net.get(g, float('nan')):+.4f}" for g in BUTYRATE),
        ),
        ("Prevotella (batch in one study only) not called higher", "g__Prevotella" not in up, ""),
        (
            "periodontal module clearly higher (t > 20)",
            mods.loc["oral_periodontal", "t"] > 20,
            f"t = {mods.loc['oral_periodontal', 't']:.1f}",
        ),
        (
            "no dispersion warning (ratio 0.5-2)",
            0.5 < s["dispersion_ratio_case_vs_control"] < 2,
            f"{s['dispersion_ratio_case_vs_control']:.2f}",
        ),
        (
            "no technical-signal flags",
            s.get("n_possible_technical", 0) == 0,
            str(s.get("n_possible_technical")),
        ),
        compare_expected(name, taxa),
        (
            "report written",
            (run / "report.html").stat().st_size > 100_000,
            f"{(run / 'report.html').stat().st_size // 1000} kB",
        ),
    ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples_check")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    failed = 0
    for name, (inp, tax, folder) in EXAMPLES.items():
        print(f"\n== {name}")
        profile = HERE / inp
        if tax:
            conv = out / f"{name}_profiles.tsv"
            r = microflow("convert", str(profile), "--taxonomy", str(HERE / tax), "-o", str(conv))
            ok = r.returncode == 0
            print(f"  {'PASS' if ok else 'FAIL'}  microflow convert")
            if not ok:
                print(r.stdout[-2000:], r.stderr[-2000:])
                failed += 1
                continue
            profile = conv
        run = out / name
        shutil.rmtree(run, ignore_errors=True)
        r = microflow(
            "analyze",
            str(profile),
            "--metadata",
            str(HERE / folder / "samples.csv"),
            "--design",
            str(HERE / folder / "design.toml"),
            "--out",
            str(run),
        )
        if r.returncode != 0:
            print("  FAIL  microflow analyze\n", r.stdout[-2000:], r.stderr[-2000:])
            failed += 1
            continue
        print("  PASS  microflow analyze")
        for label, ok, detail in checks(run, name):
            failed += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
    if not a.keep:
        shutil.rmtree(out, ignore_errors=True)
    print("\nAll checks passed." if not failed else f"\n{failed} check(s) failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
