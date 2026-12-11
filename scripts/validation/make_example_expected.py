"""Write examples/expected/<example>/ from a `check_examples.py --keep` output folder.

python scripts/validation/make_example_expected.py examples_check examples/expected
"""

import glob
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

src, E = Path(sys.argv[1]), Path(sys.argv[2])
KEYS = [
    "n_samples",
    "p_omnibus",
    "p_omnibus_rank",
    "p_omnibus_combined",
    "alpha",
    "fdr",
    "n_edges_q05",
    "n_edges_q05_rank",
    "n_taxa_treebh",
    "dispersion_ratio_case_vs_control",
    "n_possible_technical",
]
for name in ["toy_metaphlan4", "toy_gtdb_lineages", "toy_16s_silva"]:
    d = E / name
    d.mkdir(parents=True, exist_ok=True)
    s = json.load(open(src / name / "summary.json"))["contrasts"]["CRC vs control"]
    json.dump(
        {"microflow_version": "2.1.1", "contrast": "CRC vs control", **{k: s.get(k) for k in KEYS}},
        open(d / "summary_key_values.json", "w"),
        indent=1,
    )
    c = glob.glob(str(src / name / "contrast" / "*"))[0]
    t = pd.read_parquet(c + "/taxa.parquet")
    t = t[t.treebh_selected][
        ["taxon", "rank", "net_mass_change", "ci_low", "ci_high", "p", "n_tips"]
    ]
    t.sort_values("net_mass_change").round(6).to_csv(
        d / "taxa_selected_treebh.tsv", sep="\t", index=False
    )
    m = pd.read_parquet(c + "/modules.parquet")
    cols = [
        x
        for x in [
            "module",
            "n_tips",
            "net_influx",
            "ci_low",
            "ci_high",
            "t",
            "p",
            "z_rank",
            "rel_effect_rank",
        ]
        if x in m
    ]
    m[cols].round(6).to_csv(d / "modules.tsv", sep="\t", index=False)
shutil.copy(
    src / "toy_16s_silva_profiles_conversion_report.tsv",
    E / "toy_16s_silva" / "conversion_report.tsv",
)
print("ok")
