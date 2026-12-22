"""Exploratory r226 genus profiles. Run from repository root."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

raw = Path("microflow_data/raw")
root = raw / "metalog"
extended = "--extended" in sys.argv
out = Path("runs/v220_extended" if extended else "runs/v220_exploratory")
out.mkdir(exist_ok=True)


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        yield from csv.DictReader(f, delimiter="\t")


studies = {}
with open("docs/v2/prereg/prereg_split.tsv", encoding="utf8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        for d in (
            [
                "Crohn's disease",
                "ulcerative colitis",
                "Clostridium difficile infection",
                "type 2 diabetes",
            ]
            if extended
            else ["colorectal cancer", "Parkinson's disease"]
        ):
            if d in r["diseases"]:
                studies.setdefault(r["study_code"], []).append(d)
if not extended:
    studies = {k: v[0] for k, v in studies.items()}
series = ["Lloyd-Price_2019_HMP2IBD", "Mars_2020_IBS", "Yaffe_2025_longitudinal_antibiotic"]
meta = {}
if extended:
    series = []
for r in rows(next(root.glob("*/*core_wide*gz"))):
    k = r["study_code"]
    if k not in studies and k not in series:
        continue
    if r["environment_material"] != "fecal material [ENVO:00002003]" or not r["subject_id"]:
        continue
    if (
        r["age_years"]
        and float(r["age_years"]) < 18
        or any(i in r["age_category"] for i in ["baby", "child", "adolescent"])
    ):
        continue
    t = float(r["timepoint"]) if r["timepoint"] else None
    if k in series and t is None:
        continue
    meta[r["sample_alias"]] = [k, r["subject_id"], t, r["subject_disease_status"]]
runs = defaultdict(set)
for r in rows(next(root.glob("sequencing*gz"))):
    if r["kind"] == "run" and r["sample_alias"] in meta and r["external_id"]:
        runs[r["sample_alias"]].add(r["external_id"])
seen = set()
for a in sorted(meta):
    if seen & runs[a]:
        del meta[a]
    else:
        seen.update(runs[a])
tax = {}
for file in sorted(raw.glob("Meta*/metaphlan/utils/*SGB2GTDB_r226.tsv")):
    for line in file.open(encoding="utf8"):
        key, lin = line.strip().split("\t")
        tax[key.removesuffix("_group")] = lin.split(";")[4:6]
x = defaultdict(lambda: defaultdict(float))
total = defaultdict(float)
with gzip.open(
    next(root.glob("Taxonomic_Profiles/human_metaphlan4_2*gz")), "rt", encoding="utf8"
) as f:
    next(f)
    for line in f:
        a, j, val = line.rstrip().split("\t")
        if a not in meta or not j.startswith("t__"):
            continue
        total[a] += float(val)
        pair = tax.get(j[3:].removesuffix("_group"))
        if pair and len(pair) == 2 and len(pair[1]) > 3:
            x[a][";".join(pair)] += float(val)
data = []
ids = {}
for a, (k, i, t, d) in meta.items():
    mass = sum(x[a].values())
    if not mass or mass < 0.5 * total[a]:
        continue
    data.append(
        [
            k,
            ids.setdefault((k, i), len(ids)),
            t,
            d,
            mass / total[a],
            {j: v / mass for j, v in x[a].items()},
        ]
    )
print(len(meta), len(data), len(studies), len(ids))
(out / "profiles.json").write_text(json.dumps([studies, series, data]), encoding="utf8")
