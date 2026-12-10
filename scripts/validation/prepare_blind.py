"""Prepare blinded datasets for the end-to-end validation (docs/v2/validation/EXPECTATIONS.md).

For each public source: balance groups within study (equal case/control counts by random
subsampling, so group sizes reveal nothing), then emit two versions - true labels and labels
permuted within study.  Each version gets a random code, groups are recoded A/B with a random
choice of which is the case group, samples are renamed S0001..., studies study1...
The key goes to <out>/.key.json; only its SHA-256 is printed.  Do not open the key before the
calls are recorded in BLIND_LOG.md.

Usage: python scripts/validation/prepare_blind.py --raw microflow_data/raw --out runs/blind
       python scripts/validation/prepare_blind.py --round 2 --out runs/blind_r2
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
import pandas as pd

MMC = "microbiome-metabolome-curated-data-main/data/processed_data"


def balance(meta: pd.DataFrame, rng, min_n: int = 5) -> pd.DataFrame:
    keep = []
    for _, g in meta.groupby("study"):
        a, b = g[g.case == 1], g[g.case == 0]
        n = min(len(a), len(b))
        if n < min_n:
            continue
        keep += list(rng.choice(a.index, n, replace=False)) + list(
            rng.choice(b.index, n, replace=False)
        )
    return meta.loc[sorted(keep)]


def src_cmd(raw: Path, name: str, case: str):
    m = (
        pd.read_csv(raw / f"cmd/{name}_metadata.csv")
        if name == "cmd_ibd"
        else pd.read_csv(raw / f"cmd_crc/{name}_metadata.csv")
    )
    m = m.set_index("sample_id")
    meta = pd.DataFrame(
        {"case": (m.study_condition == case).astype(int), "study": m.study_name}, index=m.index
    )
    meta = meta[m.study_condition.isin([case, "control"])]
    path = raw / ("cmd" if name == "cmd_ibd" else "cmd_crc") / f"{name}_counts_species.tsv"
    prof = pd.read_csv(path, sep="\t", index_col=0)
    return meta, prof, "features_x_samples"


def src_mmc(raw: Path, ds: str, case_groups: list[str], control: str = "Control"):
    m = pd.read_csv(raw / MMC / ds / "metadata.tsv", sep="\t").set_index("Sample")
    m = m[m["Study.Group"].isin(case_groups + [control])]
    study = pd.Series([s.split(".")[0] if "." in s else "s1" for s in m.index], index=m.index)
    if ds.startswith("FRANZOSA"):
        study = pd.Series(
            ["PRISM" if s.startswith("PRISM") else "NL" for s in m.index], index=m.index
        )
    meta = pd.DataFrame({"case": m["Study.Group"].isin(case_groups).astype(int), "study": study})
    prof = pd.read_csv(raw / MMC / ds / "species.tsv", sep="\t", index_col=0)
    return meta, prof, "samples_x_features"


def src_mmc_single(
    raw: Path,
    ds: str,
    case_groups: list[str],
    control: str,
    *,
    table: str = "species.tsv",
    baseline: bool = False,
):
    """A single-centre curated source: one study, optionally the time-point-0 sample per subject."""
    m = pd.read_csv(raw / MMC / ds / "metadata.tsv", sep="\t", dtype={"Timepoint": str})
    m = m[m["Study.Group"].isin(case_groups + [control])]
    if baseline:
        m = m[m["Timepoint"] == "0"]
    m = m.drop_duplicates("Subject").set_index("Sample")
    meta = pd.DataFrame(
        {"case": m["Study.Group"].isin(case_groups).astype(int), "study": "s1"}, index=m.index
    )
    prof = pd.read_csv(raw / MMC / ds / table, sep="\t", index_col=0)
    return meta, prof, "samples_x_features"


def src_round3(raw: Path, ds: str):
    """Round-3 sources (EXPECTATIONS_ROUND3.md): genus tables with their own strata."""
    m = (
        pd.read_csv(raw / MMC / ds / "metadata.tsv", sep="\t")
        .drop_duplicates("Subject")
        .set_index("Sample")
    )
    if ds == "SINHA_CRC_2016":
        case = m["Study.Group"].astype(int)
        study = np.select([m.hosp1 == 1, m.hosp2 == 1], ["h1", "h2"], "h0")
    elif ds == "JACOBS_IBD_FAMILIES_2016":
        case = m["Study.Group"].isin(["CD", "UC"]).astype(int)
        study = m["Family_ID"].astype(str).to_numpy()
    else:  # KANG_AUTISM_2017
        case = m["Study.Group"].str.strip().eq("Autistic").astype(int)
        study = "s1"
    meta = pd.DataFrame({"case": case.to_numpy(), "study": study}, index=m.index)
    prof = pd.read_csv(raw / MMC / ds / "genera.tsv", sep="\t", index_col=0)
    return meta, prof, "samples_x_features"


def src_hmp2(raw: Path):
    m = pd.read_csv(
        raw / "wgs_profiles/hmp2_ibdmdb/metadata/hmp2_metadata_2018-08-20.csv", low_memory=False
    )
    m = m[m.data_type == "metagenomics"].copy()
    m["sid"] = m["External ID"].str.replace(r"_P$", "", regex=True)
    with gzip.open(
        raw / "wgs_profiles/hmp2_ibdmdb/mgx/merged_taxonomy/taxonomic_profiles.tsv.gz", "rt"
    ) as fh:
        prof = pd.read_csv(fh, sep="\t", index_col=0)
    m = (
        m[m.sid.isin(prof.columns)]
        .sort_values(["Participant ID", "visit_num"])
        .drop_duplicates("Participant ID")
    )
    m = m.set_index("sid")
    meta = pd.DataFrame({"case": m.diagnosis.isin(["CD", "UC"]).astype(int), "study": m.site_name})
    return meta, prof, "metaphlan2_merged"


def write(prof, layout, meta, out: Path, rename: dict, study_codes: dict):
    out.mkdir(parents=True, exist_ok=True)
    md = pd.DataFrame(
        {
            "sample_id": [rename[s] for s in meta.index],
            "group": meta.group.values,
            "study": [study_codes[s] for s in meta.study],
        }
    )
    md.sample(frac=1, random_state=0).to_csv(out / "metadata.csv", index=False)
    if layout == "samples_x_features":
        p = prof.loc[meta.index]
        p = p.loc[:, (p > 0).any(axis=0)]
        p.index = [rename[s] for s in p.index]
        p.index.name = "Sample"
        p.to_csv(out / "profile.tsv", sep="\t")
    else:
        p = prof[list(meta.index)]
        p = p.loc[(p > 0).any(axis=1)]
        p.columns = [rename[s] for s in p.columns]
        if layout == "metaphlan2_merged":
            p.index.name = "#SampleID"
        p.to_csv(out / "profile.tsv", sep="\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="microflow_data/raw")
    ap.add_argument("--out", default="runs/blind")
    ap.add_argument("--round", type=int, default=1, choices=[1, 2, 3])
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    rng = np.random.default_rng(secrets.randbits(64))
    if a.round == 2:  # docs/v2/validation/EXPECTATIONS_ROUND2.md
        sources = {
            "Erawijantari2020_gastrectomy": src_mmc_single(
                raw, "ERAWIJANTARI_GASTRIC_CANCER_2020", ["Gastrectomy"], "Healthy"
            ),
            "Kim2020_CRC_16S": src_mmc_single(
                raw, "KIM_ADENOMAS_2020", ["Carcinoma"], "Control", table="genera.tsv"
            ),
            "Mars2020_IBS": src_mmc_single(raw, "MARS_IBS_2020", ["C", "D"], "H", baseline=True),
        }
    elif a.round == 3:  # docs/v2/validation/EXPECTATIONS_ROUND3.md
        sources = {
            "Sinha2016_CRC_16S": src_round3(raw, "SINHA_CRC_2016"),
            "Jacobs2016_IBD_families_16S": src_round3(raw, "JACOBS_IBD_FAMILIES_2016"),
            "Kang2018_autism_16S": src_round3(raw, "KANG_AUTISM_2017"),
        }
    else:
        sources = None
    sources = sources or {
        "cMD3_CRC": src_cmd(raw, "cmd_crc", "CRC"),
        "cMD3_IBD": src_cmd(raw, "cmd_ibd", "IBD"),
        "Franzosa2019_IBD": src_mmc(raw, "FRANZOSA_IBD_2019", ["CD", "UC"]),
        "HMP2_IBD": src_hmp2(raw),
        "Wang2020_ESRD": src_mmc(raw, "WANG_ESRD_2020", ["ESRD"]),
    }
    versions = []
    for src, (meta, prof, layout) in sources.items():
        meta = balance(meta, rng, min_n=1 if src.startswith("Jacobs") else 5)
        for v in ("true", "permuted"):
            mm = meta.copy()
            if v == "permuted":
                for _, idx in mm.groupby("study").groups.items():
                    mm.loc[idx, "case"] = rng.permutation(mm.loc[idx, "case"].to_numpy())
            versions.append((src, v, mm, prof, layout))
    order = rng.permutation(len(versions))
    key = {}
    for k, i in enumerate(order):
        src, v, mm, prof, layout = versions[i]
        code = f"{'DRT'[a.round - 1]}{k + 1:02d}_" + secrets.token_hex(2)
        case_is = "A" if rng.random() < 0.5 else "B"
        ctrl = "B" if case_is == "A" else "A"
        mm = mm.assign(group=np.where(mm.case == 1, case_is, ctrl))
        rename = {s: f"S{j + 1:04d}" for j, s in enumerate(rng.permutation(mm.index))}
        studies = sorted(mm.study.unique())
        study_codes = {s: f"study{j + 1}" for j, s in enumerate(rng.permutation(studies))}
        write(prof, layout, mm, out / "data" / code, rename, study_codes)
        key[code] = {
            "source": src,
            "labels": v,
            "case_group": case_is,
            "n_per_group": int((mm.case == 1).sum()),
            "studies": {str(v2): str(k2) for k2, v2 in study_codes.items()},
        }
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(key, indent=2, sort_keys=True).encode()
    (out / ".key.json").write_bytes(blob)
    print("datasets:", sorted(key))
    print("key sha256:", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
