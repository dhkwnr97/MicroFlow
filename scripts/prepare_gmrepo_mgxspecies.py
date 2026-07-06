import pandas as pd
from pathlib import Path

mp_path = Path("data/raw/16s/gmrepo/metadata/gmrepo_microflow_ibd_control_mapping.tsv")
out = Path("data/processed/gmrepo_mgx_species_v1")
out.mkdir(parents=True, exist_ok=True)

mp = pd.read_csv(mp_path, sep="\t", dtype=str)

label_map = {
    "CD": "ibd",
    "UC": "ibd",
    "HealthyControl": "healthy",
}

mgx = mp[
    (mp["experiment_type"] == "Metagenomics")
    & (mp["microflow_label"].isin(label_map))
].copy()

mgx["Disease"] = mgx["microflow_label"].map(label_map)
mgx["Cohort"] = "gmrepo_mgx"

# one row per sample_id
cols = ["sample_id", "Disease", "Cohort"]
for c in ["country", "sex", "age", "bmi"]:
    if c in mgx.columns:
        cols.append(c)

md = mgx[cols].drop_duplicates("sample_id").copy()
md.to_csv(out / "metadata.csv", index=False)

print("metagenomics selected rows:", len(mgx))
print("metadata samples:", md["sample_id"].nunique())
print(md["Disease"].value_counts())
print("wrote:", out / "metadata.csv")