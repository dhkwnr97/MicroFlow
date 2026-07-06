# scripts/input/download_gmrepo_ibd.py

import pandas as pd
import requests

BASE = "https://gmrepo.humangut.info/api"

IBD_MESH = {"IBD": "D015212", "CD": "D003424", "UC": "D003093", "HC": "D006262"}


def get_runs_by_mesh(mesh_id: str, page_size: int = 500) -> list:
    url = f"{BASE}/getRunsByPhenotype/"  # trailing slash 필수

    r = requests.post(
        url,
        json={
            "mesh_id": mesh_id,
            "pageindex": 0,
            "pagesize": page_size,
        },
        timeout=30,
        headers={
            "Accept": "application/json",
            "User-Agent": "MicroFlow/0.1",
        },
    )

    print("status:", r.status_code)
    print("content-type:", r.headers.get("Content-Type"))
    print("body head:", r.text[:300])

    r.raise_for_status()
    return r.json().get("runs", [])


# 16S 런만 필터: sequencing_type == "16S"
all_runs = []
for disease, mesh in IBD_MESH.items():
    runs = get_runs_by_mesh(mesh)
    for run in runs:
        run["disease_label"] = disease
    all_runs.extend(runs)

df = pd.DataFrame(all_runs)
df_16s = df[df["sequencing_type"] == "16S"]
df_16s.to_parquet("data/raw/16s/gmrepo/runs_index.parquet", index=False)
print(
    f"16S runs: {len(df_16s)} (IBD: {sum(df_16s.disease_label != 'HC')}, HC: {sum(df_16s.disease_label == 'HC')})"
)
