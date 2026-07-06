import numpy as np
import pandas as pd
from pathlib import Path
from skbio import TreeNode

from microflow.engine.ingest import align_to_tree

tree_path = Path("data/processed/gtdb_tree/gtdb_bac120_species.nwk")
out_root = Path("data/processed/gmrepo_gtdb_species_v1")

long_ab = pd.read_csv(out_root / "abundance.tsv", sep="\t")

wide_ab = (
    long_ab
    .pivot_table(
        index="sample_id",
        columns="feature_id",
        values="count",
        aggfunc="sum",
        fill_value=0,
    )
)

wide_ab = wide_ab.loc[:, wide_ab.sum(axis=0) > 0]

newick = tree_path.read_text()
tree = TreeNode.read([newick])
tree_tips = {str(t.name) for t in tree.tips()}

placed_cols = [c for c in wide_ab.columns if str(c) in tree_tips]
unplaced_cols = [c for c in wide_ab.columns if str(c) not in tree_tips]

total_mass = wide_ab.sum(axis=1)
placed_mass = wide_ab[placed_cols].sum(axis=1)

qc = pd.DataFrame({
    "sample_id": wide_ab.index.astype(str),
    "total_mass": total_mass.to_numpy(),
    "placed_mass": placed_mass.to_numpy(),
})
qc["placed_fraction"] = qc["placed_mass"] / qc["total_mass"]

zero_placed = qc.loc[qc["placed_mass"] <= 0, "sample_id"].tolist()

print("=" * 80)
print("[placement QC]")
print("=" * 80)
print("wide_ab shape:", wide_ab.shape)
print("placed feature columns:", len(placed_cols))
print("unplaced feature columns:", len(unplaced_cols))
print("samples:", wide_ab.shape[0])
print("samples with placed_mass == 0:", len(zero_placed))
print("zero-placed samples:", zero_placed)

print()
print("[placed_fraction summary]")
print(qc["placed_fraction"].describe(percentiles=[0.01, 0.05, 0.10, 0.25, 0.5]).to_string())

qc_path = out_root / "placement_qc_per_sample.tsv"
qc.to_csv(qc_path, sep="\t", index=False)
print()
print("wrote:", qc_path)

if zero_placed:
    z = long_ab[long_ab["sample_id"].astype(str).isin(zero_placed)].copy()
    z_path = out_root / "zero_placed_samples_long_abundance.tsv"
    z.to_csv(z_path, sep="\t", index=False)

    print()
    print("[zero-placed sample feature examples]")
    for sid, sub in z.groupby("sample_id"):
        print(f"\n{sid}")
        print(
            sub.sort_values("count", ascending=False)
               .head(20)
               .to_string(index=False)
        )
    print()
    print("wrote:", z_path)

# Drop only samples with zero mass over placed GTDB features.
keep_samples = qc.loc[qc["placed_mass"] > 0, "sample_id"].astype(str)
wide_keep = wide_ab.loc[wide_ab.index.astype(str).isin(set(keep_samples))].copy()

print()
print("=" * 80)
print("[align_to_tree after dropping zero-placed samples]")
print("=" * 80)
print("wide_keep shape:", wide_keep.shape)
print("dropped samples:", wide_ab.shape[0] - wide_keep.shape[0])

aligned = align_to_tree(
    wide_keep,
    newick,
    tree_identity="GTDB latest",
)

row_sums = aligned.abundance.sum(axis=1)
if hasattr(row_sums, "A1"):
    row_sums = row_sums.A1
else:
    row_sums = np.asarray(row_sums).ravel()

print()
print("[aligned]")
print(f"Placement failure rate: {aligned.qc.placement_failure_rate:.1%}")
print(f"Placed features: {aligned.qc.n_placed_features}")
print(f"Aligned samples: {len(aligned.sample_ids)}")
print(f"Aligned matrix shape: {aligned.abundance.shape}")
print("Rows sum to 1:", bool(np.allclose(row_sums, 1.0, atol=1e-9)))
