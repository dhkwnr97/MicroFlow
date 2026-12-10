"""Build (and cache) the combined GTDB r226 reference: bac120 + ar53 joined at a synthetic root.

Usage: python scripts/data/01_build_reference_r226.py [--data microflow_data]
Prints tip/edge counts for the record (PRD T1.1).
"""

import argparse
import os

from microflow.api import load_reference

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="microflow_data")
a = ap.parse_args()
os.environ["MICROFLOW_DATA"] = a.data
ref = load_reference()
t = ref.tree
print(
    f"release {ref.release}: {t.n_nodes} nodes, {t.n_tips} tips, {len(ref.species_rep)} species representatives"
)
