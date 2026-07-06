r"""Statistical cutoff for "how many ranked edges matter" (the fig3 elbow).

``fig3_decomposition.png`` plots the cumulative tree-Wasserstein contribution
``sum_e w_e`` (``w_e = b_e |f_e|``) as edges are added in rank order. The curve is
concave-increasing and saturates at the total ``W1`` -- exactly like a PCA scree
plot. This script finds the **knee** of that curve (the point of diminishing
returns) so MicroFlow can report:

    "for this dataset the top-K ranked edges carry the important contribution."

Primary method: **Kneedle** (Satopaa et al. 2011) -- the standard, parameter-free
knee detector. On the normalised cumulative curve it returns the rank maximising
the vertical distance to the y=x chord, i.e. where adding more edges stops buying
much W1. Cross-checks reported alongside: the user's discrete **second-difference**
(max-deceleration / curvature) point, and the ranks reaching 50/80/90/95 % of W1.

Pure numpy + pandas (core deps). Read-only: it never edits the run's files.

Usage:
    uv run python scripts/edge_rank_cutoff.py \
        --flow runs/crc_shotgun_multistudy_v1_pilot/transport_flow.parquet
    # optional: restrict to FDR-significant edges before ranking
    uv run python scripts/edge_rank_cutoff.py --flow <...>.parquet --q-max 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def kneedle_concave_increasing(y_cum_frac: np.ndarray) -> int:
    r"""Kneedle knee index (0-based) for a normalised, concave-increasing curve.

    ``y_cum_frac`` is the cumulative fraction in [0, 1] over ranks 1..N. We
    normalise x to [0, 1], form the difference ``d = y_norm - x_norm`` (distance
    above the diagonal chord), and return ``argmax(d)`` -- the canonical Kneedle
    knee for a concave/increasing curve.
    """
    n = y_cum_frac.shape[0]
    if n <= 2:
        return n - 1
    x_norm = np.linspace(0.0, 1.0, n)
    diff = y_cum_frac - x_norm
    return int(np.argmax(diff))


def main() -> int:
    ap = argparse.ArgumentParser(description="Knee/elbow cutoff on the W1 decomposition (fig3).")
    ap.add_argument("--flow", required=True, help="transport_flow.parquet from a *_pilot run.")
    ap.add_argument("--q-max", type=float, default=None,
                    help="if set, rank only edges with BH q <= this (default: all edges).")
    ap.add_argument("--out", default=None, help="output JSON (default: <flow dir>/edge_rank_cutoff.json).")
    args = ap.parse_args()

    flow_path = Path(args.flow)
    df = pd.read_parquet(flow_path)
    if args.q_max is not None and "bh_q" in df.columns:
        df = df[df["bh_q"] <= args.q_max]
    df = df.sort_values("w_e", ascending=False).reset_index(drop=True)

    w = df["w_e"].to_numpy(dtype=np.float64)
    n = w.shape[0]
    if n == 0:
        raise SystemExit("[cutoff] no edges to rank (check --q-max).")
    total = float(w.sum())
    cum_frac = np.cumsum(w) / total  # concave-increasing, ends at 1.0

    # (1) Kneedle knee (primary)
    knee_idx = kneedle_concave_increasing(cum_frac)
    k_knee = knee_idx + 1

    # (2) user's discrete 2nd-difference: max curvature (most negative Δ²) of the
    #     cumulative curve = the sharpest deceleration ("두 번 미분 ≈ 0/극값").
    if n >= 3:
        d2 = np.diff(cum_frac, n=2)          # length n-2, indices map to ranks 2..n-1
        k_curv = int(np.argmin(d2)) + 2       # +2: first valid 2nd-diff is at rank 2
    else:
        k_curv = n

    # (3) cumulative-coverage cross-checks
    def rank_for(frac: float) -> int:
        return int(np.searchsorted(cum_frac, frac) + 1)

    k50, k80, k90, k95 = (rank_for(f) for f in (0.50, 0.80, 0.90, 0.95))
    n_sig = int((df["bh_q"] < 0.05).sum()) if "bh_q" in df.columns else None
    sig_in_topk = (
        int((df.iloc[:k_knee]["bh_q"] < 0.05).sum()) if "bh_q" in df.columns else None
    )

    report = {
        "flow_file": str(flow_path),
        "n_edges_ranked": n,
        "q_max_filter": args.q_max,
        "total_w1": total,
        "knee_kneedle": {"k": k_knee, "cum_w1_fraction": float(cum_frac[knee_idx])},
        "knee_curvature_2nd_diff": {"k": k_curv, "cum_w1_fraction": float(cum_frac[k_curv - 1])},
        "ranks_for_cumulative_w1": {"50pct": k50, "80pct": k80, "90pct": k90, "95pct": k95},
        "fdr_significant_edges_q<0.05": n_sig,
        "fdr_significant_within_topk_knee": sig_in_topk,
        "top_k_clades": df.iloc[:k_knee][
            [c for c in ("clade_name", "clade_label", "direction", "w_e", "bh_q") if c in df.columns]
        ].to_dict(orient="records"),
    }

    out = Path(args.out) if args.out else flow_path.with_name("edge_rank_cutoff.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"[cutoff] ranked {n} edges; total W1={total:.4f}")
    print(f"[cutoff] Kneedle knee      : top-{k_knee} edges carry "
          f"{cum_frac[knee_idx]:.1%} of W1  <- MicroFlow's recommended cutoff")
    print(f"[cutoff] 2nd-diff curvature: top-{k_curv} edges ({cum_frac[k_curv-1]:.1%} of W1)")
    print(f"[cutoff] coverage ranks    : 50%@{k50}  80%@{k80}  90%@{k90}  95%@{k95}")
    if n_sig is not None:
        print(f"[cutoff] FDR q<0.05 edges  : {n_sig} total; {sig_in_topk} within the top-{k_knee} knee")
    print(f"[cutoff] wrote {out}")
    print(f"[interp] => MicroFlow judges the top-{k_knee} ranked lineages as the important "
          f"contributors to the health<->disease shift for this dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
