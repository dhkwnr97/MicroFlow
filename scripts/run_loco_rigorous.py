r"""Phase 1b — leakage-clean LOCO (refit DEBIAS-M + PhILR inside every fold).

Why
---
``run_ibd_pilot.py`` fits DEBIAS-M *once* (excluding a single ``--held-out``
cohort), so only that one fold's AUPRC is leakage-clean; every other fold in its
``[loco]`` table had its samples inside the bias-factor fit -> optimistic. For the
manuscript cross-cohort number, the batch correction must be blind to the held-out
cohort in **every** fold.

Estimand
--------
    E_c[ AUPRC( f_{D\c} , c ) ]   over held-out cohorts c,

the expected generalization to an unseen cohort when both the DEBIAS-M bias
factors and the classifier are fit on D \ c only. Anti-leakage rules enforced:
  * DEBIAS-M training_cohorts = cohorts \ {held-out}; frozen factors applied to the
    held-out cohort transductively (its labels never enter the fit);
  * PhILR balances recomputed on each fold's corrected table (per-sample transform,
    label-free basis from the tree -> no cross-sample leakage);
  * the cohort id is never a feature; only the held-out metric is reported.

AutoGluon uses the ``good_quality`` preset here (the manuscript setting), with a
RandomForest "strong simple baseline" row (Finding 1: classical baselines are hard
to beat on microbiome prediction, so this row is reported honestly, not hidden).

Usage
-----
    uv run python scripts/run_loco_rigorous.py \
        --data-root microflow_data \
        --cohort ibd_gtdb_country_loco_v1_nomissing_country \
        --tree microflow_data/processed/gtdb_tree/gtdb_bac120_species.nwk \
        --tree-identity "GTDB r232" \
        --group-column Disease --positive-label ibd --cohort-column country \
        --min-per-class 10 --time-limit 600 --seed 20260514
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from skbio import TreeNode
from sklearn.metrics import average_precision_score, roc_auc_score
from autogluon.tabular import TabularPredictor

from microflow.downstream import fit_autogluon, fit_random_forest
from microflow.engine import align_to_tree
from microflow.features import philr_balances
from microflow.preprocessing.debias_m import apply_debias_m, fit_debias_m


def _dedup_columns(cols: object) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for c in map(str, cols):
        if c in seen:
            seen[c] += 1
            out.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out


def _canonical_species(name: str) -> str:
    s = str(name).strip()
    if ";" in s:
        fields = [p.strip() for p in s.split(";")]
        species = [p for p in fields if p.startswith("s__")]
        s = species[0] if species else fields[-1]
    if s.startswith("s__"):
        s = s[3:]
    return s.strip().replace(" ", "_")


def main() -> int:
    ap = argparse.ArgumentParser(description="Leakage-clean LOCO (per-fold DEBIAS-M + good_quality).")
    ap.add_argument("--data-root", default="microflow_data")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--tree-identity", default="GTDB")
    ap.add_argument("--group-column", default="Disease")
    ap.add_argument("--positive-label", default="ibd")
    ap.add_argument("--cohort-column", default="country")
    ap.add_argument("--sample-id-column", default="sample_id")
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--min-placed-fraction", type=float, default=0.0,
        help="drop samples whose fraction of mass on tree-placed features is <= this "
             "(default 0.0 = drop only samples with zero placed mass).",
    )
    ap.add_argument("--time-limit", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20260514)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    proc = Path(args.data_root) / "processed" / args.cohort
    out = Path(args.out) if args.out else Path("runs") / f"{args.cohort}_loco_rigorous"
    out.mkdir(parents=True, exist_ok=True)

    ab_path = next(p for p in (proc / "abundance.parquet", proc / "abundance.tsv") if p.exists())
    abundance = pd.read_parquet(ab_path) if ab_path.suffix == ".parquet" else pd.read_csv(ab_path, sep="\t", index_col=0)
    abundance.columns = [_canonical_species(c) for c in abundance.columns]
    metadata = pd.read_csv(proc / "metadata.csv").set_index(args.sample_id_column)

    newick = Path(args.tree).read_text()
    tree_tips = {str(t.name) for t in TreeNode.read([newick]).tips()}
    placed_cols = [c for c in abundance.columns if str(c) in tree_tips]
    total_mass = abundance.sum(axis=1)
    placed_mass = abundance[placed_cols].sum(axis=1) if placed_cols else pd.Series(0.0, index=abundance.index)
    placed_fraction = (placed_mass / total_mass.where(total_mass > 0)).fillna(0.0)
    keep = (placed_mass > 0) & (placed_fraction > args.min_placed_fraction)
    n_drop = int((~keep).sum())
    if n_drop:
        examples = list(map(str, abundance.index[~keep][:5]))
        print(f"[qc] dropping {n_drop}/{len(abundance)} sample(s) with placed-mass fraction <= "
              f"{args.min_placed_fraction:g} (e.g. {examples})")
    abundance = abundance.loc[keep]
    if abundance.empty:
        raise SystemExit(
            "[qc] no samples survive placement filtering -- check feature-id <-> tree-leaf naming "
            "(canonical species labels must match GTDB tips) or lower --min-placed-fraction."
    )
    aligned = align_to_tree(abundance, newick, tree_identity=args.tree_identity)
    sids = list(aligned.sample_ids)
    meta = metadata.reindex(sids)
    cohorts = meta[args.cohort_column].astype(str).to_numpy()
    disease = meta[args.group_column].astype(str).to_numpy()
    leaf_ids = list(aligned.tree.leaf_ids)
    pruned_newick = aligned.pruned_newick
    labels = tuple(sorted(set(disease)))
    pos = args.positive_label
    pos_idx = labels.index(pos)
    print(f"[load] aligned {aligned.abundance.shape}; placement_failure={aligned.qc.placement_failure_rate:.1%}")

    # valid held-out folds: both classes present with >= min-per-class each
    valid = [
        c for c in np.unique(cohorts)
        if (disease[cohorts == c] == pos).sum() >= args.min_per_class
        and (disease[cohorts == c] != pos).sum() >= args.min_per_class
    ]
    print(f"[loco] valid held-out cohorts ({len(valid)}): {valid}")

    rows: list[dict[str, object]] = []
    for held in valid:
        te = cohorts == str(held)
        tr = ~te
        train_cohorts = tuple(str(c) for c in np.unique(cohorts[tr]))
        model = fit_debias_m(aligned.abundance, cohorts, training_cohorts=train_cohorts, feature_ids=leaf_ids)
        assert model.excludes(str(held)), f"LEAKAGE: {held} in DEBIAS-M training set"
        corrected = apply_debias_m(model, aligned.abundance, cohorts)

        philr = philr_balances(pd.DataFrame(corrected, index=sids, columns=leaf_ids), pruned_newick)
        X = philr.to_frame()

        n_dup = len(X.columns) - X.columns.nunique()
        X.columns = _dedup_columns(X.columns)
        print(f"[philr] held-out={held} balances={X.shape[1]} duplicated_ids={n_dup}")

        # AutoGluon good_quality (manuscript preset); index proba by class name (robust)
        train_df = X.iloc[tr].copy()
        train_df[args.group_column] = disease[tr]
        ag = fit_autogluon(train_df, label=args.group_column, time_limit=args.time_limit).classifier
        proba = ag.predict_proba(X.loc[te])
        ag_labels = list(ag.class_labels)
        ag_pos = proba[:, ag_labels.index(pos)]

#        # AutoGluon diagnostic mode: GBM only + medium_quality to avoid the full good_quality stack OOMing
#        train_df = X.iloc[tr].copy()
#        train_df[args.group_column] = disease[tr]
#        ag = TabularPredictor(
#            label=args.group_column,
#            eval_metric="average_precision",
#        ).fit(
#            train_data=train_df,
#            hyperparameters={"GBM": {}},
#            presets="medium_quality",
#            time_limit=args.time_limit,
#        )
#        ag_pos = np.asarray(ag.predict_proba(X.iloc[te])[pos], dtype=np.float64)

        # RandomForest baseline (proba aligned to `labels`)
        y_int = np.array([labels.index(v) for v in disease])
        rf = fit_random_forest(X.iloc[tr], y_int[tr], class_labels=labels, seed=args.seed)
        rf_pos = np.asarray(rf.predict_proba(X.iloc[te]), dtype=np.float64)[:, pos_idx]

        y_bin = (disease[te] == pos).astype(int)
        base = float(y_bin.mean())
        ag_ap = float(average_precision_score(y_bin, ag_pos))
        rf_ap = float(average_precision_score(y_bin, rf_pos))
        # AUROC is base-rate-independent -> directly comparable to the cross-cohort
        # microbiome literature (mostly reported as AUROC, ~0.77 for IBD external
        # validation). Both classes are guaranteed present in every valid fold
        # (>= --min-per-class each), so roc_auc_score is always well-defined here.
        ag_roc = float(roc_auc_score(y_bin, ag_pos))
        rf_roc = float(roc_auc_score(y_bin, rf_pos))
        rows.append({
            "held_out": str(held), "n_test": int(te.sum()), "base_rate": base,
            "auprc_autogluon": ag_ap, "auprc_rf": rf_ap,
            "auroc_autogluon": ag_roc, "auroc_rf": rf_roc,
            "lift_ag_over_base": ag_ap / base if base > 0 else float("nan"),
        })
        print(f"       {str(held):>26}: AUPRC AG={ag_ap:.3f} RF={rf_ap:.3f} | "
              f"AUROC AG={ag_roc:.3f} RF={rf_roc:.3f} | base={base:.3f} n={int(te.sum())}")

    # weighted summary (weight by held-out n) + macro mean
    df = pd.DataFrame(rows)
    w = df["n_test"].to_numpy(dtype=float)
    macro_ag, macro_rf = df["auprc_autogluon"].mean(), df["auprc_rf"].mean()
    wmean_ag = float(np.average(df["auprc_autogluon"], weights=w))
    wmean_rf = float(np.average(df["auprc_rf"], weights=w))
    macro_ag_roc, macro_rf_roc = df["auroc_autogluon"].mean(), df["auroc_rf"].mean()
    wmean_ag_roc = float(np.average(df["auroc_autogluon"], weights=w))
    wmean_rf_roc = float(np.average(df["auroc_rf"], weights=w))
    print(f"\n[summary] folds={len(df)}  AUPRC AutoGluon macro={macro_ag:.3f} (n-weighted {wmean_ag:.3f})  "
          f"|  RF macro={macro_rf:.3f} (n-weighted {wmean_rf:.3f})")
    print(f"[summary] AUROC AutoGluon macro={macro_ag_roc:.3f} (n-weighted {wmean_ag_roc:.3f})  "
          f"|  RF macro={macro_rf_roc:.3f} (n-weighted {wmean_rf_roc:.3f})  "
          f"<- base-rate-independent; compare to cross-cohort literature (~0.77 IBD)")
    print("[summary] report AUPRC alongside per-fold base rates; AUPRC is judged vs base rate, not 0.5.")

    df.to_csv(out / "loco_rigorous_auprc.csv", index=False)
    (out / "loco_rigorous_summary.json").write_text(json.dumps({
        "estimand": "E_c[ AUPRC( f_{D\\c}, c ) ], per-fold DEBIAS-M (leakage-clean)",
        "autogluon_preset": "good_quality", "folds": rows,
        "macro_auprc_autogluon": macro_ag, "macro_auprc_rf": macro_rf,
        "nweighted_auprc_autogluon": wmean_ag, "nweighted_auprc_rf": wmean_rf,
        "macro_auroc_autogluon": macro_ag_roc, "macro_auroc_rf": macro_rf_roc,
        "nweighted_auroc_autogluon": wmean_ag_roc, "nweighted_auroc_rf": wmean_rf_roc,
    }, indent=2))
    print(f"[done] {out}/loco_rigorous_auprc.csv + loco_rigorous_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
