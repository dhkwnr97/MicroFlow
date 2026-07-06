r"""End-to-end IBD pilot (shotgun -> GTDB): the G0+G1 pipeline on real data.

Ties every public function together to prove the v6 pipeline computes on a real
processed cohort and emits artifacts + figures under a leakage-clean manifest:

    align_to_tree -> leakage-safe DEBIAS-M -> transport_biomarkers (+figures)
                  -> PhILR -> LOCO(AutoGluon + RandomForest) AUPRC
                  -> Mondrian cohort-conditional conformal (coverage + abstention)
                  -> UMAP map (+figure) -> manifest

Data assumptions (override via flags): ``data/processed/<cohort>/abundance.tsv``
is wide ``sample_id x species`` (or use --abundance-orientation features_rows to
transpose); ``metadata.csv`` has ``sample_id`` + the group/cohort columns.

Usage:
    uv run python scripts/run_ibd_pilot.py \
        --cohort gmrepo_v1 \
        --tree data/processed/gtdb_tree/gtdb_bac120_species.nwk \
        --tree-identity "GTDB r226" \
        --held-out HMP2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from skbio import TreeNode

from microflow.downstream import (
    abstention_curve,
    calibrate_mondrian,
    empirical_coverage,
    fit_autogluon,
    fit_random_forest,
    loco_cv,
    per_cohort_coverage,
    predict_mondrian_sets,
)
from microflow.engine import align_to_tree, transport_biomarkers, tree_wasserstein_matrix
from microflow.engine.clade_labels import clade_labels
from microflow.features import philr_balances
from microflow.manifest import write_manifest
from microflow.map.ordination import pcoa_panels, permanova_report
from microflow.preprocessing.debias_m import apply_debias_m, fit_debias_m
from microflow.reporting import figures_v6


def _dedup_columns(cols: object) -> list[str]:
    """Disambiguate duplicate column labels with a positional suffix.

    PhILR balance ids are the internal-node names of the (bifurcated) reference
    tree, which are NOT unique on a real GTDB tree -- taxon labels repeat across
    internal nodes and bifurcate() can introduce name collisions. Each balance is
    still a distinct clade-vs-clade contrast (a distinct matrix column), so we
    keep every column and only rename the collisions: the first occurrence keeps
    the biological label, later ones get ``__dup{n}``. AutoGluon/pandas require
    unique columns.
    """
    seen: dict[str, int] = {}
    out: list[str] = []
    for c in map(str, cols):  # type: ignore[call-overload]
        if c in seen:
            seen[c] += 1
            out.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out


def _canonical_species(name: str) -> str:
    """Match GTDB / MetaPhlAn / GMrepo species naming (see scripts/prepare_gtdb_tree)."""
    s = str(name).strip()
    if ";" in s:
        fields = [p.strip() for p in s.split(";")]
        species = [p for p in fields if p.startswith("s__")]
        s = species[0] if species else fields[-1]
    if s.startswith("s__"):
        s = s[3:]
    return s.strip().replace(" ", "_")


def main() -> int:
    ap = argparse.ArgumentParser(description="MicroFlow end-to-end IBD pilot (shotgun->GTDB).")
    ap.add_argument("--cohort", required=True, help="processed cohort dir under data/processed/.")
    ap.add_argument("--tree", required=True, help="GTDB species-labeled newick (engine-ready).")
    ap.add_argument("--tree-identity", default="GTDB")
    ap.add_argument("--held-out", required=True, help="cohort id held out from DEBIAS-M + LOCO.")
    ap.add_argument("--group-column", default="disease")
    ap.add_argument("--positive-label", default="IBD")
    ap.add_argument("--cohort-column", default="cohort")
    ap.add_argument("--population-column", default="population")
    ap.add_argument("--sample-id-column", default="sample_id")
    ap.add_argument("--abundance-orientation", choices=["samples_rows", "features_rows"], default="samples_rows")
    ap.add_argument("--n-perm", type=int, default=999)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--time-limit", type=int, default=900)
    ap.add_argument("--seed", type=int, default=20260514)
    ap.add_argument("--out", default=None, help="output dir (default runs/<cohort>_pilot).")
    ap.add_argument("--data-root", default="data", help="root holding processed/ (e.g. microflow_data).")
    ap.add_argument("--max-map-samples", type=int, default=2000,
                    help="cap samples for the O(n^2|E|) GPS map (0 = all; engine is fast only to ~2000).")
    ap.add_argument("--min-placed-fraction", type=float, default=0.0,
                    help="drop samples whose fraction of mass on tree-placed features is <= this "
                         "(default 0.0 = drop only samples with zero placed mass). Such samples "
                         "cannot be represented on the tree and are EXCLUDED, not imputed (v6_03 A2.1).")
    args = ap.parse_args()

    proc = Path(args.data_root) / "processed" / args.cohort
    out = Path(args.out) if args.out else Path("runs") / f"{args.cohort}_pilot"
    out.mkdir(parents=True, exist_ok=True)
    rng_seed = args.seed

    # ---- load ----------------------------------------------------------------
    ab_path = next(p for p in (proc / "abundance.parquet", proc / "abundance.tsv") if p.exists())
    abundance = pd.read_parquet(ab_path) if ab_path.suffix == ".parquet" else pd.read_csv(ab_path, sep="\t", index_col=0)
    if args.abundance_orientation == "features_rows":
        abundance = abundance.T
    metadata = pd.read_csv(proc / "metadata.csv").set_index(args.sample_id_column)
    abundance.columns = [_canonical_species(c) for c in abundance.columns]
    print(f"[load] abundance {abundance.shape}, metadata {metadata.shape}")

    # ---- placement QC: drop samples with no usable mass on the tree ----------
    # A sample whose observed mass lives entirely (or almost entirely) on features
    # absent from the reference tree cannot be placed on the tree-Wasserstein
    # geometry; renormalizing it would fabricate a composition from nothing, so it
    # is EXCLUDED as a QC step, not imputed (v6_03 A2.1: failed placements are a QC
    # field, excluded from f -- exactly what UniFrac already does). This mirrors
    # scripts/filter/filter_gtdb_bac120_species_placedmass0.py and pre-empts the
    # zero-mass guard inside align_to_tree.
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
        print(f"[qc] dropping {n_drop}/{len(abundance)} sample(s) with placed-mass fraction "
              f"<= {args.min_placed_fraction:g} (e.g. {examples}); excluded per v6_03 A2.1")
        abundance = abundance.loc[keep]
    if abundance.empty:
        raise SystemExit(
            "[qc] no samples survive placement filtering -- check feature-id <-> tree-leaf naming "
            "(canonical species labels must match GTDB tips) or lower --min-placed-fraction."
        )

    # ---- align to GTDB tree --------------------------------------------------
    aligned = align_to_tree(abundance, newick, tree_identity=args.tree_identity)
    print(f"[align] placed {aligned.qc.n_placed_features} features; "
          f"placement_failure_rate={aligned.qc.placement_failure_rate:.1%}")
    sids = list(aligned.sample_ids)
    meta = metadata.reindex(sids)
    cohorts = meta[args.cohort_column].astype(str).to_numpy()
    case_mask = (meta[args.group_column].astype(str) == args.positive_label).to_numpy()

    # ---- leakage-safe DEBIAS-M ----------------------------------------------
    train_cohorts = tuple(c for c in np.unique(cohorts) if c != args.held_out)
    model = fit_debias_m(aligned.abundance, cohorts, training_cohorts=train_cohorts, feature_ids=aligned.tree.leaf_ids)
    assert model.excludes(args.held_out), "LEAKAGE: held-out cohort in DEBIAS-M training set"
    corrected = apply_debias_m(model, aligned.abundance, cohorts)
    print(f"[debias] training cohorts {train_cohorts}; held-out '{args.held_out}' excluded")

    # ---- transport-plan biomarkers (THE engine) ------------------------------
    res = transport_biomarkers(
        corrected, case_mask, cohorts, aligned.tree, n_perm=args.n_perm, seed=rng_seed,
        source_label=args.positive_label, target_label="control",
        clade_names=clade_labels(aligned.tree),  # readable Latin names, not "100"/"8.0"
    )
    res.to_frame().to_parquet(out / "transport_flow.parquet")
    figures_v6.fig_transport_biomarkers(res, out_path=out / "fig4_biomarkers.png")
    figures_v6.fig_w1_decomposition(res, out_path=out / "fig3_decomposition.png")
    n_sig = int((res.bh_q < 0.05).sum())
    print(f"[engine] W1={res.plan.total_w1:.4f}  conservation_residual={res.plan.conservation_residual:.2e}  "
          f"significant_clades(q<0.05)={n_sig}")

    # ---- PhILR features ------------------------------------------------------
    # IMPORTANT: pass aligned.pruned_newick (1330-leaf pruned tree), NOT the original
    # newick (45k-leaf GTDB tree). Passing the original causes multi_replace to operate
    # on a (n_samples x 45k) nearly-all-zero matrix → OOM / process kill before PhILR
    # even completes, which is why fig5/fig6/manifest.toml were missing from the run.
    philr = philr_balances(pd.DataFrame(corrected, index=sids, columns=list(aligned.tree.leaf_ids)), aligned.pruned_newick)
    feats = philr.to_frame()
    # Balance ids (internal-node names) are not unique on the GTDB tree; AutoGluon
    # rejects duplicate columns. Suffix the collisions, preserving the first label.
    n_dup = len(feats.columns) - feats.columns.nunique()
    feats.columns = _dedup_columns(feats.columns)
    feats[args.group_column] = meta.loc[feats.index, args.group_column].to_numpy()
    feats[args.cohort_column] = meta.loc[feats.index, args.cohort_column].to_numpy()
    print(f"[philr] {philr.balances.shape[1]} balances ({n_dup} non-unique ids suffixed); "
          f"mean structural-zero fraction={float(philr.zero_fraction_per_node.mean()):.3f}")

    # ---- LOCO: AutoGluon vs RandomForest baseline ----------------------------
    def _ag(X: pd.DataFrame, y: np.ndarray, labels: tuple[str, ...]) -> object:
        train = X.copy()
        train[args.group_column] = [labels[i] for i in y]
        return fit_autogluon(train, label=args.group_column, time_limit=args.time_limit).classifier

#    from autogluon.tabular import TabularPredictor
#
#    def _ag(X: pd.DataFrame, y: np.ndarray, labels: tuple[str, ...]) -> object:
#        train = X.copy()
#        train[args.group_column] = [labels[i] for i in y]
#
#        predictor = TabularPredictor(
#            label=args.group_column,
#            eval_metric="average_precision",
#        ).fit(
#            train_data=train,
#            hyperparameters={"GBM": {}},   # GBM only
#            presets="medium_quality",
#            time_limit=args.time_limit,
#        )
#
#        return predictor

    def _rf(X: pd.DataFrame, y: np.ndarray, labels: tuple[str, ...]) -> object:
        return fit_random_forest(X, y, class_labels=labels, seed=rng_seed)

    # restrict LOCO to cohorts with BOTH classes present (else held-out AUPRC is undefined)
    _ct = feats.groupby([args.cohort_column, args.group_column]).size().unstack(fill_value=0)
    _valid = [str(c) for c in _ct.index if (_ct.loc[c] > 0).sum() >= 2]
    print(f"[loco] valid held-out cohorts (both classes): {len(_valid)}/{len(_ct)} -> {_valid}")
    ag_folds = loco_cv(feats, label=args.group_column, cohort_col=args.cohort_column, fit_predict=_ag, positive_label=args.positive_label, source_cohorts=_valid)
    rf_folds = loco_cv(feats, label=args.group_column, cohort_col=args.cohort_column, fit_predict=_rf, positive_label=args.positive_label, source_cohorts=_valid)
    print("[loco] held-out AUPRC (AutoGluon vs RandomForest):")
    for ag, rf in zip(ag_folds, rf_folds, strict=False):
        print(f"       {ag.held_out_cohort:>16}: AG={ag.auprc:.3f}  RF={rf.auprc:.3f}  (n={ag.n_test})")

    # ---- Mondrian cohort-conditional conformal -------------------------------
    feature_cols = [c for c in feats.columns if c not in {args.group_column, args.cohort_column}]
    labels = tuple(sorted(feats[args.group_column].astype(str).unique()))
    lab2i = {c: i for i, c in enumerate(labels)}
    rng = np.random.default_rng(rng_seed)
    idx = rng.permutation(len(feats))
    tr, cal, te = idx[: len(idx) // 2], idx[len(idx) // 2 : 3 * len(idx) // 4], idx[3 * len(idx) // 4 :]
    sub = feats.iloc[tr].copy()
    sub[args.group_column] = feats.iloc[tr][args.group_column].astype(str).to_numpy()
    clf = fit_autogluon(sub[feature_cols + [args.group_column]], label=args.group_column, time_limit=args.time_limit).classifier
    y_cal = np.array([lab2i[str(v)] for v in feats.iloc[cal][args.group_column]])
    mond = calibrate_mondrian(
        model=clf, X_cal=feats.iloc[cal][feature_cols], y_cal=y_cal,
        cohort_cal=feats.iloc[cal][args.cohort_column].to_numpy(), alpha=args.alpha,
    )
    sets = predict_mondrian_sets(
        model=clf, calibration=mond, X_test=feats.iloc[te][feature_cols],
        cohort_test=feats.iloc[te][args.cohort_column].to_numpy(),
    )
    y_te = [str(v) for v in feats.iloc[te][args.group_column]]
    cov = float(empirical_coverage(prediction_sets=sets, y_true=y_te))  # type: ignore[arg-type]
    print(f"[conformal] Mondrian marginal coverage={cov:.3f} (target {1 - args.alpha:.2f})")
    for r in per_cohort_coverage(sets, y_te, list(feats.iloc[te][args.cohort_column])):
        print(f"            {r.cohort:>16}: cov={r.coverage:.3f}  CI=[{r.ci_low:.2f},{r.ci_high:.2f}]  n={r.n}")
    curve = abstention_curve(
        model=clf, X_cal=feats.iloc[cal][feature_cols], y_cal=y_cal,
        X_test=feats.iloc[te][feature_cols], y_test=y_te, alphas=(0.05, 0.1, 0.2),
    )
    figures_v6.fig_abstention_curve(curve, out_path=out / "fig5_abstention.png")

    # ---- ordination + PERMANOVA (replaces the exploratory UMAP map) ----------
    # The UMAP "GPS map" answered a *geography* question and is diffuse by design:
    # DEBIAS-M removes batch (≈cohort/country) variation, so country clusters are
    # expected to wash out. The reviewer-relevant quantity is how much community
    # variance Disease vs cohort explain -> PERMANOVA R² on the UniFrac distance,
    # visualized with PCoA (the principled ordination for a distance matrix).
    # tree_wasserstein_matrix is O(n^2|E|) (see distance.py) -> subsample.
    map_idx = np.arange(len(sids))
    if args.max_map_samples and len(sids) > args.max_map_samples:
        map_idx = np.sort(
            np.random.default_rng(rng_seed).choice(len(sids), size=args.max_map_samples, replace=False)
        )
        print(f"[ordination] subsampling {args.max_map_samples}/{len(sids)} (O(n^2|E|) guard)")
    corrected_map = corrected[map_idx]
    map_sids = tuple(str(aligned.sample_ids[i]) for i in map_idx)
    dmat = tree_wasserstein_matrix(corrected_map, aligned.tree, sample_ids=map_sids).distances
    n_perm_ord = args.n_perm if args.n_perm and args.n_perm >= 99 else 999

    disease_g = [str(meta[args.group_column].iloc[int(i)]) for i in map_idx]
    color_groups: dict[str, list[str]] = {args.group_column: disease_g}
    perm = {args.group_column: permanova_report(dmat, map_sids, disease_g, factor=args.group_column, permutations=n_perm_ord)}
    if args.population_column in meta.columns:
        region_g = [str(meta[args.population_column].iloc[int(i)]) for i in map_idx]
        color_groups[args.population_column] = region_g
        perm[args.population_column] = permanova_report(
            dmat, map_sids, region_g, factor=args.population_column, permutations=n_perm_ord
        )

    pcoa_panels(dmat, map_sids, color_groups, str(out / "fig6_pcoa_permanova.png"), permanova=perm)
    import json as _json

    (out / "permanova.json").write_text(_json.dumps({k: v.as_dict() for k, v in perm.items()}, indent=2))
    pr_d = perm[args.group_column]
    line = f"[permanova] {args.group_column}: R2={pr_d.r2:.3f} pseudo-F={pr_d.pseudo_f:.2f} p={pr_d.p_value:.3f} (n={pr_d.n})"
    if args.population_column in perm:
        pr_c = perm[args.population_column]
        line += f"  |  {args.population_column}: R2={pr_c.r2:.3f} p={pr_c.p_value:.3f} (groups={pr_c.groups})"
    print(line)

    # ---- manifest ------------------------------------------------------------
    write_manifest(
        out / "manifest.toml", artifact_path=out / "transport_flow.parquet",
        tree_identity=args.tree_identity, debiasm_training_cohorts=train_cohorts,
        held_out_cohort=args.held_out, unifrac_alpha=1.0, normalized=False,
        autogluon_preset="good_quality", conformal_method="mondrian",
        seeds={"pipeline": rng_seed, "permutation": rng_seed},
    )
    print(f"\n[done] artifacts + figures + manifest under {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
