"""Downstream model layer: classifier + cohort-conditional conformal + SHAP.

This is where the standard ML scaffolding around the closed-form engine produces
*quantitative outputs for the report*: AutoGluon (`good_quality`) as the
benchmark-leading classifier with a RandomForest honesty baseline, wrapped in
**cohort-conditional** conformal prediction (Mondrian-by-cohort + likelihood-
ratio-weighted) with Clopper-Pearson CIs and the abstention curve, attributed
with SHAP.

Load-bearing invariants (``v6_03 §4-§5``):

* **Cohort identity is never a training feature** (anti-leakage); used only for
  the conformal diagnostic. The LOCO loop (``loco_cv``) enforces this.
* **Conformal coverage interpretation** — under leave-one-cohort-out CV,
  per-cohort empirical coverage is a *diagnostic of cohort-shift severity*, not
  a marginal guarantee (the E1 honesty correction; carried on
  ``ConformalPredictionSet.coverage_kind``). Weighted CP *attempts* the
  correction and reports ``n_eff``; fall back to Mondrian when ``n_eff`` is small.
* **SHAP runs on the classifier**, never on the generative flow.

The hierarchical-Bayes ΔEOG model (``bayes_effect``) is **not** exported here: it
depends on numpyro (the ``[generative]`` extra) and belongs to the optional
generator's fairness evaluation. Import it directly under ``[generative]``.
"""

from __future__ import annotations

from microflow.downstream.automl import (
    AutoGluonClassifier,
    AutoGluonOutcome,
    fit_autogluon,
)
from microflow.downstream.baseline import (
    LightGBMConfig,
    fit_lightgbm,
    fit_lightgbm_auto,
    predict_proba_lightgbm,
)
from microflow.downstream.baseline_rf import fit_random_forest
from microflow.downstream.cohort_audit import (
    COHORT_PREVALENCE_RATIO_THRESHOLD,
    audit_cohort_prevalence,
    build_cohort_prevalence_table,
)
from microflow.downstream.conformal import (
    ConformalCalibration,
    ConformalMethod,
    calibrate_split_conformal,
    empirical_coverage,
    predict_conformal_sets,
)
from microflow.downstream.coverage import (
    PerCohortCoverage,
    abstention_curve,
    abstention_rate,
    clopper_pearson,
    per_cohort_coverage,
    set_size_distribution,
)
from microflow.downstream.loco import LOCOFoldResult, loco_cv
from microflow.downstream.mondrian import (
    MondrianCalibration,
    calibrate_mondrian,
    predict_mondrian_sets,
)
from microflow.downstream.shap import compute_shap_attribution
from microflow.downstream.weighted import (
    WeightedCalibration,
    calibrate_weighted,
    density_ratio,
    fit_domain_classifier,
    n_eff,
    predict_weighted_sets,
    weighted_conformal_quantile,
)

__all__ = [
    "COHORT_PREVALENCE_RATIO_THRESHOLD",
    # classifier
    "AutoGluonClassifier",
    "AutoGluonOutcome",
    "LightGBMConfig",
    "fit_autogluon",
    "fit_lightgbm",
    "fit_lightgbm_auto",
    "fit_random_forest",
    "predict_proba_lightgbm",
    # cross-cohort evaluation
    "LOCOFoldResult",
    "loco_cv",
    "audit_cohort_prevalence",
    "build_cohort_prevalence_table",
    # conformal: split -> Mondrian -> weighted
    "ConformalCalibration",
    "ConformalMethod",
    "MondrianCalibration",
    "WeightedCalibration",
    "calibrate_split_conformal",
    "calibrate_mondrian",
    "calibrate_weighted",
    "predict_conformal_sets",
    "predict_mondrian_sets",
    "predict_weighted_sets",
    "weighted_conformal_quantile",
    "density_ratio",
    "fit_domain_classifier",
    "n_eff",
    # coverage reporting
    "PerCohortCoverage",
    "abstention_curve",
    "abstention_rate",
    "clopper_pearson",
    "empirical_coverage",
    "per_cohort_coverage",
    "set_size_distribution",
    # attribution
    "compute_shap_attribution",
]
