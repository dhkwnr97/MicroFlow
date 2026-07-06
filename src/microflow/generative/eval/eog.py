r"""Equal-opportunity gap (EOG) — the optional generator's fairness success metric.

EOG = |TPR_majority - TPR_minority|: the difference in true-positive rate between
a majority and a minority population. The OT-CFM generator's secondary claim
(G2) is that augmenting under-represented (disease x population) cells **reduces**
EOG vs AugCoDa — read as Pr(Delta EOG < 0) from the hierarchical-Bayes model.
This is the fairness metric, NOT AUPRC (Finding 1 forbids the accuracy claim).
"""

from __future__ import annotations

import numpy as np


def true_positive_rate(y_true: np.ndarray, y_pred: np.ndarray, *, positive: int = 1) -> float:
    r"""TPR = TP / (TP + FN) for the positive class; NaN-safe (0 positives -> 0.0)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pos = y_true == positive
    n_pos = int(pos.sum())
    if n_pos == 0:
        return 0.0
    return float(((y_pred == positive) & pos).sum() / n_pos)


def equal_opportunity_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    population: np.ndarray,
    *,
    majority: str,
    minority: str,
    positive: int = 1,
) -> float:
    r"""|TPR_majority - TPR_minority| for the positive (disease) class."""
    pop = np.asarray(population).astype(str)
    maj = pop == str(majority)
    minr = pop == str(minority)
    tpr_maj = true_positive_rate(y_true[maj], y_pred[maj], positive=positive)
    tpr_min = true_positive_rate(y_true[minr], y_pred[minr], positive=positive)
    return abs(tpr_maj - tpr_min)


def delta_eog(
    *,
    y_true: np.ndarray,
    y_pred_before: np.ndarray,
    y_pred_after: np.ndarray,
    population: np.ndarray,
    majority: str,
    minority: str,
    positive: int = 1,
) -> float:
    r"""EOG(after augmentation) - EOG(before). Negative => augmentation reduced the gap."""
    before = equal_opportunity_gap(
        y_true, y_pred_before, population, majority=majority, minority=minority, positive=positive
    )
    after = equal_opportunity_gap(
        y_true, y_pred_after, population, majority=majority, minority=minority, positive=positive
    )
    return after - before
