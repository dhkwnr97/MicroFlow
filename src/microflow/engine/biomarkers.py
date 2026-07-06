r"""The transport-plan biomarker engine: ranked, FDR-controlled differential clades.

Given case set ``C`` and control set ``H``, the per-edge effect is
``f_hat_e = mean(p_e | case) - mean(p_e | control)`` with W1-contribution
``w_e = b_e * |f_hat_e|``. Significance is by a **within-cohort stratified
permutation test** (permute case/control labels *inside each cohort* to respect
batch structure — the cohort-aware analogue of PERMANOVA on UniFrac), with
Benjamini-Hochberg control across edges. The output is a ranked list of clades
(internal edges -> named taxonomic groups), each with direction, W1-contribution,
permutation ``p`` / BH ``q``, and descendant genera — the artifact a
microbiologist acts on (``v6_03 §2.4``).

Efficiency: ``edge_masses`` is linear in the abundance vector, so per-sample edge
masses are computed once (``n x |E|``) and every permutation is a row re-average
plus a difference — no tree traversal inside the permutation loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from microflow.concepts.transport import TransportPlan
from microflow.engine.transport import transport_flow
from microflow.engine.tree import PhyloTree


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    r"""Benjamini-Hochberg FDR-adjusted q-values (monotone, clipped to [0, 1])."""
    p = np.asarray(p_values, dtype=np.float64)
    n = p.shape[0]
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(q_sorted)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    return q


def permute_within_cohort(
    case_mask: np.ndarray,
    cohort_labels: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    r"""Permute case/control labels *within each cohort* (preserves per-cohort prevalence)."""
    perm = np.asarray(case_mask, dtype=bool).copy()
    cohorts = np.asarray(cohort_labels)
    for c in np.unique(cohorts):
        idx = np.flatnonzero(cohorts == c)
        perm[idx] = rng.permutation(perm[idx])
    return perm


@dataclass(frozen=True)
class BiomarkerResult:
    """Observed transport plan + permutation significance per edge."""

    plan: TransportPlan
    perm_p: np.ndarray  # (|E|,) within-cohort permutation p-value
    bh_q: np.ndarray  # (|E|,) Benjamini-Hochberg q-value
    n_perm: int

    def to_frame(self) -> pd.DataFrame:
        """Ranked clade table (descending W1-contribution) — the Analyst hand-off."""
        plan = self.plan
        clade = plan.clade_names if plan.clade_names is not None else plan.edge_ids
        df = pd.DataFrame(
            {
                "edge_id": plan.edge_ids,
                "clade_name": clade,
                "f_e": plan.f_e,
                "direction": np.where(
                    plan.f_e > 0, f"up_in_{plan.source_label}", f"up_in_{plan.target_label}"
                ),
                "b_e": plan.b_e,
                "w_e": plan.w_e,
                "perm_p": self.perm_p,
                "bh_q": self.bh_q,
            }
        )
        return df.sort_values("w_e", ascending=False).reset_index(drop=True)

    def significant_edges(self, q_threshold: float = 0.05) -> tuple[str, ...]:
        """Edge ids with BH q below the threshold, ranked by W1-contribution."""
        df = self.to_frame()
        return tuple(df.loc[df["bh_q"] < q_threshold, "edge_id"])


def transport_biomarkers(
    abundance: np.ndarray,
    case_mask: np.ndarray,
    cohort_labels: np.ndarray,
    tree: PhyloTree,
    *,
    n_perm: int = 999,
    seed: int = 20260514,
    source_label: str = "case",
    target_label: str = "control",
    clade_names: tuple[str | None, ...] | None = None,
    descendant_genera: tuple[tuple[str, ...], ...] | None = None,
) -> BiomarkerResult:
    r"""Rank differential clades by transport-flow contribution with FDR control.

    Args:
        abundance: ``(n, m)`` relative abundances aligned to ``tree.leaf_ids``
            (rows sum to 1 — e.g. the DEBIAS-M-corrected, leakage-safe table).
        case_mask: ``(n,)`` bool; True = case (source community ``P``).
        cohort_labels: ``(n,)`` cohort label per sample (permutation strata).
        tree: the phylogenetic tree.
        n_perm: number of within-cohort label permutations (>= 999 recommended).
        seed: RNG seed.
        source_label / target_label / clade_names / descendant_genera: passed to
            the observed :class:`TransportPlan`.

    Returns:
        :class:`BiomarkerResult` with the observed plan and per-edge p / q.
    """
    case_mask = np.asarray(case_mask, dtype=bool)
    if case_mask.sum() < 1 or (~case_mask).sum() < 1:
        raise ValueError("transport_biomarkers: need at least one case and one control sample.")

    # Per-sample edge masses (computed once; permutations re-average these rows).
    edge_mass = np.vstack(
        [tree.edge_masses(abundance[i]) for i in range(abundance.shape[0])]
    )  # (n, |E|)

    p_case = abundance[case_mask].mean(axis=0)
    q_control = abundance[~case_mask].mean(axis=0)
    obs_plan = transport_flow(
        p_case,
        q_control,
        tree,
        source_label=source_label,
        target_label=target_label,
        clade_names=clade_names,
        descendant_genera=descendant_genera,
    )
    obs_stat = np.abs(obs_plan.f_e)  # (|E|,)

    rng = np.random.default_rng(seed)
    ge_count = np.zeros(obs_stat.shape[0], dtype=np.int64)
    for _ in range(n_perm):
        perm_case = permute_within_cohort(case_mask, cohort_labels, rng)
        f_perm = edge_mass[perm_case].mean(axis=0) - edge_mass[~perm_case].mean(axis=0)
        ge_count += np.abs(f_perm) >= obs_stat

    perm_p = (1.0 + ge_count) / (n_perm + 1.0)  # +1 smoothing (never reports p=0)
    bh_q = benjamini_hochberg(perm_p)
    return BiomarkerResult(plan=obs_plan, perm_p=perm_p, bh_q=bh_q, n_perm=n_perm)


def topk_edge_jaccard(edges_a: tuple[str, ...], edges_b: tuple[str, ...]) -> float:
    r"""Jaccard overlap between two top-edge sets (the cross-fold stability metric, G1)."""
    sa, sb = set(edges_a), set(edges_b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)
