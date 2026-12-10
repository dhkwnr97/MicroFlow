r"""Transport regression: within-stratum (study / subject) contrasts of edge mass.

Model (PRD section 4.2), for each edge e and sample s in stratum k(s):

    m_{s,e} = alpha_{k(s),e} + beta_e * z_s + gamma_{k(s),e}^T c_s + eps_{s,e}

with stratum fixed effects alpha and stratum-specific covariate slopes gamma.
By Frisch-Waugh-Lovell, the pooled OLS coefficient is

    beta_e = sum_k  x~_k^T m_{k,e}  /  sum_k  x~_k^T x~_k,

where x~_k is z residualised on [1, c] within stratum k.  Because m = A x is
linear in the tip abundances, beta = A beta_tip with
beta_tip = sum_k X_k^T x~_k / sum_k x~_k^T x~_k: the estimated flow is an exact,
mass-conserving tree flow (sum over root children = 0).

Special cases
* binary z (1 = case), no covariates: x~_k^T x~_k = n1 n0 / N, so beta is the
  Cochran-Mantel-Haenszel-weighted mean of per-study mean differences.
* continuous z: per-unit transport; kappa = ||beta||_KR is the transport speed.
* paired designs: strata = subjects; within-subject permutation = sign flips.

Standard errors are heteroscedasticity-consistent (HC3, MacKinnon & White 1985;
Long & Ervin 2000) with the leverages of the full design,
h_i = ||Q_{k,i}||^2 + x~_i^2 / D; inference uses the studentised statistic in
microflow.inference.permutation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import qr

from microflow.engine.space import TransportSpace


@dataclass
class Stratum:
    rows: np.ndarray  # sample indices into X
    xt: np.ndarray  # residualised predictor (n_k,)
    Q: np.ndarray  # orthonormal basis of [1, covariates] (n_k, q)
    ss: float  # xt^T xt
    covariates_used: tuple[int, ...] = ()  # column indices of covariates adjusted in this stratum
    complete_case_dropped: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=int)
    )  # sample indices


@dataclass
class Design:
    """Within-stratum design for one contrast."""

    strata: list[Stratum]
    n_used: int
    n_dropped: int
    dropped_strata: list[str] = field(default_factory=list)
    stratum_names: list[str] = field(default_factory=list)

    @property
    def denom(self) -> float:
        return float(sum(s.ss for s in self.strata))


def build_design(
    z: np.ndarray,
    strata: np.ndarray,
    covariates: np.ndarray | None = None,
    *,
    min_per_stratum: int = 2,
    tol: float = 1e-10,
    covariate_missing: str = "mixed",
    max_missing_fraction: float = 0.5,
) -> Design:
    """Residualise the predictor z on [1, covariates] separately within each stratum.

    Samples with missing z are excluded.  Missing covariate values are handled by
    ``covariate_missing``:
      * "mixed" (default): within a stratum, a covariate missing for more than
        ``max_missing_fraction`` of the stratum's samples (e.g. never recorded by that
        study) is not adjusted for in that stratum; for the covariates that are kept,
        samples with a missing value are dropped (complete cases within stratum).
        A single missing value therefore never removes a confounder from a stratum.
      * "drop_sample": complete-case analysis over all covariates.
      * "drop_column": a covariate is adjusted for in a stratum only if observed for
        every sample of that stratum (kept for sensitivity analyses).
    Strata without variation in z after residualisation (e.g. a study with cases
    only) contribute nothing and are reported in ``dropped_strata``.
    """
    z = np.asarray(z, dtype=float)
    strata = np.asarray(strata).astype(str)
    C = None if covariates is None else np.asarray(covariates, dtype=float).reshape(len(z), -1)
    ok = np.isfinite(z)
    if C is not None and covariate_missing == "drop_sample":
        ok &= np.all(np.isfinite(C), axis=1)
    out, names, dropped = [], [], []
    n_used = 0
    for k in np.unique(strata[ok]):
        rows = np.flatnonzero(ok & (strata == k))
        allowed = None
        n_before = rows.size
        if C is not None and C.shape[1] and covariate_missing == "mixed":
            fin = np.isfinite(C[rows])
            allowed = fin.mean(axis=0) >= 1.0 - max_missing_fraction  # decided on the whole stratum
            rows = rows[np.all(fin[:, allowed], axis=1)]
        cc_dropped = (
            np.setdiff1d(np.flatnonzero(ok & (strata == k)), rows)
            if rows.size < n_before
            else np.array([], int)
        )
        if rows.size < min_per_stratum:
            dropped.append(k)
            continue
        Z = np.ones((rows.size, 1))
        used: tuple[int, ...] = ()
        if C is not None and C.shape[1]:
            Ck = C[rows]
            keep = np.all(np.isfinite(Ck), axis=0)
            if allowed is not None:
                keep &= allowed
            keep[keep] = np.ptp(Ck[:, keep], axis=0) > 0  # constant covariates carry no information
            used = tuple(int(j) for j in np.flatnonzero(keep))
            if used:
                Z = np.column_stack([Z, Ck[:, keep]])
        # column-pivoted QR: the first `rank` columns of Q span col(Z) even when Z is
        # rank deficient (e.g. collinear covariates)
        Q, R, _ = qr(Z, mode="economic", pivoting=True)
        rank = int(np.sum(np.abs(np.diag(R)) > tol * max(1.0, abs(R[0, 0]))))
        Q = Q[:, :rank]
        xt = z[rows] - Q @ (Q.T @ z[rows])
        ss = float(xt @ xt)
        if ss <= tol * max(1.0, float(z[rows] @ z[rows])) or rows.size - rank < 1:
            dropped.append(k)
            continue
        out.append(Stratum(rows, xt, Q, ss, used, cc_dropped))
        names.append(k)
        n_used += rows.size
    if not out:
        raise ValueError("no stratum has variation in the predictor; nothing to estimate")
    return Design(out, n_used, int(ok.sum()) - n_used, dropped, names)


def residualise(X: np.ndarray, st: Stratum) -> np.ndarray:
    """X_k minus its projection on the stratum's [1, covariates] span."""
    Xk = np.asarray(X[st.rows], dtype=float)
    return Xk - st.Q @ (st.Q.T @ Xk)


@dataclass
class ContrastResult:
    tip: np.ndarray  # beta_tip (n,)
    flow: np.ndarray  # beta = A beta_tip (E,)
    se: np.ndarray  # HC3 standard error per edge (E,)
    z: np.ndarray  # flow / se
    kr: float  # ||flow||_KR
    design: Design


def estimate(
    space: TransportSpace, X: np.ndarray, design: Design, *, with_se: bool = True, chunk: int = 512
) -> ContrastResult:
    """Pooled within-stratum coefficient and its HC3 standard error per edge."""
    num = np.zeros(space.n_tips)
    for st in design.strata:
        num += st.xt @ np.asarray(X[st.rows], dtype=float)
    D = design.denom
    tip = num / D
    flow = space.edge_values(tip)
    se = np.full(space.n_edges, np.nan)
    if with_se:
        var = np.zeros(space.n_edges)
        for st in design.strata:
            h = np.sum(st.Q**2, axis=1) + st.xt**2 / D
            w = st.xt**2 / np.clip(1.0 - h, 1e-8, None) ** 2 / D**2
            R = residualise(X, st)
            for i in range(0, st.rows.size, chunk):
                e = space.edge_values(R[i : i + chunk])
                r = e - np.outer(st.xt[i : i + chunk], flow)
                var += w[i : i + chunk] @ (r * r)
        se = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, flow / se, 0.0)
    return ContrastResult(tip, flow, se, z, float(space.kr_norm(flow)), design)


def binary_label(values, case_labels, control_labels) -> np.ndarray:
    """1 for case, 0 for control, NaN otherwise (excluded)."""
    v = np.asarray(values, dtype=object)
    out = np.full(v.shape, np.nan)
    out[np.isin(v, list(case_labels))] = 1.0
    out[np.isin(v, list(control_labels))] = 0.0
    return out
