"""Independent numerical checks of the statistical machinery against reference implementations.

Each test checks one claim of docs/v2/METHODS.md with a method that shares no code with the
implementation (statsmodels, scipy, brute force or closed-form algebra).
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from microflow.engine.contrast import build_design, estimate
from microflow.engine.nosology import flow_distances, sqrt_pcoa
from microflow.engine.space import TransportSpace
from microflow.inference.multiplicity import bh, by, partial_conjunction, tree_bh
from microflow.inference.tails import gpd_fit_pwm, gpd_tail_pvalues
from tests.helpers import explicit_A, random_profiles, random_tree

sm = pytest.importorskip("statsmodels.stats.multitest")


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(1e-6, 1.0), min_size=1, max_size=60))
def test_bh_by_match_statsmodels(p):
    p = np.array(p)
    assert np.allclose(bh(p), sm.multipletests(p, method="fdr_bh")[1])
    assert np.allclose(by(p), sm.multipletests(p, method="fdr_by")[1])


@settings(max_examples=30, deadline=None)
@given(st.integers(2, 6), st.integers(1, 6), st.integers(0, 10_000))
def test_partial_conjunction_bruteforce(D, u, seed):
    u = min(u, D)
    P = np.random.default_rng(seed).random((D, 5))
    pc = partial_conjunction(P, u)
    for j in range(5):
        # Benjamini-Heller Bonferroni PC: max over all (D-u+1)-subsets of Bonferroni p of the subset
        s = np.sort(P[:, j])
        brute = min(1.0, (D - u + 1) * s[u - 1])
        assert np.isclose(pc[j], brute)


def test_treebh_matches_manual_two_level():
    # families: {0,1,2} top; children of 0: {3,4}; children of 1: {5,6,7}
    parent = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
    p = np.array([0.001, 0.01, 0.9, 0.02, 0.5, 0.004, 0.03, 0.2])
    res = tree_bh(parent, p, q=0.1)
    # level 1: BH(0.001, 0.01, 0.9) at 0.1 selects {0, 1}; R/|F| = 2/3
    assert res.selected[:3].tolist() == [True, True, False]
    q2 = 0.1 * 2 / 3
    assert np.isclose(res.level_q[3], q2) and np.isclose(res.level_q[5], q2)
    assert res.selected[3] == (bh(np.array([0.02, 0.5]))[0] <= q2)
    assert res.selected[[5, 6, 7]].tolist() == (bh(np.array([0.004, 0.03, 0.2])) <= q2).tolist()


def test_gpd_pwm_recovers_parameters_and_tail():
    rng = np.random.default_rng(0)
    for xi, sigma in [(0.2, 1.0), (0.0, 2.0), (0.4, 0.5)]:
        x = stats.genpareto.rvs(c=xi, scale=sigma, size=20000, random_state=rng)
        xh, sh = gpd_fit_pwm(np.sort(x)[:, None])
        assert abs(xh[0] - xi) < 0.05 and abs(sh[0] / sigma - 1) < 0.05


def test_gpd_tail_pvalue_against_known_distribution():
    # permutation null = Exp(1): P(T >= x) = exp(-x)
    rng = np.random.default_rng(1)
    B = 20000
    perm = rng.exponential(size=B)
    top = np.sort(perm)[-251:][:, None]
    for x in [9.0, 11.0, 13.0]:
        p = gpd_tail_pvalues(top, np.array([x]), B, n_exc=250)[0]
        assert np.isfinite(p) and 0.25 < p / np.exp(-x) < 4  # within a factor ~4 several logs out


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 10_000))
def test_freedman_lane_equivalence(seed):
    """Permuting x~ against residuals == Freedman-Lane (permute reduced-model residuals, refit)."""
    rng = np.random.default_rng(seed)
    t = random_tree(12, rng)
    sp = TransportSpace(t)
    n = 30
    X = random_profiles(n, t.n_tips, rng)
    z = rng.normal(size=n)
    C = rng.normal(size=(n, 2))
    des = build_design(z, np.zeros(n, dtype=int), C)
    s = des.strata[0]
    Q = s.Q
    M = sp.edge_values(X)
    H = Q @ Q.T
    e = M - H @ M  # reduced-model residuals
    perm = rng.permutation(n)
    # Freedman-Lane: Y* = H M + P e, refit full model, take coefficient of z
    Ystar = H @ M + e[perm]
    D = np.column_stack([z, Q])
    beta_fl = np.linalg.lstsq(D, Ystar, rcond=None)[0][0]
    # implementation route: (P^T x~)^T e / x~^T x~
    xt = s.xt
    inv = np.empty(n, dtype=int)
    inv[perm] = np.arange(n)
    beta_impl = (xt[inv] @ e) / (xt @ xt)
    assert np.allclose(beta_fl, beta_impl)


def test_studentised_freedman_lane_matches_brute_force_refit():
    """t* from the expanded formulas == refitting the full model on Y* = HY + Pe with HC3 by hand."""
    from microflow.inference.permutation import _parts, permuted_stats, studentised

    rng = np.random.default_rng(11)
    t = random_tree(9, rng)
    sp = TransportSpace(t)
    n = 40
    X = random_profiles(n, t.n_tips, rng)
    z = rng.normal(size=n)
    C = rng.normal(size=(n, 2))
    strata = np.repeat([0, 1], n // 2)
    des = build_design(z, strata, C)
    parts = _parts(sp, X, des, None)
    D = des.denom
    beta, V = studentised(parts, D)
    idxs = [np.vstack([rng.permutation(p.xt.size) for _ in range(3)]) for p in parts]
    bstar, Vs = permuted_stats(parts, D, idxs)
    M = sp.edge_values(X)
    for b in range(3):
        num = np.zeros(sp.n_edges)
        resid, xts, Hs = [], [], []
        for stk, idx in zip(des.strata, idxs, strict=True):
            Mk = M[stk.rows]
            Hk = stk.Q @ stk.Q.T
            e = Mk - Hk @ Mk
            Ystar = Hk @ Mk + e[idx[b]]
            estar = Ystar - Hk @ Ystar  # reduced-model residuals of Y*
            num += stk.xt @ estar
            resid.append(estar)
            xts.append(stk.xt)
            Hs.append(np.sum(stk.Q**2, axis=1))
        bb = num / D
        var = np.zeros(sp.n_edges)
        for estar, xt, hq in zip(resid, xts, Hs, strict=True):
            r = estar - np.outer(xt, bb)
            h = hq + xt**2 / D
            var += (xt**2 / (1 - h) ** 2 / D**2) @ (r * r)
        assert np.allclose(bstar[b], bb) and np.allclose(Vs[b], var)
    # identity permutation reproduces the observed statistic
    ident = [np.arange(p.xt.size)[None, :] for p in parts]
    b0, V0 = permuted_stats(parts, D, ident)
    assert np.allclose(b0[0], beta) and np.allclose(V0[0], V)


def test_hc3_se_tracks_sampling_sd_under_heteroscedasticity():
    rng = np.random.default_rng(12)
    t = random_tree(6, rng)
    sp = TransportSpace(t)
    n1, n0 = 30, 90
    z = np.r_[np.ones(n1), np.zeros(n0)]
    mu = rng.dirichlet(np.ones(t.n_tips) * 3)
    flows, ses = [], []
    for rep in range(1500):
        r = np.random.default_rng(rep)
        X = np.vstack([r.dirichlet(mu * 8, size=n1), r.dirichlet(mu * 80, size=n0)])
        des = build_design(z, np.zeros(z.size, dtype=int))
        res = estimate(sp, X, des)
        flows.append(res.flow)
        ses.append(res.se)
    sd = np.std(np.array(flows), axis=0)
    mse = np.sqrt(np.mean(np.array(ses) ** 2, axis=0))
    keep = sd > 1e-6
    assert np.all(np.abs(mse[keep] / sd[keep] - 1) < 0.12)


def test_studentised_permutation_calibrated_with_covariates_and_unequal_dispersion():
    """Regression guard for review findings 1-2: type I error near nominal."""
    from microflow.inference.permutation import run_permutations

    rng = np.random.default_rng(0)
    t = random_tree(8, rng)
    sp = TransportSpace(t)
    rej_cov, rej_het = [], []
    for rep in range(120):
        r = np.random.default_rng(500 + rep)
        nk, K, q = 20, 6, 5
        n = nk * K
        X = r.normal(size=(n, t.n_tips))
        C = r.normal(size=(n, q))
        z = np.zeros(n)
        for k in range(K):
            z[k * nk + r.permutation(nk)[: nk // 2]] = 1
        des = build_design(z, np.repeat(np.arange(K), nk), C)
        rej_cov.append(
            np.mean(run_permutations(sp, X, des, B=199, seed=rep, keep_tail=0).p_edge <= 0.05)
        )
        # moderate dispersion difference (variance ratio 4), 1:2 imbalance, Gaussian
        n1, n0 = 40, 80
        Xh = np.vstack([2.0 * r.normal(size=(n1, t.n_tips)), r.normal(size=(n0, t.n_tips))])
        zh = np.r_[np.ones(n1), np.zeros(n0)]
        desh = build_design(zh, np.zeros(zh.size, dtype=int))
        rej_het.append(
            np.mean(run_permutations(sp, Xh, desh, B=199, seed=rep, keep_tail=0).p_edge <= 0.05)
        )
    assert 0.03 < np.mean(rej_cov) < 0.075
    assert 0.03 < np.mean(rej_het) < 0.075


def test_pcoa_gram_is_psd_for_random_flows():
    rng = np.random.default_rng(5)
    t = random_tree(50, rng)
    sp = TransportSpace(t)
    F = []
    for _ in range(9):
        d = rng.normal(size=t.n_tips)
        F.append(sp.edge_values(d - d.mean()))
    D = flow_distances(sp, np.array(F))
    n = D.shape[0]
    J = np.eye(n) - 1 / n
    G = -0.5 * J @ D @ J  # Delta itself used as squared distance
    assert np.linalg.eigvalsh(G).min() > -1e-10
    assert sqrt_pcoa(D, k=2).min_eigenvalue > -1e-10


def test_kr_norm_equals_wasserstein_lp():
    """||A(x - y)||_KR equals the exact optimal-transport cost with tree path lengths (scipy LP)."""
    from scipy.optimize import linprog

    rng = np.random.default_rng(8)
    t = random_tree(7, rng)
    sp = TransportSpace(t)
    x, y = rng.dirichlet(np.ones(t.n_tips)), rng.dirichlet(np.ones(t.n_tips))
    A = explicit_A(t)
    # path length between tips i, j = sum of b over edges separating them
    C = np.array(
        [
            [np.sum(sp.b * np.abs(A[:, i] - A[:, j])) for j in range(t.n_tips)]
            for i in range(t.n_tips)
        ]
    )
    n = t.n_tips
    Aeq = np.vstack([np.kron(np.eye(n), np.ones(n)), np.kron(np.ones(n), np.eye(n))])
    r = linprog(C.ravel(), A_eq=Aeq, b_eq=np.concatenate([x, y]), bounds=(0, None), method="highs")
    assert np.isclose(r.fun, sp.w1(x, y))


def test_omnibus_calibrated_with_covariates_huh_jhun():
    from microflow.inference.permutation import run_permutations

    rng = np.random.default_rng(0)
    t = random_tree(8, rng)
    sp = TransportSpace(t)
    rej = []
    for rep in range(150):
        r = np.random.default_rng(900 + rep)
        nk, K, q = 12, 10, 6
        n = nk * K
        X = r.normal(size=(n, t.n_tips))
        C = r.normal(size=(n, q))
        z = np.zeros(n)
        for k in range(K):
            z[k * nk + r.permutation(nk)[: nk // 2]] = 1
        des = build_design(z, np.repeat(np.arange(K), nk), C)
        rej.append(run_permutations(sp, X, des, B=199, seed=rep, keep_tail=0).p_omnibus <= 0.05)
    assert np.mean(rej) < 0.11  # was 0.37 before the Huh-Jhun rotation


def test_treebh_ignores_untested_hypotheses():
    """NaN (filtered) hypotheses leave their family: same selection as a tree without them."""
    from microflow.inference.multiplicity import tree_bh

    parent = np.array([-1, -1, 0, 0, 1])
    p = np.array([0.001, 0.2, 0.004, 0.03, 0.5])
    with_nan = tree_bh(np.r_[parent, 0, 0], np.r_[p, np.nan, np.nan], 0.05)
    without = tree_bh(parent, p, 0.05)
    assert np.array_equal(with_nan.selected[:5], without.selected)
    assert not with_nan.selected[5:].any()
    assert np.allclose(with_nan.level_q[:5], without.level_q[:5], equal_nan=True)


def test_pooled_hc3_matches_statsmodels_full_model():
    """Flow and HC3 SE equal OLS with stratum-specific intercepts and covariate slopes (statsmodels)."""
    smapi = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(5)
    t = random_tree(7, rng)
    sp = TransportSpace(t)
    n = 70
    strata = np.r_[np.zeros(40, dtype=int), np.ones(30, dtype=int)]
    cov = rng.normal(size=n)
    z = (rng.random(n) < 0.4 + 0.2 * (cov > 0)).astype(float)
    X = rng.dirichlet(np.ones(t.n_tips), size=n)
    res = estimate(sp, X, build_design(z, strata, cov[:, None]))
    Y = sp.edge_values(X)
    S = np.column_stack([(strata == k).astype(float) for k in (0, 1)])
    M = np.column_stack([S, S * cov[:, None], z])
    for e in range(sp.n_edges):
        fit = smapi.OLS(Y[:, e], M).fit(cov_type="HC3")
        assert np.isclose(res.flow[e], fit.params[-1], atol=1e-10)
        assert np.isclose(res.se[e], fit.bse[-1], rtol=1e-8, atol=1e-12)


def test_rank_single_stratum_matches_brunner_munzel_and_mann_whitney():
    """One stratum: T equals scipy's Brunner-Munzel statistic, the relative effect equals its
    brute-force value, and the van Elteren score equals the Mann-Whitney normal score."""
    from scipy.stats import brunnermunzel, mannwhitneyu, norm

    from microflow.inference.rank import stratified_rank_test

    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0.8, 1, 12), rng.normal(0, 1, 15)]
    x = np.round(x, 1)  # ties
    z = np.r_[np.ones(12), np.zeros(15)]
    r = stratified_rank_test(x[:, None], z, [np.arange(27)], B=1999, seed=1)
    bm = brunnermunzel(x[12:], x[:12]).statistic
    assert np.isclose(r.z[0], bm, rtol=1e-8) and r.z[0] > 0
    x1, x0 = x[:12], x[12:]
    ph = np.mean((x0[:, None] < x1[None, :]) + 0.5 * (x0[:, None] == x1[None, :]))
    assert np.isclose(r.rel_effect[0], ph)
    asym = mannwhitneyu(x1, x0, method="asymptotic", use_continuity=False).pvalue
    assert np.isclose(abs(r.z_ve[0]), norm.isf(asym / 2), rtol=1e-8)


def test_rank_two_strata_closed_form_and_calibration():
    """Two strata of different size and location: T equals the stratified closed form; level ~ 0.05."""
    from microflow.inference.rank import stratified_rank_test

    s1, s2 = np.arange(0, 20), np.arange(20, 50)
    rej = []
    for rep in range(300):
        r = np.random.default_rng(rep)
        x = np.r_[r.exponential(1, 20), 5 + r.exponential(3, 30)][:, None]
        z = np.r_[
            r.permutation(np.r_[np.ones(8), np.zeros(12)]),
            r.permutation(np.r_[np.ones(10), np.zeros(20)]),
        ]
        res = stratified_rank_test(x, z, [s1, s2], B=199, seed=rep)
        rej.append(res.p[0] <= 0.05)
        if rep == 0:
            w = np.array([8 * 12 / 21, 10 * 20 / 31])
            w = w / w.sum()
            num = den = 0.0
            for wk, s in zip(w, (s1, s2), strict=True):
                a1, a0 = x[s, 0][z[s] == 1], x[s, 0][z[s] == 0]
                P1 = ((a0[None, :] < a1[:, None]) + 0.5 * (a0[None, :] == a1[:, None])).sum(1)
                P0 = ((a1[None, :] < a0[:, None]) + 0.5 * (a1[None, :] == a0[:, None])).sum(1)
                n1, n0 = a1.size, a0.size
                num += wk * (P1.mean() / n0 - 0.5)
                den += wk**2 * (P1.var(ddof=1) / (n1 * n0**2) + P0.var(ddof=1) / (n0 * n1**2))
            assert np.isclose(res.z[0], num / np.sqrt(den))
    assert abs(np.mean(rej) - 0.05) < 3 * np.sqrt(0.05 * 0.95 / 300)


def test_rank_studentised_valid_under_unequal_spread():
    """H0: relative effect 1/2 with a 4-fold SD difference and 15 vs 60 samples: the studentised
    permutation test holds its level, the unstudentised van Elteren score does not."""
    from scipy.stats import norm

    from microflow.inference.rank import stratified_rank_test

    rng = np.random.default_rng(7)
    ps, pv = [], []
    for rep in range(12):
        z = np.r_[np.ones(15), np.zeros(60)]
        x = np.where(z[:, None] == 1, rng.normal(0, 4, (75, 50)), rng.normal(0, 1, (75, 50)))
        r = stratified_rank_test(x, z, [np.arange(75)], B=399, seed=rep)
        ps.append(r.p)
        pv.append(2 * norm.sf(np.abs(r.z_ve)))
    rej_s, rej_v = np.mean(np.concatenate(ps) <= 0.05), np.mean(np.concatenate(pv) <= 0.05)
    assert abs(rej_s - 0.05) < 0.025 and rej_v > 0.10


def test_rank_omnibus_calibrated_and_detects_typical_shift():
    """Weighted rank omnibus: level ~ 0.05 under exchangeability; detects a median shift masked in the mean."""
    from microflow.inference.rank import stratified_rank_test

    rng = np.random.default_rng(11)
    w = rng.uniform(0.5, 2.0, 6)
    strata = [np.arange(0, 24), np.arange(24, 60)]
    rej = []
    for rep in range(300):
        r = np.random.default_rng(rep)
        x = r.lognormal(0, 1.5, size=(60, 6))
        z = np.r_[
            r.permutation(np.r_[np.ones(10), np.zeros(14)]),
            r.permutation(np.r_[np.ones(12), np.zeros(24)]),
        ]
        rej.append(stratified_rank_test(x, z, strata, B=199, seed=rep, weights=w).p_omnibus <= 0.05)
    assert abs(np.mean(rej) - 0.05) < 3 * np.sqrt(0.05 * 0.95 / 300)
    # most cases a little higher, a few controls very high: rank omnibus sees it
    z = np.r_[np.ones(30), np.zeros(30)]
    x = np.r_[rng.lognormal(0.8, 0.5, (30, 6)), rng.lognormal(0.0, 0.5, (30, 6))]
    x[30:33] *= 60
    assert x[:30].mean() < x[30:].mean()
    assert stratified_rank_test(x, z, [np.arange(60)], B=999, seed=0, weights=w).p_omnibus <= 0.01
