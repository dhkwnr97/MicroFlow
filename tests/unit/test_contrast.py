import numpy as np

from microflow.engine.contrast import build_design, estimate
from microflow.engine.space import TransportSpace
from tests.helpers import explicit_A, random_profiles, random_tree


def _data(seed=0, n=90, p=20, k=3):
    rng = np.random.default_rng(seed)
    t = random_tree(p, rng)
    sp = TransportSpace(t)
    X = random_profiles(n, t.n_tips, rng)
    strata = rng.integers(0, k, size=n).astype(str)
    y = (rng.random(n) < 0.4).astype(float)
    return rng, t, sp, X, strata, y


def test_binary_no_covariates_equals_cmh_weighted_mean_difference():
    rng, t, sp, X, strata, y = _data()
    des = build_design(y, strata)
    res = estimate(sp, X, des, with_se=False)
    A = explicit_A(t)
    num, den = 0.0, 0.0
    for k in np.unique(strata):
        m = strata == k
        n1, n0 = (y[m] == 1).sum(), (y[m] == 0).sum()
        if n1 == 0 or n0 == 0:
            continue
        diff = X[m & (y == 1)].mean(0) - X[m & (y == 0)].mean(0)
        w = n1 * n0 / (n1 + n0)
        num = num + w * diff
        den += w
    np.testing.assert_allclose(res.flow, A @ (num / den), atol=1e-12)
    # mass conservation: the estimated flow is a valid flow
    assert sp.conservation_residual(res.flow) < 1e-12


def test_covariate_adjusted_equals_ols_with_stratum_interactions():
    rng, t, sp, X, strata, y = _data(seed=1)
    c = rng.normal(size=(len(y), 2))
    des = build_design(y, strata, c)
    res = estimate(sp, X, des, with_se=False)
    # explicit OLS per edge: m ~ y + stratum dummies + stratum x covariate interactions
    M = sp.edge_values(X)
    cols = [y]
    for k in np.unique(strata):
        d = (strata == k).astype(float)
        cols += [d, d * c[:, 0], d * c[:, 1]]
    Z = np.column_stack(cols)
    beta = np.linalg.lstsq(Z, M, rcond=None)[0][0]
    np.testing.assert_allclose(res.flow, beta, atol=1e-10)


def test_continuous_predictor_and_dropped_strata():
    rng, t, sp, X, strata, _ = _data(seed=2)
    z = rng.normal(size=len(strata))
    z[strata == "0"] = 1.0  # no variation -> dropped
    des = build_design(z, strata)
    assert "0" in des.dropped_strata
    res = estimate(sp, X, des)
    assert np.all(np.isfinite(res.flow))


def test_hc3_se_approximates_permutation_sd_under_exchangeable_null():
    # HC3 is a sampling-variance estimator; under exchangeability it should be close to the
    # permutation SD (slightly larger in small samples because of the leverage correction).
    rng, t, sp, X, strata, y = _data(seed=3, n=120)
    des = build_design(y, strata)
    res = estimate(sp, X, des)
    sims = []
    for _ in range(4000):
        yp = y.copy()
        for k in np.unique(strata):
            idx = np.flatnonzero(strata == k)
            yp[idx] = yp[rng.permutation(idx)]
        sims.append(estimate(sp, X, build_design(yp, strata), with_se=False).flow)
    sd = np.std(np.asarray(sims), axis=0, ddof=1)
    ok = res.se > 1e-6
    rel = np.abs(sd[ok] / res.se[ok] - 1)
    assert np.median(rel) < 0.08
    assert np.max(rel) < 0.25


def test_paired_design_is_within_subject():
    rng = np.random.default_rng(7)
    t = random_tree(15, rng)
    sp = TransportSpace(t)
    n_sub = 30
    base = random_profiles(n_sub, t.n_tips, rng)
    shift = np.zeros(t.n_tips)
    shift[0] = 0.05
    shift[1] = -0.05
    post = np.clip(base + shift, 0, None)
    post /= post.sum(1, keepdims=True)
    X = np.vstack([base, post])
    subj = np.concatenate([np.arange(n_sub), np.arange(n_sub)]).astype(str)
    time = np.concatenate([np.zeros(n_sub), np.ones(n_sub)])
    res = estimate(sp, X, build_design(time, subj), with_se=False)
    np.testing.assert_allclose(res.tip, (post - base).mean(0), atol=1e-12)
