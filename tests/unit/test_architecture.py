import itertools

import numpy as np
import pytest

from microflow.engine.architecture import (
    ModuleSet,
    concentration,
    depth_profile,
    gini,
    lorenz,
    module_influx,
    node_shared_rank,
)
from microflow.engine.crossfit import crossfit_kr
from microflow.engine.nosology import flow_distances, sqrt_pcoa
from microflow.engine.space import TransportSpace
from tests.helpers import random_profiles, random_tree


def _antichains(t):
    """All antichains of non-root nodes (small trees only)."""
    nodes = list(range(1, t.n_nodes))
    anc = {v: set() for v in nodes}
    for v in nodes:
        u = int(t.parent[v])
        while u > 0:
            anc[v].add(u)
            u = int(t.parent[u])
    for r in range(0, len(nodes) + 1):
        for comb in itertools.combinations(nodes, r):
            s = set(comb)
            if all(not (anc[v] & s) for v in comb):
                yield comb


def test_lorenz_matches_bruteforce():
    rng = np.random.default_rng(0)
    t = random_tree(7, rng)
    sp = TransportSpace(t)
    f = sp.edge_values(rng.normal(size=t.n_tips))
    K = sp.node_content(f)
    tips = sp.tips_below()
    best = np.zeros(t.n_tips + 1)
    for ch in _antichains(t):
        k = sum(int(tips[v]) for v in ch)
        val = sum(K[v] for v in ch)
        best[k:] = np.maximum(best[k:], val)
    best /= K[0]
    L = lorenz(sp, f)
    np.testing.assert_allclose(L, best, atol=1e-12)
    assert L[-1] == pytest.approx(1.0)
    assert np.all(np.diff(L) >= -1e-12)


def test_concentration_and_gini_bounds():
    rng = np.random.default_rng(1)
    t = random_tree(50, rng)
    sp = TransportSpace(t)
    d = np.zeros(t.n_tips)
    d[0], d[1] = 1.0, -1.0
    L = lorenz(sp, sp.edge_values(d))
    assert concentration(L, 0.1) == pytest.approx(1.0)
    assert -1 <= gini(L) <= 1


def test_depth_profile_and_modules():
    rng = np.random.default_rng(2)
    t = random_tree(8, rng)
    sp = TransportSpace(t)
    lin = np.array(
        [["d__B", "p__X", "c__1", "o__1", "f__1", f"g__{i % 3}", f"s__{i}"] for i in range(8)],
        dtype=object,
    )
    sh = node_shared_rank(sp, lin)
    assert np.all(sh[t.tip_nodes] == 7)
    f = sp.edge_values(rng.normal(size=8) - 0)
    prof = depth_profile(sp, f, sh)
    assert sum(prof.values()) == pytest.approx(1.0)
    mods = ModuleSet.from_genera({"m": ["0"]}, lin)
    tip = rng.normal(size=8)
    tip -= tip.mean()
    np.testing.assert_allclose(module_influx(tip, mods), [tip[[0, 3, 6]].sum()])


def test_sqrt_pcoa_has_no_negative_eigenvalues():
    rng = np.random.default_rng(3)
    t = random_tree(60, rng)
    sp = TransportSpace(t)
    F = sp.edge_values(rng.normal(size=(12, t.n_tips)))
    delta = flow_distances(sp, F)
    pc = sqrt_pcoa(delta)
    assert pc.min_eigenvalue > -1e-8 * np.abs(pc.eigenvalues).max()


def test_crossfit_is_centred_under_null():
    rng = np.random.default_rng(4)
    t = random_tree(30, rng)
    sp = TransportSpace(t)
    X = random_profiles(160, t.n_tips, rng)
    strata = rng.integers(0, 2, size=160).astype(str)
    vals = []
    for s in range(60):
        y = (np.random.default_rng(100 + s).random(160) < 0.5).astype(float)
        m, _ = crossfit_kr(sp, X, y, strata, n_splits=2, seed=s)
        vals.append(m)
    vals = np.asarray(vals)
    # mean within 3 standard errors of zero
    assert abs(vals.mean()) < 3 * vals.std(ddof=1) / np.sqrt(vals.size)


def test_coherence_detects_clustered_effects_and_is_calibrated():
    from microflow.engine.architecture import coherence
    from microflow.inference.nulls import concentration_null

    rng = np.random.default_rng(10)
    t = random_tree(80, rng)
    sp = TransportSpace(t)
    strata = np.zeros(t.n_tips, dtype=int)
    # clustered: one big clade up, the rest down -> large internal-edge share
    v = max(range(1, t.n_nodes), key=lambda u: min(t.size[u], t.n_nodes - t.size[u]))
    d = np.full(t.n_tips, -1.0)
    d[t.tip_lo[v] : t.tip_hi[v]] = 1.0
    d -= d.mean()
    d *= rng.uniform(0.5, 1.5, size=d.size)
    d -= d.mean()
    ct = concentration_null(sp, d, strata, B=199, seed=1)
    assert ct.p_coherence <= 0.01
    assert ct.coherence_ratio > 1
    # unstructured effects: p-values roughly uniform
    ps = []
    for s in range(40):
        dd = np.random.default_rng(s).normal(size=t.n_tips)
        dd -= dd.mean()
        ps.append(concentration_null(sp, dd, strata, B=99, seed=s).p_coherence)
    assert 0.3 < np.mean(ps) < 0.7
    assert 0 <= coherence(sp, sp.edge_values(d)) <= 1


def test_calibrated_coherence_null_and_clade_signal():
    from microflow.engine.contrast import build_design, estimate
    from microflow.inference.nulls import calibrated_coherence

    rng = np.random.default_rng(4)
    t = random_tree(60, rng)
    sp = TransportSpace(t)
    n = 240
    v = max(
        range(1, t.n_nodes),
        key=lambda u: min(t.size[u], 3 * t.n_tips // 10) if t.size[u] <= 0.3 * t.n_tips else 0,
    )
    clade = np.arange(t.tip_lo[v], t.tip_hi[v])
    strata = np.repeat(["s1", "s2"], n // 2)

    def sim(seed, kind):
        r = np.random.default_rng(seed)
        X = r.dirichlet(np.full(t.n_tips, 0.5), size=n)
        z = (r.random(n) < 0.5).astype(float)
        if kind == "clade":
            X[np.ix_(z == 1, clade)] *= 2.5
        X /= X.sum(1, keepdims=True)
        return X, z

    def p_of(seed, kind):
        X, z = sim(seed, kind)
        des = build_design(z, strata)
        tip = estimate(sp, X, des, with_se=False).tip
        return calibrated_coherence(
            sp, X, z, strata, None, tip, baseline_controls=True, B1=49, B2=49, seed=seed
        ).p

    assert p_of(0, "clade") <= 0.05
    ps = [p_of(s, "null") for s in range(12)]
    assert 0.2 < np.mean(ps) < 0.8  # global null: p roughly uniform (mean 0.5)
