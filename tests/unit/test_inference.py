import numpy as np
import pytest
from scipy import stats

from microflow.engine.contrast import build_design, estimate
from microflow.engine.space import TransportSpace
from microflow.inference.hierarchy import build_hierarchy
from microflow.inference.multiplicity import (
    bh,
    by,
    partial_conjunction,
    partial_conjunction_directional,
    simes_sets,
    tree_bh,
)
from microflow.inference.permutation import run_permutations
from microflow.inference.tails import gpd_tail_pvalue
from tests.helpers import random_profiles, random_tree


def test_bh_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.2, 0.5, np.nan])
    adj = bh(p)
    # by hand: sorted 0.01,0.03,0.04,0.2,0.5 (m=5) -> raw 0.05,0.075,0.0667,0.25,0.5,
    # step-up minimum from the top -> 0.05, 0.0667, 0.0667, 0.25, 0.5
    np.testing.assert_allclose(adj[:5], [0.05, 0.2 / 3, 0.2 / 3, 0.25, 0.5])
    assert np.isnan(adj[5])
    assert np.all(by(p[:5]) >= adj[:5])


def test_partial_conjunction():
    P = np.array([[0.001, 0.2], [0.01, 0.01], [0.5, 0.02]])
    np.testing.assert_allclose(partial_conjunction(P, 2), [min(1, 2 * 0.01), min(1, 2 * 0.02)])
    np.testing.assert_allclose(partial_conjunction(P, 1), [3 * 0.001, 3 * 0.01])
    pp, d = partial_conjunction_directional(P, np.ones_like(P), 2)
    np.testing.assert_allclose(pp, 2 * np.array([0.02, 0.04]))
    assert np.all(d == 1)


def test_tree_bh_levels():
    parent = np.array([-1, -1, 0, 0, 1])
    p = np.array([0.001, 0.6, 0.01, 0.9, 0.001])
    r = tree_bh(parent, p, q=0.05)
    assert r.selected.tolist() == [True, False, True, False, False]
    assert r.level_q[2] == pytest.approx(0.05 * 1 / 2)


def test_permutation_pvalues_uniform_under_null_and_match_se():
    rng = np.random.default_rng(0)
    t = random_tree(25, rng)
    sp = TransportSpace(t)
    X = random_profiles(80, t.n_tips, rng)
    strata = rng.integers(0, 3, size=80).astype(str)
    pv = []
    for s in range(60):
        y = (np.random.default_rng(s).random(80) < 0.4).astype(float)
        des = build_design(y, strata)
        res = estimate(sp, X, des)
        pr = run_permutations(sp, X, des, res.flow, B=199, seed=s, keep_tail=0)
        pv.append(pr.p_omnibus)
    ks = stats.kstest(np.asarray(pv), "uniform")
    assert ks.pvalue > 0.01


def test_permutation_detects_planted_signal_and_taxon_tests():
    rng = np.random.default_rng(1)
    t = random_tree(30, rng)
    sp = TransportSpace(t)
    n = 120
    X = random_profiles(n, t.n_tips, rng)
    y = (rng.random(n) < 0.5).astype(float)
    X[y == 1, 0] += 0.3
    X /= X.sum(1, keepdims=True)
    strata = np.array(["a"] * n)
    des = build_design(y, strata)
    res = estimate(sp, X, des)
    # column k of X is analysis tip k (preorder); taxa: first half genus A, rest genus B
    lin = np.array(
        [
            ["d__B", "p__X", "c__1", "o__1", "f__1", "g__A" if i < 15 else "g__B", f"s__{i}"]
            for i in range(t.n_tips)
        ],
        dtype=object,
    )
    H = build_hierarchy(sp, lin)
    pr = run_permutations(sp, X, des, res.flow, B=499, seed=2)
    p_taxon = simes_sets(pr.p_edge_gpd, H.matrix)
    pend = sp.tip_edge[0]
    assert p_taxon[list(H.names).index("s__0")] <= 2 / 500
    assert pr.p_edge[pend] <= 2 / 500
    assert pr.p_omnibus <= 2 / 500
    assert p_taxon.shape == (H.names.size,)


def test_gpd_tail_reasonable_for_exponential():
    rng = np.random.default_rng(2)
    B = 9999
    null = rng.exponential(1.0, size=B)
    top = np.sort(null)[-251:]
    x = 12.0  # far beyond the largest of 9999 draws (about 9.2)
    p = gpd_tail_pvalue(top, x, B)
    assert p is not None
    assert 0.1 * np.exp(-x) < p < 10 * np.exp(-x)


def test_hierarchy_edges_match_indicator_definition():
    from microflow.inference.hierarchy import build_hierarchy

    rng = np.random.default_rng(9)
    t = random_tree(60, rng)
    sp = TransportSpace(t)
    gen = rng.integers(0, 7, size=t.n_tips)  # deliberately non-monophyletic genera
    lin = np.array(
        [
            ["d__B", "p__X", f"c__{g % 2}", f"o__{g % 3}", f"f__{g % 4}", f"g__{g}", f"s__{i}"]
            for i, g in enumerate(gen)
        ],
        dtype=object,
    )
    H = build_hierarchy(sp, lin)
    M = H.matrix.tocsc()
    for j, (name, rank) in enumerate(zip(H.names, H.ranks, strict=True)):
        r = ["domain", "phylum", "class", "order", "family", "genus", "species"].index(rank)
        mask = np.array([lin[i, r] == name for i in range(t.n_tips)])
        expect = np.flatnonzero(sp.indicator_edges(mask))
        got = np.sort(M.indices[M.indptr[j] : M.indptr[j + 1]])
        assert np.array_equal(got, expect), name


def test_technical_flag_and_stem_edges():
    import scipy.sparse as sps

    from microflow.analyze import stem_edges, technical_flag

    mass = np.array([5e-5, 5e-5, 0.02, 1e-6])
    flag = technical_flag(mass, np.array([0.4, 0.9, 0.1, 0.5]), np.array([0.95, 0.8, 0.9, 0.45]))
    assert flag.tolist() == [
        True,
        False,
        False,
        False,
    ]  # rare + presence gap; abundant never flagged
    M = sps.csc_matrix(np.array([[1, 0], [1, 1], [0, 1], [1, 0]]))
    assert stem_edges(M, np.array([0.1, 0.5, 0.2, 0.9])).tolist() == [3, 1]


def test_rank_strata_cross_categorical_and_bin_continuous():
    import pandas as pd

    from microflow.analyze import rank_strata
    from microflow.concepts.design import ContrastSpec

    smp = pd.DataFrame(
        {
            "g": ["a", "b"] * 6,
            "study": ["s1"] * 6 + ["s2"] * 6,
            "sex": ["f", "f", "m", "m", "f", None] * 2,
            "age": np.arange(12.0),
        }
    )
    rows = np.arange(12)
    base = dict(name="c", variable="g", case_values=["a"], control_values=["b"], stratum="study")
    st, note = rank_strata(
        smp, ContrastSpec(**base, covariates=["sex"]), rows, smp.study.to_numpy()
    )
    assert (
        sorted(len(x) for x in st) == [2, 2, 3, 3] and "sex" in note
    )  # study x sex; missing sex dropped
    st, note = rank_strata(
        smp, ContrastSpec(**base, covariates=["age"]), rows, smp.study.to_numpy()
    )
    # tertiles of age within each study (6 samples each -> 3 groups of 2)
    assert sorted(len(x) for x in st) == [2] * 6 and "tertiles of age" in note
    st, note = rank_strata(
        smp, ContrastSpec(**base, covariates=["age", "sex"]), rows, smp.study.to_numpy()
    )
    assert "sex" in note and "age" in note and all(len(x) >= 2 for x in st)


def test_technical_flag_requires_significant_presence_gap():
    from microflow.analyze import technical_flag

    mass = np.array([5e-5, 5e-5])
    p1, p0 = np.array([0.6, 0.95]), np.array([0.2, 0.40])
    # 5 vs 5 samples: a 40-point gap is chance; 40 vs 40: a 55-point gap is not
    assert not technical_flag(mass[:1], p1[:1], p0[:1], 5, 5).any()
    assert technical_flag(mass[1:], p1[1:], p0[1:], 40, 40).all()
