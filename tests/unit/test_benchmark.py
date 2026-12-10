import numpy as np

from microflow.analyze import prepare
from microflow.benchmark import Scenario, implant, pseudo_labels, run_benchmark, summarise
from tests.fixtures import synthetic_placement, synthetic_profiles


def test_pseudo_labels_balanced_within_strata():
    rng = np.random.default_rng(0)
    s = np.repeat(["a", "b", "c"], [10, 20, 31])
    z = pseudo_labels(s, 0.5, rng)
    assert [int(z[s == k].sum()) for k in "abc"] == [5, 10, 16]


def test_implant_scales_and_renormalises():
    rng = np.random.default_rng(0)
    X = rng.dirichlet(np.ones(6), size=4)
    Y = implant(X, np.array([1, 0, 1, 0], bool), np.array([0, 1]), 2.0, rng)
    assert np.allclose(Y.sum(1), 1)
    assert np.allclose(Y[1], X[1]) and np.allclose(Y[3], X[3])
    r = Y[0, :2] / Y[0, 2:].sum()
    assert np.allclose(r, 2 * X[0, :2] / X[0, 2:].sum())


def test_benchmark_null_and_signal():
    pl = synthetic_placement(n_tips=40, seed=2)
    ps = synthetic_profiles(pl, n=160, seed=2)
    data = prepare(ps, pl)
    strata = ps.samples["study"].to_numpy()
    sc = [
        Scenario("null", fold=1.0, target="none"),
        Scenario("x8", fold=8.0, target="clade", rank="genus"),
    ]
    df = run_benchmark(data, strata, sc, n_rep=3, B=499, seed=1)
    s = summarise(df).set_index("scenario")
    assert s.loc["x8", "omnibus_reject"] == 1.0 and s.loc["x8", "detect_rate"] >= 2 / 3
    assert s.loc["null", "mean_fdp"] <= 0.34  # at most one replicate with a false discovery


def test_benchmark_non_exchangeable_nulls_run():
    pl = synthetic_placement(n_tips=40, seed=3)
    ps = synthetic_profiles(pl, n=200, seed=3)
    data = prepare(ps, pl)
    strata = ps.samples["study"].to_numpy()
    sc = [
        Scenario("het", target="hetero_null", case_fraction=0.25),
        Scenario("conf_adj", target="confounded_null", adjust=True),
    ]
    df = run_benchmark(data, strata, sc, n_rep=2, B=199, seed=4)
    assert set(df.scenario) == {"het", "conf_adj"} and (df.n_true == 0).all()
    assert df.loc[df.scenario == "conf_adj", "adjusted"].all()
