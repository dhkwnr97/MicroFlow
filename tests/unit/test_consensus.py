import itertools

import numpy as np
import pytest

from microflow.engine.consensus import kr_median, objective, projection, shared_core
from microflow.engine.space import TransportSpace
from microflow.tree.core import Tree
from tests.helpers import random_tree


def _flows(sp, rng, D):
    F = []
    for _ in range(D):
        d = rng.normal(size=sp.n_tips)
        d -= d.mean()
        F.append(sp.edge_values(d))
    return np.asarray(F)


def test_edgewise_median_breaks_conservation():
    # root -> {a, u}, u -> {b, c}; edge order (a, u, b, c)
    t = Tree.from_newick("(a:1,(b:1,c:1)u:1)r;")
    sp = TransportSpace(t)
    names = list(t.name[1:])
    assert names == ["a", "u", "b", "c"]
    F = np.array([[-1, 1, 1, 0], [-1, 1, 0, 1], [0, 0, 0, 0]], dtype=float)
    for f in F:
        assert sp.conservation_residual(f) == 0
    g_med = np.median(F, axis=0)
    np.testing.assert_array_equal(g_med, [-1, 1, 0, 0])
    assert sp.conservation_residual(g_med) == 1.0
    res = kr_median(sp, F)
    assert res.conservation_residual < 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_kr_median_is_optimal_and_feasible(seed):
    rng = np.random.default_rng(seed)
    t = random_tree(14, rng, multifurcate=bool(seed % 2))
    sp = TransportSpace(t)
    F = _flows(sp, rng, D=4 + seed % 2)
    res = kr_median(sp, F)
    assert res.conservation_residual < 1e-8
    # no feasible perturbation improves the objective
    for _ in range(300):
        d = rng.normal(size=sp.n_tips)
        d -= d.mean()
        cand = res.g + 0.05 * sp.edge_values(d)
        assert objective(sp, F, cand, res.weights) >= res.objective - 1e-9
    assert 0.0 <= res.shared_fraction <= 1.0


def test_kr_median_matches_grid_search_on_three_tips():
    t = Tree.from_newick("(a:1.3,(b:0.7,c:2.1)u:0.4)r;")
    sp = TransportSpace(t)
    rng = np.random.default_rng(9)
    F = _flows(sp, rng, D=4)
    res = kr_median(sp, F)
    best = np.inf
    grid = np.linspace(-2, 2, 401)
    for x, y in itertools.product(grid, grid):
        g = sp.edge_values(np.array([x, y, -x - y]))
        best = min(best, objective(sp, F, g, res.weights))
    assert res.objective <= best * (1 + 1e-6) + 1e-9  # stage-2 relaxation is 1e-7 relative


@pytest.mark.parametrize("seed", [0, 4])
def test_core_additivity_and_fraction_ordering(seed):
    rng = np.random.default_rng(seed)
    t = random_tree(25, rng)
    sp = TransportSpace(t)
    common = rng.normal(size=sp.n_tips)
    common -= common.mean()
    F = []
    for _ in range(4):
        d = common + 0.5 * rng.normal(size=sp.n_tips)
        d -= d.mean()
        F.append(sp.edge_values(d))
    F = np.asarray(F)
    core = shared_core(sp, F)
    med = kr_median(sp, F)
    assert core.conservation_residual < 1e-9
    for f in F:
        lhs = sp.kr_norm(f)
        rhs = sp.kr_norm(core.g) + sp.kr_norm(f - core.g)
        assert lhs == pytest.approx(rhs, abs=1e-9)
    assert 0 <= core.shared_fraction <= med.shared_fraction + 1e-9 <= 1 + 1e-9


def test_projection_is_minimiser():
    rng = np.random.default_rng(11)
    t = random_tree(20, rng)
    sp = TransportSpace(t)
    g = _flows(sp, rng, 1)[0]
    f = 0.7 * g + 0.3 * _flows(sp, rng, 1)[0]
    lam, s = projection(sp, f, g)
    grid = np.linspace(-3, 3, 6001)
    vals = [sp.kr_norm(f - x * g) for x in grid]
    assert sp.kr_norm(f - lam * g) <= min(vals) + 1e-9
    assert 0 <= s <= 1


def test_projection_share_bounds_and_sign():
    """S = 1 for the same flow, 0 for the opposite flow on the ray (lambda >= 0), within [0, 1]."""
    from microflow.engine.consensus import projection
    from microflow.engine.space import TransportSpace
    from tests.helpers import random_tree

    rng = np.random.default_rng(3)
    sp = TransportSpace(random_tree(6, rng))
    x, y = rng.dirichlet(np.ones(sp.n_tips), size=2)
    f = sp.edge_values(x - y)
    assert np.isclose(projection(sp, f, f, nonnegative=True)[1], 1.0)
    lam, s = projection(sp, f, -f, nonnegative=True)
    assert lam == 0.0 and np.isclose(s, 0.0)
    lam_s, s_signed = projection(sp, f, -f)
    assert np.isclose(lam_s, -1.0) and np.isclose(s_signed, 1.0)
    g = sp.edge_values(rng.dirichlet(np.ones(sp.n_tips)) - y)
    assert 0.0 <= projection(sp, f, g, nonnegative=True)[1] <= 1.0
