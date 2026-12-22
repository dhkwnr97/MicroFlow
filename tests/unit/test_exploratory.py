import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from microflow.engine.exploratory import bounds, oral_effects, predict_study


@pytest.mark.parametrize("rho", [0, 0.17, 0.5, 1])
def test_bounds_lp(rho):
    rng = np.random.default_rng(4)
    x = rng.dirichlet(np.ones(4), size=7)
    w = rng.normal(size=len(x))
    w -= w.mean()
    lower = np.array([-1, 0, 1, -1])
    h = np.array([1, 1, 1, 0])
    b = bounds(x, w, lower, h, rho)
    eye = np.eye(len(w))
    A = np.array([a - c for a, c in itertools.permutations(eye, 2)])
    for i, sign in enumerate([1, -1]):
        val = 0.0
        for j, col in enumerate(x.T):
            opt = linprog(
                sign * w * col, A, np.full(len(A), rho * (h[j] - lower[j])), bounds=(lower[j], h[j])
            )
            assert opt.success
            val += opt.fun * sign
        assert b[i] == pytest.approx(val)


def test_direct_covariance():
    p = np.array([0, 0.1, 0.2, 0.3])
    y, se = oral_effects(p, p, [0, 0, 1, 1])
    np.testing.assert_allclose(y, [0.2, 0.2, 0, 0.4], atol=1e-12)
    assert se[2] == 0
    assert se[0] == pytest.approx(0.1)
    assert se[3] == pytest.approx(2 * se[0])


def test_prediction():
    args = ([-0.01, 0.01], [0.002, 0.002])
    w, m, s, p = predict_study(*args, 0)
    assert p == pytest.approx(0.5)
    w2, m2, s2, _ = predict_study(*args, 0.003)
    np.testing.assert_allclose(w, w2)
    np.testing.assert_allclose(s2**2 - s**2, 0.003**2)
    np.testing.assert_allclose(m, m2)
    args = ([-0.001, 0.012, 0.002], [0.01, 0.003, 0.001], 0.004)
    assert predict_study(*args)[3] == pytest.approx(predict_study(*args, nodes=8192)[3], abs=1e-6)
    with pytest.raises(ValueError):
        predict_study([0.1, 0.2], [0, 0.1], 0)
    with pytest.raises(ValueError):
        bounds([[1]], [-1], [1], [0])
