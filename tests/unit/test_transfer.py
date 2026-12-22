import numpy as np
import pytest

from microflow.engine.contrast import build_design
from microflow.engine.transfer import sensitivity, shrink


def test_shrink():
    f = np.array([[1, -1], [2, -2], [1, -1], [2, -2.0]])
    assert shrink(f, np.ones(4), np.ones(2)) in [0.6, 0.7]
    assert shrink(np.ones((5, 2)), np.ones(5), np.ones(2)) == 1
    assert shrink(np.zeros((4, 2)), np.ones(4), np.ones(2)) == 0
    with pytest.raises(ValueError):
        shrink(f[:3], np.ones(3), np.ones(2))


def test_resolution_direct():
    import pandas as pd

    x = np.array([[0.2, 0.1, 0.7], [0.3, 0.2, 0.5], [0.4, 0.1, 0.5], [0.6, 0.1, 0.3]])
    d = build_design(np.array([0.0, 0.0, 1.0, 1.0]), np.zeros(4))
    m = {"oral_periodontal": ["P"], "oral_upperGI": ["U"]}
    taxa = pd.DataFrame({"taxon": ["g__P", "g__U"], "net_mass_change": [0.25, -0.05]})
    rows = sensitivity(x, d, ["g__P", "g__U", ""], {2: {"g__P", "g__U"}}, m, taxa)
    np.testing.assert_allclose(taxa.allocation_low, [-0.35, -0.65])
    np.testing.assert_allclose(taxa.allocation_high, [0.65, 0.35])
    r = next(t for t in rows if t["target"] == "P - U")
    assert r["estimate"] == pytest.approx(0.30)
    assert r["low"] == pytest.approx(-0.70)
    assert r["high"] == pytest.approx(1.30)
    assert r["se"] == pytest.approx(np.sqrt(0.02))
    assert r["direction"] == "unresolved"


def test_adjusted_direct():
    import statsmodels.api as sm

    rng = np.random.default_rng(220)
    x = rng.dirichlet(np.ones(3), size=80)
    z = np.tile([0.0, 1.0], 40)
    group = np.repeat([0, 1], 40)
    c = rng.normal(size=80)
    des = build_design(z, group, c[:, None])
    rows = sensitivity(
        x, des, ["g__P", "g__U", "g__X"], {}, {"oral_periodontal": ["P"], "oral_upperGI": ["U"]}
    )
    ref = sm.OLS(x[:, 0] - x[:, 1], np.column_stack([z, np.ones(80), group, c, group * c])).fit(
        cov_type="HC3"
    )
    assert rows[-1]["se"] == pytest.approx(ref.bse[0])
    assert rows[-1]["estimate"] == pytest.approx(ref.params[0])


def test_saved_prediction(tmp_path):
    from microflow.analyze import analyze_many, prepare
    from microflow.concepts.design import AnalysisSpec, ContrastSpec
    from microflow.results import RunResult, save_run
    from tests.fixtures import synthetic_placement, synthetic_profiles

    pl = synthetic_placement()
    ps = synthetic_profiles(pl)
    ps.samples["study"] = np.repeat(["A", "B", "C", "D"], 40)
    data = prepare(ps, pl)
    spec = AnalysisSpec(
        contrasts=[
            ContrastSpec(
                name="trial",
                variable="disease",
                stratum="study",
                case_values=["case"],
                control_values=["control"],
                predict_study=True,
            )
        ],
        permutations=99,
        concentration_permutations=99,
        crossfit_splits=0,
    )

    def run():
        save_run(tmp_path, analyze_many(data, spec), data, spec)
        return RunResult.load(tmp_path)

    result = run()
    observed = result.flows["trial"]
    np.testing.assert_allclose(result.table("trial", "prediction").predicted_flow, 0.5 * observed)
    assert "P - U" in result.table("trial", "allocation").target.values
    spec.contrasts[0].predict_study = False
    result = run()
    np.testing.assert_array_equal(observed, result.flows["trial"])
    assert not list(tmp_path.rglob("prediction.parquet"))
