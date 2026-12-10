import numpy as np
import pandas as pd
import pytest

from microflow.analyze import prepare
from microflow.atlas import Atlas, build_atlas, compare_run, compare_with_null
from microflow.atlas.project import UnionSpace
from microflow.engine.space import TransportSpace
from microflow.results import RunResult
from microflow.taxonomy.gtdb import GTDBReference
from tests.fixtures import make_synthetic_run, synthetic_placement, synthetic_profiles


def fake_reference(pl):
    t = pl.tree
    leaf = {str(t.name[v]): int(v) for v in t.tip_nodes}
    lin = {str(t.name[v]): list(pl.tip_lineage[i]) for i, v in enumerate(t.tip_nodes)}
    return GTDBReference("synthetic", t, leaf, {}, lin, 1.0, False)


@pytest.fixture(scope="module")
def run_and_atlas(tmp_path_factory):
    d = tmp_path_factory.mktemp("atl")
    run = make_synthetic_run(d / "run", B=99)
    atl = build_atlas(run, d / "atlas")
    return run, atl


def test_atlas_roundtrip(run_and_atlas):
    run, atl = run_and_atlas
    a = Atlas.load(atl)
    assert set(a.contrasts) == {"Disease A", "Disease B", "Age"}
    eff = a.tip_effects()
    assert {"Disease A", "consensus_lp"} <= set(eff.columns)
    assert a.flows("Disease A").shape[0] == RunResult.load(run).flows.shape[0]


def test_self_comparison_is_exact(run_and_atlas):
    run, atl = run_and_atlas
    pl = synthetic_placement()
    ref = fake_reference(pl)
    cmp = compare_run(run, atl, ref=ref)
    same = cmp[cmp.user_contrast == cmp.atlas_contrast].set_index("user_contrast")
    assert np.allclose(same["explained"], 1.0) and np.allclose(same["lambda"], 1.0)
    assert np.allclose(same.loc[["Disease A", "Disease B"], "distance"], 0.0, atol=1e-12)
    assert np.isnan(same.loc["Age", "distance"])  # per-unit slope: no raw distance
    # KR norms on the union tree equal those on the run's own tree
    r = RunResult.load(run)
    sp = TransportSpace(pl.tree)
    kr_own = float(sp.kr_norm(r.flows["Disease A"].to_numpy()))
    assert np.isclose(same.loc["Disease A", "kr_user"], kr_own)


def test_union_tree_preserves_kr_on_subset(run_and_atlas):
    run, atl = run_and_atlas
    pl = synthetic_placement()
    ref = fake_reference(pl)
    r = RunResult.load(run)
    sub = r.tips.iloc[::2]  # a user who observed half of the tips
    us = UnionSpace(ref, sub)
    d = sub["delta::Disease A"].to_numpy()
    d = d - d.mean()  # a valid (sum-zero) tip effect
    f_small = us.space.edge_values(us.lift(sub["tip"], d))
    us2 = UnionSpace(ref, r.tips)
    f_big = us2.space.edge_values(us2.lift(sub["tip"], d))
    assert np.isclose(us.space.kr_norm(f_small), us2.space.kr_norm(f_big))


def test_null_is_calibrated_and_detects_alignment():
    pl = synthetic_placement()
    ref = fake_reference(pl)
    ps = synthetic_profiles(pl, n=200, seed=3)
    data = prepare(ps, pl)
    from microflow.concepts.design import ContrastSpec

    tips = pd.DataFrame(
        data.tip_lineage,
        columns=["domain", "phylum", "class", "order", "family", "genus", "species"],
    )
    tips.insert(0, "tip", [str(t) for t in pl.tree.tip_names])
    # atlas direction = the planted signal: tip 2 gains, every other tip loses in proportion
    m = data.X.mean(axis=0)
    delta = -0.2 * m / (1 - m[2])
    delta[2] = 0.2
    tips["delta::planted"] = delta
    tips["delta::random"] = np.random.default_rng(1).normal(size=delta.size) * 0.01
    tips["delta::random"] -= tips["delta::random"].mean()

    class _A:  # minimal in-memory atlas
        manifest = {
            "contrasts": {"planted": {"kind": "binary"}, "random": {"kind": "binary"}},
            "reference": "synthetic",
        }

    a = _A()
    a.tips = tips
    a.tip_effects = lambda include_consensus=True: tips.set_index("tip")[
        ["delta::planted", "delta::random"]
    ].rename(columns=lambda c: c.split("::")[1])
    spec = ContrastSpec(
        name="A",
        variable="disease",
        case_values=["case"],
        control_values=["control"],
        stratum="study",
    )
    out = compare_with_null(data, spec, a, ref, B=199, seed=0).set_index("atlas_contrast")
    assert out.loc["planted", "p_explained"] < 0.05
    # a contrast with no signal (random labels) should not align beyond chance
    spec2 = ContrastSpec(
        name="B",
        variable="disease2",
        case_values=["case"],
        control_values=["control"],
        stratum="study",
    )
    out2 = compare_with_null(data, spec2, a, ref, B=199, seed=1).set_index("atlas_contrast")
    assert out2.loc["planted", "p_explained"] > 0.01
