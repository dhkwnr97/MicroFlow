r"""Compare a user's flows with the atlas on a common tree.

Common tree.  Every analysis tree is a pruning of the same reference (GTDB r226,
archaea joined at a synthetic root) with pseudo-tips for features resolved above
species.  Pruning with suppression of unary nodes preserves path lengths, and a
tip with zero effect contributes nothing to any edge flow, so the KR norm of a
flow is the same on any tree that contains its support.  We therefore build the
pruned reference over the *union* of user and atlas tips and compute every
quantity there exactly.

Per (user contrast u, atlas contrast d), with flows f_u, f_d on the union tree:

* ``kr_user``, ``kr_atlas``      transport magnitudes :math:`\lVert f\rVert_{KR}`;
* ``distance``                  :math:`\lVert f_u - f_d\rVert_{KR}` (same unit only:
  both binary case-minus-control contrasts);
* ``shape_distance``            :math:`\lVert f_u/\lVert f_u\rVert - f_d/\lVert f_d\rVert\rVert_{KR}\in[0,2]`;
* ``lambda``, ``explained``      :math:`\lambda^*=\arg\min_{\lambda\ge0}\lVert f_u-\lambda f_d\rVert_{KR}`
  and :math:`S = 1-\lVert f_u-\lambda^* f_d\rVert/\lVert f_u\rVert\in[0,1]`, the share of the
  user's transport explained by the atlas direction (a flow opposite to the atlas
  has S = 0); ``lambda_signed`` is the unconstrained minimiser;
* ``sign_agreement``            :math:`\sum_e b_e|f_{u,e}|\,1[f_{u,e}f_{d,e}>0]/\lVert f_u\rVert`.

Calibration (:func:`compare_with_null`): the user's labels are permuted within
strata (Freedman-Lane, as in the main test), giving null flows whose ``explained``
values form the reference distribution; :math:`p=(1+\#\{S^*\ge S\})/(B+1)` and BH
across atlas contrasts.  The atlas flow is held fixed (conditional test): a small
p says the user's shift exists *and* points in the atlas direction more than a
random relabelling would.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from microflow.atlas.package import LINEAGE_COLUMNS, Atlas
from microflow.engine.consensus import projection
from microflow.engine.contrast import Design, residualise
from microflow.engine.space import TransportSpace
from microflow.inference.multiplicity import bh
from microflow.taxonomy.gtdb import RANK_NAMES, GTDBReference
from microflow.taxonomy.placement import build_analysis_tree

_PSEUDO = re.compile(r"#(\d+)$")


def _tip_table(ref: GTDBReference, tips: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in tips.iterrows():
        key = str(r["tip"])
        if key in ref.leaf_node:
            node, rank = ref.leaf_node[key], "species"
        else:
            m = _PSEUDO.search(key)
            if not m:
                raise KeyError(
                    f"tip {key!r} is not a reference leaf or pseudo-tip of {ref.release}"
                )
            node = int(m.group(1))
            lin_k = [str(r.get(c, "") or "") for c in LINEAGE_COLUMNS]
            deepest = max((i for i, v in enumerate(lin_k) if v), default=0)
            rank = RANK_NAMES[deepest]
        lin = [str(r.get(c, "") or "") for c in LINEAGE_COLUMNS]
        rows.append(
            {
                "feature_id": key,
                "target_node": node,
                "resolved_rank": rank,
                "method": "atlas",
                "lineage": lin,
            }
        )
    return pd.DataFrame(rows)


class UnionSpace:
    """Pruned reference over the union of several tip sets, with index maps."""

    def __init__(self, ref: GTDBReference, *tip_tables: pd.DataFrame):
        allt = pd.concat([t[["tip", *[c for c in LINEAGE_COLUMNS if c in t]]] for t in tip_tables])
        allt = allt.drop_duplicates("tip").reset_index(drop=True)
        pl = build_analysis_tree(ref, _tip_table(ref, allt))
        self.placement = pl
        self.space = TransportSpace(pl.tree)
        self.index = {str(n): i for i, n in enumerate(pl.tree.tip_names)}

    def lift(self, keys, values: np.ndarray) -> np.ndarray:
        """Tip effects given on ``keys`` -> tip vector (or matrix rows) on the union tree."""
        idx = np.array([self.index[str(k)] for k in keys], dtype=np.int64)
        v = np.asarray(values, dtype=float)
        out = np.zeros((*v.shape[:-1], self.space.n_tips))
        out[..., idx] = v
        return out


def _metrics(sp: TransportSpace, fu: np.ndarray, fd: np.ndarray, same_unit: bool) -> dict:
    ku, kd = float(sp.kr_norm(fu)), float(sp.kr_norm(fd))
    lam, s = projection(sp, fu, fd, nonnegative=True)
    lam_signed, _ = projection(sp, fu, fd)
    agree = float(np.sum(sp.b * np.abs(fu) * (fu * fd > 0)) / ku) if ku > 0 else np.nan
    shape = float(sp.kr_norm(fu / ku - fd / kd)) if ku > 0 and kd > 0 else np.nan
    return {
        "kr_user": ku,
        "kr_atlas": kd,
        "distance": float(sp.kr_norm(fu - fd)) if same_unit else np.nan,
        "shape_distance": shape,
        "lambda": lam,
        "lambda_signed": lam_signed,
        "explained": s,
        "sign_agreement": agree,
    }


def compare_tip_effects(
    user: pd.DataFrame,
    user_tips: pd.DataFrame,
    atlas: Atlas,
    ref: GTDBReference,
    *,
    user_kinds: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Descriptive comparison.  ``user``: tips x contrasts table of tip effects (index = tip key)."""
    if atlas.reference and ref.release != atlas.reference:
        raise ValueError(f"atlas built on {atlas.reference}, reference loaded is {ref.release}")
    us = UnionSpace(ref, user_tips, atlas.tips)
    sp = us.space
    A = atlas.tip_effects()
    fa = {d: sp.edge_values(us.lift(A.index, A[d].to_numpy())) for d in A.columns}
    kinds = user_kinds or {}
    akinds = {
        d: (atlas.manifest["contrasts"].get(d, {}) or {}).get("kind", "binary") for d in A.columns
    }
    rows = []
    for u in user.columns:
        fu = sp.edge_values(us.lift(user.index, user[u].to_numpy()))
        for d, fd in fa.items():
            same = kinds.get(u, "binary") in ("binary", "paired") and akinds.get(d, "binary") in (
                "binary",
                "paired",
            )
            rows.append({"user_contrast": u, "atlas_contrast": d, **_metrics(sp, fu, fd, same)})
    return pd.DataFrame(rows)


FEW_STUDIES = 4


def add_atlas_support(df: pd.DataFrame, atlas) -> pd.DataFrame:
    """Add how many studies and samples each atlas contrast rests on (fewer than 4 studies: weak)."""
    man = (getattr(atlas, "manifest", None) or {}).get("contrasts", {}) or {}
    df = df.copy()
    df["atlas_n_studies"] = [man.get(d, {}).get("n_strata") for d in df["atlas_contrast"]]
    df["atlas_n_samples"] = [man.get(d, {}).get("n_samples") for d in df["atlas_contrast"]]
    return df


def compare_run(run_dir, atlas_dir, ref: GTDBReference | None = None) -> pd.DataFrame:
    """Descriptive comparison of a saved run with an atlas (no permutation null)."""
    from microflow.results import RunResult

    run = RunResult.load(run_dir)
    atlas = Atlas.load(atlas_dir)
    if ref is None:
        from microflow.api import load_reference

        ref = load_reference(release=atlas.reference.lstrip("r"))
    cols = [
        c
        for c in run.tips.columns
        if c.startswith("delta::") and not c.startswith("delta::consensus")
    ]
    user = run.tips.set_index("tip")[cols]
    user.columns = [c.split("::", 1)[1] for c in cols]
    kinds = {n: run.summary["contrasts"][n].get("kind", "binary") for n in user.columns}
    return compare_tip_effects(user, run.tips, atlas, ref, user_kinds=kinds)


def permuted_tip_effects(X: np.ndarray, design: Design, B: int, *, seed: int = 0, chunk: int = 100):
    """Yield blocks (b, n_tips) of tip effects under within-stratum permutation of the predictor."""
    rng = np.random.default_rng(seed)
    R = [residualise(X, st) for st in design.strata]
    done = 0
    while done < B:
        m = min(chunk, B - done)
        num = np.zeros((m, X.shape[1]))
        for st, Rk in zip(design.strata, R, strict=True):
            P = np.vstack([rng.permutation(st.xt) for _ in range(m)])
            num += P @ Rk
        done += m
        yield num / design.denom


def compare_with_null(
    data,
    spec,
    atlas: Atlas,
    ref: GTDBReference,
    *,
    B: int = 999,
    seed: int = 0,
    covariates: bool = True,
) -> pd.DataFrame:
    """Comparison of one user contrast with every atlas contrast, with permutation p-values.

    data: :class:`microflow.analyze.AnalysisData`; spec: the user's ContrastSpec.
    """
    from microflow.analyze import covariate_matrix, predictor
    from microflow.engine.contrast import build_design, estimate

    z = predictor(data.samples, spec)
    strata = (
        data.samples[spec.stratum].astype(str).to_numpy()
        if spec.stratum
        else np.full(len(z), "all")
    )
    C, _ = covariate_matrix(data.samples, spec.covariates) if covariates else (None, [])
    des = build_design(z, strata, C)
    obs = estimate(data.space, data.X, des, with_se=False).tip
    user_tips = pd.DataFrame(data.tip_lineage, columns=LINEAGE_COLUMNS)
    user_tips.insert(0, "tip", [str(t) for t in data.space.tree.tip_names])
    us = UnionSpace(ref, user_tips, atlas.tips)
    sp = us.space
    A = atlas.tip_effects()
    keys = user_tips["tip"].to_numpy()
    fu = sp.edge_values(us.lift(keys, obs))
    fa = {d: sp.edge_values(us.lift(A.index, A[d].to_numpy())) for d in A.columns}
    akinds = {
        d: (atlas.manifest["contrasts"].get(d, {}) or {}).get("kind", "binary") for d in A.columns
    }
    same_u = spec.kind in ("binary", "paired")
    rows = {
        d: {
            "user_contrast": spec.name,
            "atlas_contrast": d,
            **_metrics(sp, fu, fd, same_u and akinds[d] in ("binary", "paired")),
        }
        for d, fd in fa.items()
    }
    exceed = {d: 0 for d in fa}
    for block in permuted_tip_effects(data.X, des, B, seed=seed):
        Fu = sp.edge_values(us.lift(keys, block))
        for d, fd in fa.items():
            s_obs = rows[d]["explained"]
            for f in Fu:
                exceed[d] += projection(sp, f, fd, nonnegative=True)[1] >= s_obs - 1e-12
    out = pd.DataFrame(rows.values())
    out["p_explained"] = [(exceed[d] + 1) / (B + 1) for d in out.atlas_contrast]
    out["q_explained"] = bh(out["p_explained"].to_numpy())
    out = add_atlas_support(out, atlas)
    out["permutations"] = B
    return out


def overlap_with_atlas(user_samples: pd.Index, atlas: Atlas) -> int:
    """Number of the user's sample ids that are also atlas samples (circular comparison risk)."""
    s = atlas.samples()
    if s is None:
        return 0
    return int(pd.Index(user_samples.astype(str)).isin(s["sample_id"].astype(str)).sum())
