"""Descriptive allocation sensitivity and optional cross-study prediction."""

import numpy as np

from microflow.engine.contrast import residualise


def shrink(flows, weights, lengths):
    """LOSO KR minimizer on a prespecified grid. One independent study per row."""
    f, w, b = map(lambda v: np.asarray(v, float), (flows, weights, lengths))
    if (
        f.ndim != 2
        or len(f) < 4
        or w.shape != (len(f),)
        or b.shape != (f.shape[1],)
        or not all(np.isfinite(v).all() for v in (f, w, b))
        or (w <= 0).any()
        or (b < 0).any()
    ):
        raise ValueError("Need at least four studies, positive weights and nonnegative lengths")
    grid = np.arange(11) / 10
    train = (w @ f - w[:, None] * f) / (w.sum() - w[:, None])
    risk = [np.mean(abs(a * train - f) @ b) for a in grid]
    return float(grid[np.argmin(risk)])


def sensitivity(x, design, genera, candidates, modules, taxa=None):
    """Ranges for the fitted coefficient under free within-tip allocation."""
    w = np.zeros(len(x))
    for st in design.strata:
        w[st.rows] = st.xt / design.denom
    genera = list(genera)
    unknown = [i for i, g in enumerate(genera) if not g]
    pos = np.maximum(w, 0) @ x
    neg = np.minimum(w, 0) @ x
    result = []
    if taxa is not None:
        # Sum contributions once per unresolved tip and candidate genus.
        known = set(genera) - {""}
        offsets = {g: np.zeros(2) for g in known}
        for i in unknown:
            options = candidates.get(i)
            for g in (options or known) & known:
                if options and len(options) == 1:
                    offsets[g] += pos[i] + neg[i]
                else:
                    offsets[g] += [neg[i], pos[i]]
        for j, key in enumerate(("allocation_low", "allocation_high")):
            taxa[key] = taxa["net_mass_change"] + taxa["taxon"].map(
                {g: v[j] for g, v in offsets.items()}
            )

    def evaluate(name, score, direct=False):
        a = np.array([score.get(g, 0) for g in genera], dtype=float)
        est = float((pos + neg) @ a)
        lo = hi = est
        for i in unknown:
            options = candidates.get(i)
            vals = [score.get(g, 0) for g in options] if options else [0, *score.values()]
            lower, upper = min(vals), max(vals)
            lo += pos[i] * lower + neg[i] * upper
            hi += pos[i] * upper + neg[i] * lower
        se = None
        if direct:
            values = x @ a
            var = 0.0
            for st in design.strata:
                leverage = (st.Q**2).sum(1) + st.xt**2 / design.denom
                if np.any(leverage >= 1 - 1e-10):
                    break
                e = residualise(values, st) - st.xt * est
                var += np.sum((w[st.rows] * e / (1 - leverage)) ** 2)
            else:
                se = float(np.sqrt(var))
        result.append(
            dict(
                target=name,
                estimate=est,
                low=float(lo),
                high=float(hi),
                se=se,
                direction="positive" if lo > 1e-12 else "negative" if hi < -1e-12 else "unresolved",
            )
        )

    sets = {
        name: {g if g.startswith("g__") else "g__" + g for g in names}
        for name, names in modules.items()
    }
    for name, gs in sets.items():
        evaluate("module: " + name, dict.fromkeys(gs, 1))
    if {"oral_periodontal", "oral_upperGI"} <= sets.keys():
        p, u = sets["oral_periodontal"], sets["oral_upperGI"]
        evaluate("P - U", {g: int(g in p) - int(g in u) for g in p | u}, True)
    return result


def guarded_scale(flows, weights, lengths):
    """Prefer no attenuation unless halving improves mean LOSO KR loss."""
    f, w, b = map(np.asarray, (flows, weights, lengths))
    train = (w @ f - w[:, None] * f) / (w.sum() - w[:, None])
    risk = [float(np.mean(abs(q * train - f) @ b)) for q in (1, 0.5)]
    return (0.5 if risk[1] < risk[0] else 1.0), risk


def transfer(data, des, spec, aspec, res, taxa):
    rows = sensitivity(
        data.X, des, data.tip_lineage[:, 5], data.placement.genus_candidates, aspec.modules, taxa
    )
    summary = {"allocation": rows}
    if not spec.predict_study:
        return summary
    study = data.samples[spec.stratum]
    if study.isna().any() or study.astype(str).str.strip().eq("").any():
        summary["prediction_status"] = "Withheld: missing study identifiers."
    elif len(des.strata) < 4:
        summary["prediction_status"] = "Withheld: fewer than four eligible studies."
    elif len({s.covariates_used for s in des.strata}) > 1:
        summary["prediction_status"] = "Withheld: adjustment sets differ across studies."
    else:
        tips = np.stack([s.xt @ data.X[s.rows] / s.ss for s in des.strata])
        alpha = 0.5
        _, risk = guarded_scale(
            data.space.edge_values(tips), [s.ss for s in des.strata], data.space.b
        )
        summary["loso_kr_raw"], summary["loso_kr_half"] = risk
        summary["prediction_scale"] = alpha
        summary["predicted_kr"] = alpha * res.kr
    return summary
