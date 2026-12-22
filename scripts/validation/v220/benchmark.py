"""Run after extract.py from the repository root with src on PYTHONPATH."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp, ndtr
from scipy.stats import norm

from microflow.concepts.design import DEFAULT_MODULES
from microflow.engine.contrast import build_design, estimate
from microflow.engine.exploratory import bounds, oral_effects, predict_study
from microflow.engine.space import TransportSpace
from microflow.taxonomy.gtdb import GTDBReference
from microflow.tree.core import Tree

extended = "--extended" in sys.argv
out = Path("runs/v220_extended" if extended else "runs/v220_exploratory")
studies, series, data = json.loads((out / "profiles.json").read_text(encoding="utf8"))
# Fixed external taxonomy. Genus MRCA on r226.
tax = defaultdict(set)
for path in Path("microflow_data/raw/gtdb/release226").glob("*_taxonomy_r226.tsv"):
    with path.open(encoding="utf8") as handle:
        for line in handle:
            f, g = line.split(";")[4:6]
            tax[f].add(g[3:])
groups = defaultdict(list)
for key in sorted({j for row in data for j in row[-1]}):
    f, g = key.split(";")
    groups[f].append(key)
    tax[f].add(g[3:])
keys = [j for v in groups.values() for j in v]
ref = GTDBReference.load("microflow_data/raw/gtdb/release226", cache_dir=out)
nodes = [ref.node_for_lineage(["", "", "", "", *j.split(";"), ""]) for j in keys]
print("resolution", sum(a[1] != "genus" for a in nodes), flush=True)
T = ref.tree
extra = [f"x{i}" for i in range(len(keys))]
aug = Tree.from_parent(
    np.r_[T.parent, [v for v, _ in nodes]],
    np.r_[T.length, np.zeros(len(keys))],
    np.concatenate([T.name, np.array(extra, dtype=object)]),
)
lookup = {str(aug.name[i]): i for i in aug.tip_nodes}
tree, _ = aug.prune(np.array([lookup[j] for j in extra]))
keys = [keys[int(j[1:])] for j in tree.tip_names]
idx = {j: i for i, j in enumerate(keys)}
sp = TransportSpace(tree)
del ref, T, aug, lookup


def score(g):
    p = int(g in DEFAULT_MODULES["oral_periodontal"])
    u = int(g in DEFAULT_MODULES["oral_upperGI"])
    return np.array([p, u, p - u, p + u])


scores = np.stack([score(j.split(";")[1][3:]) for j in keys])
low = []
high = []
for f in groups:
    sc = np.stack([score(g) for g in tax[f]])
    low.append(sc.min(0))
    high.append(sc.max(0))
family_index = {f: i for i, f in enumerate(groups)}
fam = np.array([family_index[j.split(";")[0]] for j in keys])
sizes = np.bincount(fam)


def aggregate(a):
    return np.bincount(fam, weights=a)


def heat(a):
    return 0.75 * a + 0.25 * (aggregate(a) / sizes)[fam]


labels = ["P", "U", "D", "sum"]
records = []
masked = []
rng = np.random.default_rng(220)
long = defaultdict(lambda: defaultdict(list))
first = {}
for k, i, t, d, _coverage, x in data:
    if k in series:
        v = sum(a * scores[idx[j], 2] for j, a in x.items())
        long[k, i][t].append(v)
    else:
        time = t if t is not None else np.inf
        if i not in first or time < first[i][0]:
            first[i] = (time, k, d, x)
for k, d in [(k, d) for k, v in studies.items() for d in (v if extended else [v])]:
    samples = [(s == d, x) for _, h, s, x in first.values() if k == h and s in ("CTR", d)]
    z = np.array([float(s) for s, x in samples])
    if min(z.sum(), len(z) - z.sum()) < (5 if "--small" in sys.argv else 10):
        continue
    a = np.zeros((len(z), len(keys)))
    for i, (_, x) in enumerate(samples):
        for j, v in x.items():
            a[i, idx[j]] = v
    fit = estimate(sp, a, build_design(z, np.zeros(len(z))))
    if "--transfer" in sys.argv:
        records.append(dict(k=k, d=d, n=len(z), weight=fit.design.denom, tip=fit.tip))
        continue
    m = a @ scores
    y, se = oral_effects(m[:, 0], m[:, 1], z)
    assert np.allclose(y, fit.tip @ scores)
    w = (z - z.mean()) / fit.design.denom
    # Hide one fifth of each genus in its family. Exact within this controlled mask.
    mass = np.stack([aggregate(row) for row in a])
    limits = np.array(
        [
            0.8 * y[j] + 0.2 * np.array(bounds(mass, w, np.array(low)[:, j], np.array(high)[:, j]))
            for j in range(4)
        ]
    )
    assert np.all(limits[:, 0] <= y + 1e-10) and np.all(limits[:, 1] >= y - 1e-10)
    # Entire genera hidden independently, the same mask for every subject.
    for rate in (0.1, 0.3, 0.5):
        for _repeat in range(50):
            hidden = rng.random(len(keys)) < rate
            base = fit.tip[~hidden] @ scores[~hidden]
            pos = aggregate(np.where(hidden, np.maximum(w, 0) @ a, 0))
            neg = aggregate(np.where(hidden, np.minimum(w, 0) @ a, 0))
            lower = base + pos @ low + neg @ high
            upper = base + pos @ high + neg @ low
            assert np.all(lower <= y + 1e-10) and np.all(upper >= y - 1e-10)
            for j, label in enumerate(labels):
                call = int(lower[j] > 1e-12) - int(upper[j] < -1e-12)
                masked.append(
                    [
                        rate,
                        label,
                        int(abs(base[j]) > 1e-12),
                        int(base[j] * np.sign(y[j]) < -1e-12),
                        int(bool(call)),
                        int(call * y[j] < 0),
                        float(abs(base[j])),
                    ]
                )
    records.append(
        dict(k=k, d=d, n=len(z), y=y, se=se, weight=fit.design.denom, tip=fit.tip, limits=limits)
    )


if "--transfer" in sys.argv:
    from transfer_audit import audit_transfer

    audit_transfer(sp, records, out, small="--small" in sys.argv)
    sys.exit(0)
audit = {
    str(rate): {
        label: np.sum([row[2:6] for row in masked if row[:2] == [rate, label]], axis=0).tolist()
        for label in labels
    }
    for rate in (0.1, 0.3, 0.5)
}
matched = {}
for rate, items in audit.items():
    subset = [a for a in masked if a[:2] == [float(rate), "D"]]
    matched[rate] = sum(a[3] for a in sorted(subset, key=lambda a: -a[6])[: items["D"][2]])
(out / "mask.json").write_text(
    json.dumps(
        dict(
            mode="exploratory",
            seed=220,
            magnitude_matched_D_errors=matched,
            studies=len(records),
            repeat=50,
            columns=["naive_calls", "naive_errors", "bound_calls", "bound_errors"],
            counts=audit,
        ),
        indent=2,
    )
)
if "--mask-only" in sys.argv:
    sys.exit(0)


def reml(y, s, noise):
    def obj(q):
        v = s * s + q
        return (
            np.log(v).sum()
            + np.log((1 / v).sum())
            + ((y - np.average(y, weights=1 / v)) ** 2 / v).sum()
        )

    q = minimize_scalar(obj, bounds=(0, 4), method="bounded", options={"xatol": 1e-15}).x
    if obj(0) <= obj(q):
        q = 0
    w = 1 / (s * s + q)
    return np.average(y, weights=w), np.sqrt(q + 1 / w.sum() + noise**2)


def metrics(target, weights, mu, sd):
    v = norm.logpdf(target, mu, sd)
    lo, hi = [
        brentq(
            lambda x, a=a: weights @ ndtr((x - mu) / sd) - a, min(mu - 12 * sd), max(mu + 12 * sd)
        )
        for a in (0.05, 0.95)
    ]
    return [
        float(abs(weights @ mu - target)),
        float(-logsumexp(v, b=weights)),
        float((weights @ ndtr(mu / sd) - int(target > 0)) ** 2),
        float(lo <= target <= hi),
        hi - lo,
        hi - lo + 20 * max(0, lo - target, target - hi),
    ]


def block(k):
    return "Boktor" if k.startswith("Boktor") else k


folds = []
for r in records:
    tr = [a for a in records if a["d"] == r["d"] and block(a["k"]) != block(r["k"])]
    weights = np.array([a["weight"] for a in tr])
    weights /= weights.sum()
    tips = np.stack([a["tip"] for a in tr])
    pooled = weights @ tips
    basis = np.linalg.svd(tips, full_matrices=False)[2][:2]
    svd = (pooled @ basis.T) @ basis
    pred = {
        "CMH": pooled,
        "equal": tips.mean(0),
        "SVD2": svd,
        "heat": heat(pooled),
        "SVD_heat": heat(svd),
        "zero": 0 * pooled,
        "half": 0.5 * pooled,
    }
    pred["SVD_half"] = 0.5 * svd
    pred["heat_half"] = 0.5 * heat(pooled)
    inner = []
    for row in tr:
        keep = [a for a in tr if block(a["k"]) != block(row["k"])]
        g = np.average([a["tip"] for a in keep], axis=0, weights=[a["weight"] for a in keep])
        inner.append(
            [sp.kr_norm(sp.edge_values(q * g - row["tip"])) for q in np.linspace(0, 1, 11)]
        )
    shrink = np.argmin(np.mean(inner, axis=0)) / 10
    pred["nested"] = pooled * shrink
    kr = {}
    for method, v in pred.items():
        assert abs(v.sum()) < 1e-9
        kr[method] = float(sp.kr_norm(sp.edge_values(v - r["tip"])))
    fold = dict(study=r["k"], disease=r["d"], n=r["n"], kr=kr, shrink=shrink, modules={})
    for j, label in enumerate(labels):
        y = np.array([a["y"][j] for a in tr])
        s = np.array([a["se"][j] for a in tr])
        target = r["y"][j]
        if s.min() <= 0:
            raise ValueError("zero SE")
        noise = np.median(s * np.sqrt([a["weight"] for a in tr])) / np.sqrt(r["weight"])
        mu, sd = reml(y, s, noise)
        perf = {"REML": metrics(target, np.ones(1), np.array([mu]), np.array([sd]))}
        for scale in [0.003, 0.01, 0.03]:
            b, m, st, p = predict_study(y, s, noise, scale)
            perf[str(scale)] = metrics(target, b, m, st)
            if scale == 0.01:
                direction = 1 if p > 0.5 else -1
        lo, hi = weights @ np.stack([a["limits"][j] for a in tr])
        call = lo > 0 if direction == 1 else hi < 0
        fold["modules"][label] = dict(
            observed=target,
            se=r["se"][j],
            interval=r["limits"][j].tolist(),
            cmh=weights @ y,
            mae_cmh=abs(weights @ y - target),
            mae_equal=abs(y.mean() - target),
            perf=perf,
            correct=bool(direction * target > 0),
            eligible=bool(call),
        )
    folds.append(fold)


def forecast(t, v):
    # OU kernel with a subject-specific constant prior mean and fixed relative noise.
    t = np.array(t)
    train = v[:-1]
    gap = np.median(np.diff(t[:-1]))
    a = t[:-1]
    K = np.exp(-abs(a[:, None] - a) / gap)
    gp = train.mean() + np.exp(-(t[-1] - a) / gap) @ np.linalg.solve(
        K + 0.25 * np.eye(len(a)), train - train.mean()
    )
    return dict(
        last=train[-1],
        mean=train.mean(),
        gp=gp,
        blend=(gp + train.mean()) / 2,
        median=np.median(train),
        zero=0,
    )


long_results = {}
for cohort in series:
    errors = []
    for (k, _), visits in long.items():
        if cohort != k or len(visits) < 5:
            continue
        t = sorted(visits)
        v = np.array([np.mean(visits[i]) for i in t])
        errors.append({key: abs(x - v[-1]) for key, x in forecast(t, v).items()})
    long_results[cohort] = dict(
        subjects=len(errors), mae={m: np.mean([x[m] for x in errors]) for m in errors[0]}
    )
summary = {}
for d in ["all", *sorted(set(studies.values()))]:
    rows = [a for a in folds if a["disease"] == d or d == "all"]
    rec = dict(
        studies=len(rows),
        samples=sum(a["n"] for a in rows),
        kr={m: np.mean([a["kr"][m] for a in rows]) for m in kr},
    )
    for label in labels:
        rr = [a["modules"][label] for a in rows]
        rec[label] = dict(
            cmh=np.mean([a["mae_cmh"] for a in rr]),
            equal=np.mean([a["mae_equal"] for a in rr]),
            metrics={m: np.mean([a["perf"][m] for a in rr], axis=0).tolist() for m in perf},
            positive=sum(int(a["observed"] > 0) for a in rr),
            stable=sum(a["interval"][0] * a["interval"][1] > 0 for a in rr),
            correct=sum(a["correct"] for a in rr),
            calls=sum(a["eligible"] for a in rr),
            correct_calls=sum(a["correct"] and a["eligible"] for a in rr),
        )
    summary[d] = rec
    rec["relative_KR_gain_pct"] = {
        m: 100 * (1 - x / rec["kr"]["CMH"]) for m, x in rec["kr"].items()
    }
    rec["wins_vs_CMH"] = {m: sum(int(row["kr"][m] < row["kr"]["CMH"]) for row in rows) for m in kr}
    rec["D"]["mae_gain_pct"] = {
        m: 100 * (1 - x[0] / rec["D"]["cmh"]) for m, x in rec["D"]["metrics"].items()
    }
result = dict(
    mode="exploratory",
    units="proportion",
    metrics=["MAE", "NLL", "Brier", "cover90", "width", "interval_score"],
    coverage_median=np.median([r[4] for r in data]),
    summary=summary,
    longitudinal=long_results,
    folds=folds,
)
(out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
print(summary["all"]["D"], long_results)
