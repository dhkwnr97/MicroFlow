"""Test the production shrinkage path on studies excluded from fitting."""

import json
from collections import defaultdict

import numpy as np

from microflow.engine.transfer import guarded_scale, shrink


def audit_transfer(sp, records, out, small=False):
    by_disease = defaultdict(list)
    for r in records:
        by_disease[r["d"]].append(r)
    report = {}
    for d, rows in by_disease.items():
        groups = defaultdict(list)
        for r in rows:
            groups["Boktor" if r["k"].startswith("Boktor") else r["k"]].append(r)
        f = []
        w = []
        for group in groups.values():
            weights = [r["weight"] for r in group]
            w.append(sum(weights))
            f.append(sp.edge_values(np.average([r["tip"] for r in group], axis=0, weights=weights)))
        f = np.array(f)
        w = np.array(w)
        stats = dict(groups=len(f), n=sum(r["n"] for r in rows))
        report[d] = stats
        if len(f) < 5:
            continue
        folds = []
        for i, name in enumerate(groups):
            train = np.arange(len(f)) != i
            scale = shrink(f[train], w[train], sp.b)
            guard, _ = guarded_scale(f[train], w[train], sp.b)
            pred = np.average(f[train], weights=w[train], axis=0)

            def loss(a, pred=pred, target=f[i]):
                return float(sp.kr_norm(target - a * pred))

            # Hindsight optimum is diagnostic only.
            oracle = min(np.arange(11) / 10, key=loss)
            folds.append(
                dict(
                    study=name,
                    scale=scale,
                    raw=loss(1),
                    adaptive=loss(scale),
                    half=loss(0.5),
                    zero=loss(0),
                    oracle=oracle,
                    change=loss(scale) - loss(1),
                    observed_norm=loss(0),
                    pred_norm=float(sp.kr_norm(pred)),
                )
            )
            folds[-1].update(guarded=loss(guard), guard=guard)
        changes = np.array([r["change"] for r in folds])
        for name in ["guarded", "half"]:
            delta = np.array([r[name] - r["raw"] for r in folds])
            stats[name + "_gain"] = float(-100 * delta.sum() / sum(r["raw"] for r in folds))
            stats[name + "_wins"] = int((delta < 0).sum())
            stats[name + "_worst_delete"] = float(max((delta.sum() - delta) / (len(delta) - 1)))
        stats.update(
            {key: np.mean([r[key] for r in folds]) for key in ("raw", "adaptive", "half", "zero")}
        )
        stats.update(
            folds=folds,
            wins=int((changes < 0).sum()),
            gain=100 * (1 - stats["adaptive"] / stats["raw"]),
            max_drop_one_delta=float(max((changes.sum() - changes) / (len(changes) - 1))),
        )
        print(d, stats["groups"], stats["gain"], stats["wins"])
    (out / ("audit_small.json" if small else "audit.json")).write_text(
        json.dumps(dict(mode="exploratory", results=report), indent=2, allow_nan=False)
    )
