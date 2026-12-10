r"""Numerical verification of the MicroFlow v2 transport-estimator identities.

Backs MICROFLOW_V2_PRD.md §7.1. Port to ``tests/v2/test_identities.py`` in T2.11.

Checks (random rooted tree with polytomies, m leaves, Dirichlet compositions):
  (1) closed-form tree W1  ==  LP optimal transport with tree-geodesic cost (POT ot.emd2)
  (2) OLS with study fixed effects on a binary label == CMH-weighted stratified flow A(P* - Q*)
  (3) linearity: edge-level OLS slopes == A @ leaf-level OLS slopes
  (4) conservation: sum of root-children slopes == 0
  (5) decomposition: sum_e b_e |beta_e| == W1_LP(P*, Q*)
  (6) conservation also holds for a continuous phenotype + covariate
  (7) analytic within-stratum permutation variance (binary) vs Monte Carlo
  (8) analytic within-stratum permutation variance (continuous, no covariates) vs Monte Carlo
  (9) ordinal path: L - D equals the sign-disagreement gap; monotone path gives L == D
  (10) parent-edge flow == sum of child-edge flows

Run:  uv run python docs/v2/verify_v2_identities.py      (needs numpy, pot)
"""

from __future__ import annotations

import numpy as np
import ot

SEED = 20261129


def random_tree(m_leaves: int, rng: np.random.Generator):
    """Random rooted tree by agglomeration (allows trifurcations). Returns parent map, lengths, root, n_nodes."""
    parent: dict[int, int] = {}
    bl: dict[int, float] = {}
    nodes = list(range(m_leaves))
    nxt = m_leaves
    while len(nodes) > 1:
        k = 2 if len(nodes) < 3 else int(rng.choice([2, 2, 3]))
        idx = set(rng.choice(len(nodes), size=k, replace=False).tolist())
        for j in idx:
            parent[nodes[j]] = nxt
            bl[nodes[j]] = float(rng.gamma(1.0, 0.3))
        nodes = [n for j, n in enumerate(nodes) if j not in idx] + [nxt]
        nxt += 1
    return parent, bl, nodes[0], nxt


def incidence(parent, bl, m, n_nodes, root):
    edges = [v for v in range(n_nodes) if v != root]
    eidx = {v: i for i, v in enumerate(edges)}
    A = np.zeros((len(edges), m))
    for j in range(m):
        v = j
        while v != root:
            A[eidx[v], j] = 1.0
            v = parent[v]
    b = np.array([bl[v] for v in edges])
    rootkids = np.array([parent[v] == root for v in edges])
    return A, b, rootkids, edges, eidx


def leaf_distances(parent, bl, m, root):
    depth_to = []
    for j in range(m):
        path, v, d = {}, j, 0.0
        while v != root:
            path[v] = d
            d += bl[v]
            v = parent[v]
        path[root] = d
        depth_to.append(path)
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            D[i, j] = min(depth_to[i][v] + depth_to[j][v] for v in depth_to[i] if v in depth_to[j])
    return D


def main() -> None:
    rng = np.random.default_rng(SEED)
    m = 40
    parent, bl, root, n_nodes = random_tree(m, rng)
    A, b, rootkids, edges, eidx = incidence(parent, bl, m, n_nodes, root)
    D = leaf_distances(parent, bl, m, root)

    # (1)
    err = 0.0
    for _ in range(50):
        p, q = rng.dirichlet(np.full(m, 0.3)), rng.dirichlet(np.full(m, 0.3))
        err = max(err, abs(np.sum(b * np.abs(A @ (p - q))) - ot.emd2(p, q, D)))
    print(f"(1) max |closed-form W1 - LP OT|: {err:.2e}")

    # synthetic multi-study data with unbalanced case fractions
    K, n_k, frac = 4, [60, 30, 80, 25], [0.2, 0.7, 0.5, 0.35]
    P, y, s = [], [], []
    for k in range(K):
        for _ in range(n_k[k]):
            yi = rng.random() < frac[k]
            alpha = np.full(m, 0.4)
            alpha[:5] += 2.0 * yi + 0.5 * k
            P.append(rng.dirichlet(alpha)); y.append(int(yi)); s.append(k)
    P, y, s = np.array(P), np.array(y), np.array(s)
    E = P @ A.T
    FE = [(s == k).astype(float) for k in range(K)]

    # (2)-(5)
    X = np.column_stack([y] + FE)
    beta_e = np.linalg.lstsq(X, E, rcond=None)[0][0]
    beta_l = np.linalg.lstsq(X, P, rcond=None)[0][0]
    w = np.array([((y == 1) & (s == k)).sum() * ((y == 0) & (s == k)).sum() / (s == k).sum() for k in range(K)])
    w = w / w.sum()
    Ps = sum(w[k] * P[(y == 1) & (s == k)].mean(0) for k in range(K))
    Qs = sum(w[k] * P[(y == 0) & (s == k)].mean(0) for k in range(K))
    print(f"(2) max |beta_FE - A(P*-Q*)|: {np.abs(beta_e - A @ (Ps - Qs)).max():.2e}")
    print(f"(3) max |beta_edges - A beta_leaves|: {np.abs(beta_e - A @ beta_l).max():.2e}")
    print(f"(4) |sum_rootchildren beta|: {abs(beta_e[rootkids].sum()):.2e}")
    print(f"(5) |sum b|beta| - W1_LP(P*,Q*)|: {abs(np.sum(b * np.abs(beta_e)) - ot.emd2(Ps, Qs, D)):.2e}")

    # (6)
    yc, z = rng.normal(size=len(y)), rng.normal(size=len(y))
    bc = np.linalg.lstsq(np.column_stack([yc, z] + FE), E, rcond=None)[0][0]
    print(f"(6) continuous+covariate |sum_rootchildren beta|: {abs(bc[rootkids].sum()):.2e}")

    # (7) binary analytic permutation variance
    def strat_flow(lab):
        return sum(w[k] * (E[(s == k) & (lab == 1)].mean(0) - E[(s == k) & (lab == 0)].mean(0)) for k in range(K))

    V_an = sum(
        w[k] ** 2 * E[s == k].var(0, ddof=1) * (1 / ((y == 1) & (s == k)).sum() + 1 / ((y == 0) & (s == k)).sum())
        for k in range(K)
    )
    sims = []
    for _ in range(4000):
        yp = y.copy()
        for k in range(K):
            ix = np.flatnonzero(s == k)
            yp[ix] = rng.permutation(yp[ix])
        sims.append(strat_flow(yp))
    r = np.array(sims).var(0) / V_an
    print(f"(7) binary MC/analytic variance ratio: median {np.median(r):.3f}, range [{r.min():.3f}, {r.max():.3f}]")

    # (8) continuous analytic permutation variance (within-stratum permutation, FE, no covariates)
    def fe_slope(v):
        vt, Et = v.astype(float).copy(), E.copy()
        for k in range(K):
            mk = s == k
            vt[mk] -= vt[mk].mean(); Et[mk] -= Et[mk].mean(0)
        return (vt @ Et) / (vt @ vt)

    SSy = sum(((yc[s == k] - yc[s == k].mean()) ** 2).sum() for k in range(K))
    V2 = sum(
        ((yc[s == k] - yc[s == k].mean()) ** 2).sum() * ((E[s == k] - E[s == k].mean(0)) ** 2).sum(0) / ((s == k).sum() - 1)
        for k in range(K)
    ) / SSy**2
    sims2 = []
    for _ in range(4000):
        yp = yc.copy()
        for k in range(K):
            ix = np.flatnonzero(s == k)
            yp[ix] = rng.permutation(yp[ix])
        sims2.append(fe_slope(yp))
    r2 = np.array(sims2).var(0) / V2
    print(f"(8) continuous MC/analytic variance ratio: median {np.median(r2):.3f}, range [{r2.min():.3f}, {r2.max():.3f}]")

    # (9) ordinal path monotonicity
    P0, P1, P2 = rng.dirichlet(np.ones(m), size=3)
    f1, f2 = A @ (P1 - P0), A @ (P2 - P1)
    L = np.sum(b * np.abs(f1)) + np.sum(b * np.abs(f2))
    Dend = np.sum(b * np.abs(f1 + f2))
    gap = np.sum(b * (np.abs(f1) + np.abs(f2) - np.abs(f1 + f2)))
    Pm = 0.5 * (P0 + P2)
    mono_gap = np.sum(b * np.abs(A @ (Pm - P0))) + np.sum(b * np.abs(A @ (P2 - Pm))) - Dend
    print(f"(9) L-D = {L - Dend:.6f}, predicted gap = {gap:.6f}, M = {Dend / L:.3f}; monotone path L-D = {mono_gap:.2e}")

    # (10) parent flow == sum of child flows
    f = A @ (P1 - P0)
    children: dict[int, list[int]] = {}
    for v in edges:
        children.setdefault(parent[v], []).append(v)
    dev = max(abs(f[eidx[v]] - sum(f[eidx[c]] for c in children[v])) for v in edges if v in children)
    print(f"(10) max |f_parent - sum f_children|: {dev:.2e}")


if __name__ == "__main__":
    main()
