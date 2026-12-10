"""Shared test utilities: random trees, explicit incidence matrices, random profiles."""

from __future__ import annotations

import numpy as np

from microflow.tree.core import Tree


def random_tree(n_tips: int, rng: np.random.Generator, *, multifurcate: bool = False) -> Tree:
    """Random rooted tree built by repeatedly joining clusters (lengths ~ Exp(1))."""
    parent: list[int] = []
    length: list[float] = []
    name: list[str] = []
    active = []
    for i in range(n_tips):
        parent.append(-2)
        length.append(float(rng.exponential(1.0)))
        name.append(f"t{i}")
        active.append(i)
    while len(active) > 1:
        k = 2 if not multifurcate else int(rng.integers(2, min(4, len(active)) + 1))
        pick = rng.choice(len(active), size=k, replace=False)
        node = len(parent)
        parent.append(-2)
        length.append(float(rng.exponential(1.0)))
        name.append(f"n{node}")
        for j in sorted(pick, reverse=True):
            parent[active[j]] = node
            active.pop(j)
        active.append(node)
    root = active[0]
    parent[root] = -1
    length[root] = 0.0
    return Tree.from_parent(np.asarray(parent), np.asarray(length), np.asarray(name, dtype=object))


def explicit_A(tree: Tree) -> np.ndarray:
    """Dense edge x tip incidence matrix built by walking up from every tip."""
    E = tree.n_nodes - 1
    A = np.zeros((E, tree.n_tips))
    for k, v in enumerate(tree.tip_nodes):
        u = int(v)
        while u != 0:
            A[u - 1, k] = 1.0
            u = int(tree.parent[u])
    return A


def random_profiles(n: int, p: int, rng: np.random.Generator, sparsity: float = 0.4) -> np.ndarray:
    X = rng.gamma(0.5, 1.0, size=(n, p)) * (rng.random((n, p)) > sparsity)
    X[X.sum(1) == 0, 0] = 1.0
    return X / X.sum(1, keepdims=True)
