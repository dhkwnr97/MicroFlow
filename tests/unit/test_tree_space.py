import numpy as np
import pytest

from microflow.engine.space import TransportSpace
from microflow.tree.core import Tree
from tests.helpers import explicit_A, random_profiles, random_tree


def test_newick_roundtrip_and_layout():
    t = Tree.from_newick("((A:1,B:2)x:3,(C:1,(D:1,E:2)y:1)z:2)r;")
    assert list(t.tip_names) == ["A", "B", "C", "D", "E"]
    assert t.to_newick() == "((A:1,B:2)x:3,(C:1,(D:1,E:2)y:1)z:2)r;"
    # every subtree is a contiguous preorder block
    for v in range(t.n_nodes):
        desc = np.arange(v, v + t.size[v])
        assert np.all(np.isin(t.parent[desc[1:]], desc))


def test_quoted_labels_and_comments():
    t = Tree.from_newick("('a b':1,(c:2,'d''e':3)'100:g__X; s__Y':0.5)[comment];")
    assert t.n_tips == 3
    assert "d'e" in list(t.tip_names)
    assert "100:g__X; s__Y" in list(t.name)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_edge_values_equal_explicit_incidence(seed):
    rng = np.random.default_rng(seed)
    t = random_tree(30, rng, multifurcate=bool(seed % 2))
    sp = TransportSpace(t)
    A = explicit_A(t)
    X = random_profiles(7, t.n_tips, rng)
    np.testing.assert_allclose(sp.edge_values(X), X @ A.T, atol=1e-12)


def test_w1_matches_scikit_bio_weighted_unifrac():
    skbio = pytest.importorskip("skbio")
    from skbio.diversity.beta import weighted_unifrac

    rng = np.random.default_rng(3)
    t = random_tree(25, rng)
    sp = TransportSpace(t)
    sk_tree = skbio.TreeNode.read([t.to_newick()])
    names = [str(n) for n in t.tip_names]
    for _ in range(5):
        u = rng.integers(0, 50, size=t.n_tips)
        v = rng.integers(0, 50, size=t.n_tips)
        ours = sp.w1(u / u.sum(), v / v.sum())
        ref = weighted_unifrac(u, v, taxa=names, tree=sk_tree, normalized=False)
        assert ours == pytest.approx(ref, rel=1e-10, abs=1e-12)


def test_prune_preserves_path_lengths():
    rng = np.random.default_rng(4)
    t = random_tree(40, rng)
    keep = np.sort(rng.choice(t.tip_nodes, size=15, replace=False))
    pt, old = t.prune(keep)
    assert pt.n_tips == 15
    rd_full = t.root_distance()
    rd_new = pt.root_distance()

    def pdist_full(a, b):
        m = t.mrca([a, b])
        return rd_full[a] + rd_full[b] - 2 * rd_full[m]

    def pdist_new(a, b):
        m = pt.mrca([a, b])
        return rd_new[a] + rd_new[b] - 2 * rd_new[m]

    new_tips = pt.tip_nodes
    for i in range(len(new_tips)):
        for j in range(i + 1, len(new_tips)):
            a, b = new_tips[i], new_tips[j]
            assert pdist_new(a, b) == pytest.approx(pdist_full(old[a], old[b]))


def test_conservation_matrix_kernel_dimension():
    rng = np.random.default_rng(5)
    t = random_tree(12, rng, multifurcate=True)
    sp = TransportSpace(t)
    C = sp.conservation_matrix().toarray()
    rank = np.linalg.matrix_rank(C)
    assert sp.n_edges - rank == t.n_tips - 1  # dim F = n - 1
    A = explicit_A(t)
    d = rng.normal(size=t.n_tips)
    d -= d.mean()
    assert np.max(np.abs(C @ (A @ d))) < 1e-12  # A d is a valid flow


def test_node_content_matches_bruteforce():
    rng = np.random.default_rng(6)
    t = random_tree(20, rng)
    sp = TransportSpace(t)
    f = sp.edge_values(rng.normal(size=t.n_tips))
    K = sp.node_content(f)
    for v in range(t.n_nodes):
        desc = np.arange(v, v + t.size[v])
        edges = desc[desc > 0] - 1
        assert K[v] == pytest.approx(np.sum(sp.b[edges] * np.abs(f[edges])))
    assert K[0] == pytest.approx(sp.kr_norm(f))
