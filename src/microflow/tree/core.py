"""Array-based rooted phylogenetic tree.

Design
------
Nodes are stored in **DFS preorder**: a node's index is smaller than the
indices of all its descendants, and every subtree occupies the contiguous
index range ``[v, v + size[v])``.  Tips are additionally numbered in the order
they appear in that preorder, so the tips below any node also form a
contiguous range ``[tip_lo[v], tip_hi[v])``.  These two facts make every
subtree sum an O(1) difference of prefix sums, which is what makes the
transport engine fast:

    mass below edge e(v) = cumsum(x)[tip_hi[v]] - cumsum(x)[tip_lo[v]]

The edge "above" node v (``e(v)``) has length ``length[v]``; the root has no
edge.  Mass lives on tips only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_TOKEN = re.compile(
    r"\s+"  # whitespace
    r"|\[[^\]]*\]"  # [comment]
    r"|'(?:[^']|'')*'"  # 'quoted label'
    r"|:[^,();\[\s]*"  # :branch_length
    r"|[(),;]"  # structure
    r"|[^,();:\[\s']+"  # unquoted label
)


def _parse_newick_arrays(text: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Parse Newick into (parent, length, name) arrays in creation (preorder) order."""
    parent: list[int] = [-1]
    length: list[float] = [0.0]
    name: list[str] = [""]
    cur = 0
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        c = tok[0]
        if c == "(":
            parent.append(cur)
            length.append(0.0)
            name.append("")
            cur = len(parent) - 1
        elif c == ",":
            p = parent[cur]
            if p < 0:
                raise ValueError("Malformed Newick: ',' at root level")
            parent.append(p)
            length.append(0.0)
            name.append("")
            cur = len(parent) - 1
        elif c == ")":
            cur = parent[cur]
            if cur < 0:
                raise ValueError("Malformed Newick: unbalanced ')'")
        elif c == ":":
            s = tok[1:]
            length[cur] = float(s) if s else 0.0
        elif c == ";":
            break
        elif c.isspace() or c == "[":
            continue
        elif c == "'":
            name[cur] = tok[1:-1].replace("''", "'")
        else:
            name[cur] = tok
    return np.asarray(parent, dtype=np.int64), np.asarray(length, dtype=float), name


@dataclass(frozen=True)
class Tree:
    """Rooted tree in DFS preorder. Build with :meth:`from_newick` or :meth:`from_parent`."""

    parent: np.ndarray  # (N,) parent index, root = -1
    length: np.ndarray  # (N,) length of edge above node (root: 0)
    name: np.ndarray  # (N,) object array of labels
    # --- derived (filled in __post_init__) ---
    size: np.ndarray = field(init=False, repr=False)  # nodes in subtree incl. self
    is_tip: np.ndarray = field(init=False, repr=False)
    tip_nodes: np.ndarray = field(init=False, repr=False)  # node index of k-th tip
    tip_lo: np.ndarray = field(init=False, repr=False)
    tip_hi: np.ndarray = field(init=False, repr=False)
    child_ptr: np.ndarray = field(init=False, repr=False)  # CSR children
    child_idx: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        parent = self.parent
        n = parent.shape[0]
        if n == 0 or parent[0] != -1:
            raise ValueError("node 0 must be the root (parent -1)")
        if np.any(parent[1:] >= np.arange(1, n)) or np.any(parent[1:] < 0):
            raise ValueError("arrays are not in preorder (parent index must precede child)")
        if np.any(self.length < 0):
            raise ValueError("negative branch lengths are not allowed")
        n_child = np.bincount(parent[1:], minlength=n)
        is_tip = n_child == 0
        size = np.ones(n, dtype=np.int64)
        for v in range(n - 1, 0, -1):  # children have larger indices
            size[parent[v]] += size[v]
        # preorder contiguity check: every subtree must be [v, v+size)
        last = np.arange(n) + size
        if np.any(last > n):
            raise ValueError("subtree ranges exceed node count; not a preorder layout")
        tip_nodes = np.flatnonzero(is_tip)
        tip_rank = np.cumsum(is_tip) - is_tip  # #tips strictly before node v
        tip_lo = tip_rank.astype(np.int64)
        # tips in [v, v+size) are those with index in that range
        cum = np.concatenate([[0], np.cumsum(is_tip)])
        tip_hi = cum[last]
        # children CSR (stable, preorder of children preserved)
        order = np.argsort(parent[1:], kind="stable") + 1
        counts = np.bincount(parent[1:], minlength=n)
        ptr = np.concatenate([[0], np.cumsum(counts)])
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "is_tip", is_tip)
        object.__setattr__(self, "tip_nodes", tip_nodes)
        object.__setattr__(self, "tip_lo", tip_lo)
        object.__setattr__(self, "tip_hi", tip_hi.astype(np.int64))
        object.__setattr__(self, "child_ptr", ptr.astype(np.int64))
        object.__setattr__(self, "child_idx", order.astype(np.int64))

    # ------------------------------------------------------------------ build
    @classmethod
    def from_newick(cls, source: str | Path) -> Tree:
        text = Path(source).read_text() if _looks_like_path(source) else str(source)
        parent, length, name = _parse_newick_arrays(text)
        return cls.from_parent(parent, length, name)

    @classmethod
    def from_parent(cls, parent, length, name) -> Tree:
        """Build from arbitrary (parent, length, name) arrays; re-orders to DFS preorder."""
        parent = np.asarray(parent, dtype=np.int64)
        length = np.asarray(length, dtype=float)
        name = np.asarray(name, dtype=object)
        roots = np.flatnonzero(parent < 0)
        if roots.size != 1:
            raise ValueError(f"tree must have exactly one root, found {roots.size}")
        order = _dfs_preorder(parent, int(roots[0]))
        if order.size != parent.size:
            raise ValueError("tree is disconnected or has a cycle")
        newpos = np.empty_like(order)
        newpos[order] = np.arange(order.size)
        p2 = np.where(parent[order] < 0, -1, newpos[np.maximum(parent[order], 0)])
        return cls(p2, length[order].copy(), name[order].copy())

    # -------------------------------------------------------------- queries
    @property
    def n_nodes(self) -> int:
        return int(self.parent.shape[0])

    @property
    def n_tips(self) -> int:
        return int(self.tip_nodes.shape[0])

    @property
    def tip_names(self) -> np.ndarray:
        return self.name[self.tip_nodes]

    def children(self, v: int) -> np.ndarray:
        return self.child_idx[self.child_ptr[v] : self.child_ptr[v + 1]]

    def depth(self) -> np.ndarray:
        """Number of edges from the root."""
        d = np.zeros(self.n_nodes, dtype=np.int64)
        for v in range(1, self.n_nodes):
            d[v] = d[self.parent[v]] + 1
        return d

    def root_distance(self) -> np.ndarray:
        d = np.zeros(self.n_nodes)
        for v in range(1, self.n_nodes):
            d[v] = d[self.parent[v]] + self.length[v]
        return d

    def mrca(self, nodes: np.ndarray | list[int]) -> int:
        """Most recent common ancestor of a set of nodes (O(k * depth))."""
        nodes = np.asarray(nodes, dtype=np.int64)
        if nodes.size == 0:
            raise ValueError("empty node set")
        lo = int(nodes.min())
        hi = int((nodes + self.size[nodes]).max())
        v = lo
        # walk up from the smallest-index node until its subtree covers [lo, hi)
        while not (v <= lo and v + self.size[v] >= hi):
            v = int(self.parent[v])
        return v

    def to_newick(self) -> str:
        return _to_newick_iter(self)

    # ------------------------------------------------------------- reshape
    def prune(
        self, keep_tips: np.ndarray, *, collapse_unary: bool = True
    ) -> tuple[Tree, np.ndarray]:
        """Return the subtree induced by ``keep_tips`` (node indices of tips).

        Unary internal nodes created by pruning are suppressed and their branch
        length is added to the surviving child, so path lengths (and therefore
        all tree-Wasserstein distances among the kept tips) are preserved.

        Returns (new_tree, old_index) where old_index[i] is the original node of
        new node i.
        """
        keep = np.zeros(self.n_nodes, dtype=bool)
        keep_tips = np.asarray(keep_tips, dtype=np.int64)
        if keep_tips.size == 0:
            raise ValueError("cannot prune to an empty tip set")
        if not np.all(self.is_tip[keep_tips]):
            raise ValueError("prune() expects tip node indices")
        keep[keep_tips] = True
        for v in range(self.n_nodes - 1, 0, -1):
            if keep[v]:
                keep[self.parent[v]] = True
        n_kept_children = np.bincount(self.parent[1:][keep[1:]], minlength=self.n_nodes)
        new_parent: list[int] = []
        new_len: list[float] = []
        new_name: list[object] = []
        old_index: list[int] = []
        # find effective root: descend while the root has a single kept child
        r = 0
        if collapse_unary:
            while n_kept_children[r] == 1:
                r = int(next(c for c in self.children(r) if keep[c]))
        stack: list[tuple[int, int, float]] = [
            (r, -1, 0.0)
        ]  # (old node, new parent, carried length)
        while stack:
            v, np_, carry = stack.pop()
            if collapse_unary and v != r and n_kept_children[v] == 1 and not self.is_tip[v]:
                c = int(next(c for c in self.children(v) if keep[c]))
                stack.append((c, np_, carry + self.length[v]))
                continue
            new_id = len(new_parent)
            new_parent.append(np_)
            new_len.append(0.0 if np_ < 0 else carry + self.length[v])
            new_name.append(self.name[v])
            old_index.append(v)
            kids = [int(c) for c in self.children(v) if keep[c]]
            for c in reversed(kids):  # reversed so the first child is processed first
                stack.append((c, new_id, 0.0))
        t = Tree(
            np.asarray(new_parent, dtype=np.int64),
            np.asarray(new_len),
            np.asarray(new_name, dtype=object),
        )
        return t, np.asarray(old_index, dtype=np.int64)


def _looks_like_path(s: str | Path) -> bool:
    if isinstance(s, Path):
        return True
    return "(" not in s and len(s) < 4096


def _dfs_preorder(parent: np.ndarray, root: int) -> np.ndarray:
    n = parent.size
    counts = np.bincount(parent[parent >= 0], minlength=n)
    order_children = np.argsort(np.where(parent < 0, n, parent), kind="stable")
    ptr = np.concatenate([[0], np.cumsum(counts)])
    out = np.empty(n, dtype=np.int64)
    k = 0
    stack = [root]
    seen = 0
    while stack:
        v = stack.pop()
        out[k] = v
        k += 1
        seen += 1
        if seen > n:
            break
        ch = order_children[ptr[v] : ptr[v + 1]]
        stack.extend(ch[::-1].tolist())
    return out[:k]


def _to_newick_iter(t: Tree) -> str:
    """Iterative Newick writer (no recursion limit for deep GTDB trees)."""

    def lab(v: int) -> str:
        s = "" if t.name[v] is None else str(t.name[v])
        if s and re.search(r"[\s,():;\[\]']", s):
            s = "'" + s.replace("'", "''") + "'"
        return s + (f":{t.length[v]:.10g}" if v != 0 else "")

    parts: list[str] = []
    # events: ("open", v) / ("close", v) / ("sep",)
    stack: list[tuple[str, int]] = [("node", 0)]
    while stack:
        kind, v = stack.pop()
        if kind == "sep":
            parts.append(",")
        elif kind == "close":
            parts.append(")" + lab(v))
        else:
            ch = t.children(v)
            if ch.size == 0:
                parts.append(lab(v))
            else:
                parts.append("(")
                stack.append(("close", v))
                for i, c in enumerate(ch[::-1]):
                    stack.append(("node", int(c)))
                    if i < ch.size - 1:
                        stack.append(("sep", -1))
    return "".join(parts) + ";"
