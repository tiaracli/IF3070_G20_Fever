"""Akses node tree CART (``src/dtl.py``) untuk bagian Orang 5.

Semua fungsi di paket ``dtl_tools`` bekerja langsung pada ``Node`` dari
``src/dtl.py``, tanpa class Node terpisah. Atribut yang dipakai:

    feature_idx      indeks fitur split (None = daun)
    split_kind       "numeric", "categorical", atau "missing"
    threshold        numeric: x <= threshold ke kiri
    categories_left  categorical: x in categories_left ke kiri
    missing_go_left  arah nilai null (split "missing": null selalu ke kiri)
    left, right      anak kiri dan kanan
    proba            proporsi kelas di node (urutan sama dengan classes_)
    n_samples        jumlah sampel latih yang sampai di node

Node CART tidak menyimpan impurity, jadi impurity Gini dihitung ulang dari
``proba`` (Gini = 1 - sum p_k^2, sesuai salindia DTL).
"""
from collections import deque

import numpy as np

from ..dtl import DecisionTreeScratch, Node  # noqa: F401  (diekspor ulang)


def is_leaf(node):
    return node.feature_idx is None


def iter_nodes(root):
    """Semua node secara BFS dari akar."""
    queue = deque([root])
    while queue:
        node = queue.popleft()
        yield node
        if not is_leaf(node):
            queue.extend((node.left, node.right))


def tree_depth(root):
    depth, stack = 0, [(root, 0)]
    while stack:
        node, d = stack.pop()
        depth = max(depth, d)
        if not is_leaf(node):
            stack += [(node.left, d + 1), (node.right, d + 1)]
    return depth


def count_nodes(root):
    return sum(1 for _ in iter_nodes(root))


def count_leaves(root):
    return sum(1 for node in iter_nodes(root) if is_leaf(node))


def gini_from_proba(proba):
    proba = np.asarray(proba, dtype=float)
    return float(1.0 - np.square(proba).sum())


def get_root(tree):
    """Terima model ``DecisionTreeScratch`` yang sudah di-fit atau langsung root-nya."""
    return tree.root_ if hasattr(tree, "root_") else tree
