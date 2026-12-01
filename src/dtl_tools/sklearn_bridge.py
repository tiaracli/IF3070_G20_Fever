"""Konversi ``sklearn.tree.DecisionTreeClassifier`` ke struktur Node CART.

Hanya untuk pembanding dan uji (bukan bagian model from scratch): tree
sklearn bisa disimpan dengan ``tree_io`` dan digambar dengan ``tree_viz``
memakai kode yang sama dengan tree CART kita.

Atribut ``clf.tree_`` (children_left/right, feature, threshold, value,
n_node_samples, missing_go_to_left) mengikuti dokumentasi scikit-learn
"Understanding the decision tree structure" [R2]. Aturan arah sama dengan
dtl.py (``x <= threshold`` ke kiri), jadi threshold dipakai apa adanya.
Catatan: sklearn mengubah X ke float32 sebelum membandingkan, jadi
prediksi dijamin identik bila X dibulatkan ke float32 lebih dulu.
"""
import numpy as np

from .node import DecisionTreeScratch, Node


def from_sklearn(clf):
    """Return ``DecisionTreeScratch`` (sudah "fit") berisi tree hasil konversi."""
    t = clf.tree_
    has_missing = hasattr(t, "missing_go_to_left")
    nodes = []
    for i in range(t.node_count):
        counts = np.asarray(t.value[i, 0], dtype=float)
        node = Node(n_samples=int(t.n_node_samples[i]), proba=counts / counts.sum())
        if t.children_left[i] != -1:
            node.feature_idx = int(t.feature[i])
            node.split_kind = "numeric"
            node.threshold = float(t.threshold[i])
            node.missing_go_left = bool(t.missing_go_to_left[i]) if has_missing else False
        nodes.append(node)
    for i, node in enumerate(nodes):
        if t.children_left[i] != -1:
            node.left = nodes[t.children_left[i]]
            node.right = nodes[t.children_right[i]]

    model = DecisionTreeScratch(
        max_depth=int(clf.get_depth()),
        min_samples_split=max(2, int(clf.min_samples_split)),
        min_samples_leaf=max(1, int(clf.min_samples_leaf)),
    )
    model.classes_ = np.asarray(clf.classes_)
    model.n_features_in_ = int(clf.n_features_in_)
    model.root_ = nodes[0]
    return model
