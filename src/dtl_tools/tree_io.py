"""Save / load model CART (``DecisionTreeScratch``) ke JSON.

Spesifikasi hanya meminta model bisa di-save dan di-load (implementasi
bebas). Pickle di ``phishing_cart_pipeline.py`` tetap dipakai untuk pipeline
lengkap. JSON di sini melengkapi: file bisa dibaca manusia, dipakai untuk
gambar tree, dan tidak menjalankan kode saat dibuka.

Format: daftar node urutan preorder dengan indeks anak (tanpa rekursi saat
menulis maupun membaca). Hasil load identik dengan model asal:
- float ditulis dengan ``repr`` Python (``json`` bawaan), yang dijamin
  kembali ke nilai float64 yang sama persis,
- ``categories_left`` (frozenset) ditulis sebagai list terurut agar file
  deterministik, lalu dikembalikan menjadi frozenset,
- ``classes_`` disimpan bersama dtype-nya.
``models_equal`` membandingkan secara eksak (tanpa toleransi).
"""
import json
import math
from pathlib import Path

import numpy as np

from .node import DecisionTreeScratch, Node, get_root, is_leaf

FORMAT = "cart-tree"
FORMAT_VERSION = 1
HYPERPARAMS = ("criterion", "max_depth", "min_samples_split", "min_samples_leaf",
               "categorical_features")


# ---------------------------------------------------------------- nilai
def _to_json_value(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return v if math.isfinite(v) else {"__float__": repr(v)}   # inf / nan
    if isinstance(v, np.str_):
        return str(v)
    if isinstance(v, np.ndarray):
        return [_to_json_value(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_to_json_value(x) for x in v]
    raise TypeError(f"Tipe {type(v).__name__} tidak bisa disimpan ke JSON")


def _from_json_value(v):
    if isinstance(v, dict) and "__float__" in v:
        return float(v["__float__"])
    if isinstance(v, list):
        return [_from_json_value(x) for x in v]
    return v


def _sorted_categories(categories):
    # urutan tetap: per nama tipe lalu nilainya, supaya file deterministik
    return sorted((_to_json_value(c) for c in categories),
                  key=lambda c: (type(c).__name__, repr(c)))


# ---------------------------------------------------------------- tree
def tree_to_dict(root):
    order, index, stack = [], {}, [root]
    while stack:                                   # preorder iteratif
        node = stack.pop()
        index[id(node)] = len(order)
        order.append(node)
        if not is_leaf(node):
            stack += [node.right, node.left]
    nodes = []
    for node in order:
        cats = node.categories_left
        nodes.append({
            "feature_idx": _to_json_value(node.feature_idx),
            "split_kind": node.split_kind,
            "threshold": _to_json_value(node.threshold),
            "categories_left": None if cats is None else _sorted_categories(cats),
            "missing_go_left": bool(node.missing_go_left),
            "n_samples": int(node.n_samples),
            "proba": _to_json_value(np.asarray(node.proba, dtype=float)),
            "left": None if is_leaf(node) else index[id(node.left)],
            "right": None if is_leaf(node) else index[id(node.right)],
        })
    return nodes


def tree_from_dict(nodes):
    objs = []
    for rec in nodes:
        cats = rec["categories_left"]
        objs.append(Node(
            n_samples=rec["n_samples"],
            proba=np.asarray(_from_json_value(rec["proba"]), dtype=float),
            feature_idx=rec["feature_idx"],
            split_kind=rec["split_kind"],
            threshold=_from_json_value(rec["threshold"]),
            categories_left=None if cats is None else frozenset(cats),
            missing_go_left=rec["missing_go_left"],
        ))
    for node, rec in zip(objs, nodes):
        if rec["left"] is not None:
            node.left, node.right = objs[rec["left"]], objs[rec["right"]]
    return objs[0]


# ---------------------------------------------------------------- model
def model_to_dict(model, **metadata):
    """Model -> dict siap JSON. ``metadata`` bebas (nama fitur, seed, dll)."""
    if not hasattr(model, "root_"):
        raise RuntimeError("Model belum di-fit")
    classes = np.asarray(model.classes_)
    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "hyperparams": {h: _to_json_value(getattr(model, h)) for h in HYPERPARAMS},
        "classes": {"dtype": classes.dtype.str, "values": _to_json_value(classes)},
        "n_features_in": int(model.n_features_in_),
        "metadata": {k: _to_json_value(v) for k, v in metadata.items()},
        "nodes": tree_to_dict(model.root_),
    }


def model_from_dict(d):
    if d.get("format") != FORMAT:
        raise ValueError("Bukan file tree CART")
    if d.get("version") != FORMAT_VERSION:
        raise ValueError(f"Versi format {d.get('version')} tidak dikenal")
    hp = dict(d["hyperparams"])
    hp["categorical_features"] = tuple(hp["categorical_features"])
    model = DecisionTreeScratch(**hp)
    model.classes_ = np.array(d["classes"]["values"], dtype=np.dtype(d["classes"]["dtype"]))
    model.n_features_in_ = d["n_features_in"]
    model.root_ = tree_from_dict(d["nodes"])
    return model


def dumps_model(model, **metadata):
    return json.dumps(model_to_dict(model, **metadata), allow_nan=False, indent=1)


def save_model(model, path, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_model(model, **metadata), encoding="utf-8")
    return path


def load_model(path):
    """Return ``(model, metadata)``. Model langsung bisa ``predict``."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return model_from_dict(d), d.get("metadata", {})


# ---------------------------------------------------------------- cek identik
def trees_equal(a, b):
    """True bila struktur, split, arah null, n_samples, dan proba sama persis."""
    stack = [(get_root(a), get_root(b))]
    while stack:
        x, y = stack.pop()
        if (x.feature_idx, x.split_kind, x.categories_left, bool(x.missing_go_left), x.n_samples) != \
                (y.feature_idx, y.split_kind, y.categories_left, bool(y.missing_go_left), y.n_samples):
            return False
        tx, ty = x.threshold, y.threshold
        if (tx is None) != (ty is None) or (tx is not None and not
                                              (tx == ty or (math.isnan(tx) and math.isnan(ty)))):
            return False
        if not np.array_equal(np.asarray(x.proba), np.asarray(y.proba)):
            return False
        if not is_leaf(x):
            stack += [(x.left, y.left), (x.right, y.right)]
    return True


def models_equal(a, b):
    return (all(getattr(a, h) == getattr(b, h) for h in HYPERPARAMS)
            and a.n_features_in_ == b.n_features_in_
            and a.classes_.dtype == b.classes_.dtype
            and np.array_equal(a.classes_, b.classes_)
            and trees_equal(a.root_, b.root_))
