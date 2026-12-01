"""Penanganan nilai null pada tree CART (bagian Orang 5).

Cara CART di ``src/dtl.py`` menangani null (sudah di dalam ``_grow``):
1. Pencarian split hanya memakai baris yang fiturnya tidak null.
2. Untuk setiap kandidat split, baris null dicoba dikirim ke kiri dan ke
   kanan. Kombinasi (split, arah null) dengan impurity Gini tertimbang anak
   paling kecil yang dipilih, lalu arahnya disimpan di ``missing_go_left``.
   Kalau seri, null ke kanan (kolom pertama di ``argmin``). Arah yang
   membuat anak lebih kecil dari ``min_samples_leaf`` tidak boleh dipilih.
3. Kandidat khusus ``split_kind="missing"``: null ke kiri, tidak null ke
   kanan. Dipakai bila "nilainya kosong" sendiri sudah informatif.
4. Node tanpa baris null di data latih: null ikut anak dengan sampel lebih
   banyak (seri ke kiri), mirip strategi "most common value".
5. Saat prediksi, nilai null mengikuti ``missing_go_left``.

Modul ini tidak mengubah cara CART belajar. Isinya:
- ``split_mask`` / ``apply_tree``: perutean baris (termasuk null) yang sama
  persis dengan ``DecisionTreeScratch.predict_proba``, dipakai untuk uji dan
  untuk analisis per daun.
- ``choose_missing_direction`` / ``assign_missing_directions``: aturan arah
  null yang sama, dihitung ulang dari data latih. Dipakai untuk tree yang
  arah null-nya belum ada (misal hasil konversi dari sklearn) dan untuk
  memeriksa bahwa arah yang disimpan CART memang hasil aturan di atas.
- ``missing_report``: tabel per node (n null, arah, impurity kedua arah)
  untuk laporan.

Gagasan "coba kirim null ke kiri dan ke kanan, pilih yang impurity-nya
lebih kecil" sama dengan cara scikit-learn >= 1.3 menangani NaN pada
DecisionTreeClassifier (lihat referensi [R1] di README_Orang5_update.md).
"""
import numpy as np

from .node import get_root, is_leaf


# ---------------------------------------------------------------- dasar
def is_missing(values):
    """Mask null, sama dengan ``_is_missing`` di dtl.py (None atau NaN float)."""
    values = np.asarray(values, dtype=object)
    flat = [v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))
            for v in values.ravel()]
    return np.array(flat, dtype=bool).reshape(values.shape)


def prepare_X(X, categorical_features=()):
    """Konversi kolom numerik ke float, sama seperti ``_convert_numeric_columns``."""
    X = np.array(X, dtype=object)
    if X.ndim != 2:
        raise ValueError("X harus 2D")
    for j in range(X.shape[1]):
        if j not in categorical_features:
            X[:, j] = X[:, j].astype(float)
    return X


def encode_labels(y, classes):
    """Label -> indeks kelas sesuai urutan ``classes`` (classes_ milik model)."""
    classes = np.asarray(classes)
    lookup = {c: i for i, c in enumerate(classes.tolist())}
    return np.array([lookup[v] for v in np.asarray(y, dtype=object).tolist()], dtype=int)


def class_counts(y_idx, n_classes):
    return np.bincount(np.asarray(y_idx, dtype=int), minlength=n_classes).astype(float)


def gini_from_counts(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return float(1.0 - np.sum(p ** 2))


def weighted_child_gini(c_left, c_right):
    n = c_left.sum() + c_right.sum()
    if n == 0:
        return 0.0
    return (c_left.sum() * gini_from_counts(c_left)
            + c_right.sum() * gini_from_counts(c_right)) / n


# ---------------------------------------------------------------- perutean
def goes_left_observed(values, node):
    """Arah kiri untuk nilai tidak null. Return ``(left, missing)``."""
    values = np.asarray(values, dtype=object)
    miss = is_missing(values)
    left = np.zeros(values.shape, dtype=bool)
    obs = ~miss
    if node.split_kind == "categorical":
        cats = node.categories_left
        left[obs] = [v in cats for v in values[obs]]
    elif node.split_kind == "numeric":
        left[obs] = values[obs].astype(float) <= node.threshold
    # split "missing": semua nilai tidak null ke kanan
    return left, miss


def split_mask(values, node):
    """Mask baris yang ke kiri. Null ke kiri bila split "missing" atau ``missing_go_left``."""
    left, miss = goes_left_observed(values, node)
    left[miss] = True if node.split_kind == "missing" else bool(node.missing_go_left)
    return left


def apply_tree(tree, X, categorical_features=None):
    """Daun tujuan setiap baris, dirutekan per batch.

    ``tree`` boleh model ``DecisionTreeScratch`` (konversi kolom numerik
    otomatis) atau root saja.
    """
    root = get_root(tree)
    if categorical_features is None:
        categorical_features = getattr(tree, "categorical_features", ())
    X = prepare_X(X, categorical_features)
    out = np.empty(len(X), dtype=object)
    stack = [(root, np.arange(len(X)))]
    while stack:
        node, idx = stack.pop()
        if len(idx) == 0:
            continue
        if is_leaf(node):
            out[idx] = [node] * len(idx)
            continue
        go_left = split_mask(X[idx, node.feature_idx], node)
        stack.append((node.left, idx[go_left]))
        stack.append((node.right, idx[~go_left]))
    return out


def predict_proba_tree(tree, X, categorical_features=None):
    return np.vstack([leaf.proba for leaf in apply_tree(tree, X, categorical_features)])


def predict_tree(tree, X, classes=None, categorical_features=None):
    pred = predict_proba_tree(tree, X, categorical_features).argmax(axis=1)
    classes = getattr(tree, "classes_", None) if classes is None else classes
    return pred if classes is None else np.asarray(classes)[pred]


# ---------------------------------------------------------------- arah null
def choose_missing_direction(c_left, c_right, c_missing, min_samples_leaf=1):
    """Pilih arah null untuk satu split dari jumlah kelas tiap bagian.

    c_left, c_right : jumlah per kelas baris tidak null di kiri / kanan.
    c_missing       : jumlah per kelas baris null di node ini.

    Aturannya sama dengan CART di dtl.py: bandingkan impurity Gini tertimbang
    bila null ke kiri vs ke kanan (seri -> kanan). Tanpa baris null, ikut anak
    dengan sampel lebih banyak (seri -> kiri). Arah yang membuat salah satu
    anak berisi kurang dari ``min_samples_leaf`` sampel tidak boleh dipilih
    (CART memberi biaya tak hingga). Return ``(missing_go_left, info)``.
    """
    c_left, c_right, c_missing = (np.asarray(c, dtype=float) for c in (c_left, c_right, c_missing))
    if c_missing.sum() == 0:
        n_l, n_r = c_left.sum(), c_right.sum()
        return bool(n_l >= n_r), {"rule": "most_samples", "n_missing": 0,
                                  "gini_if_left": None, "gini_if_right": None}
    gini_left = weighted_child_gini(c_left + c_missing, c_right)
    gini_right = weighted_child_gini(c_left, c_right + c_missing)
    if min(c_left.sum() + c_missing.sum(), c_right.sum()) < min_samples_leaf:
        gini_left = np.inf
    if min(c_left.sum(), c_right.sum() + c_missing.sum()) < min_samples_leaf:
        gini_right = np.inf
    return bool(gini_left < gini_right), {
        "rule": "impurity", "n_missing": int(c_missing.sum()),
        "gini_if_left": gini_left, "gini_if_right": gini_right}


def _walk_training_data(tree, X, y, classes, categorical_features):
    """Generator (node, idx, left_obs, miss) dari akar ke bawah dengan data latih."""
    root = get_root(tree)
    if categorical_features is None:
        categorical_features = getattr(tree, "categorical_features", ())
    X = prepare_X(X, categorical_features)
    stack = [(root, np.arange(len(X)))]
    while stack:
        node, idx = stack.pop()
        if is_leaf(node):
            continue
        left_obs, miss = goes_left_observed(X[idx, node.feature_idx], node)
        yield node, idx, left_obs, miss
        go_left = left_obs.copy()
        go_left[miss] = True if node.split_kind == "missing" else bool(node.missing_go_left)
        stack.append((node.right, idx[~go_left]))
        stack.append((node.left, idx[go_left]))


def assign_missing_directions(tree, X, y, classes=None, categorical_features=None):
    """Isi ulang ``missing_go_left`` semua split dari data latih (in-place).

    Data dirutekan dari akar. Di tiap node, arah null dipilih dengan
    ``choose_missing_direction`` lalu baris null ikut ke anak itu. Node
    ``split_kind="missing"`` dilewati karena arahnya sudah tetap.
    """
    classes = getattr(tree, "classes_", None) if classes is None else classes
    y_idx = encode_labels(y, classes)
    k = len(classes)
    for node, idx, left_obs, miss in _walk_training_data(tree, X, y, classes, categorical_features):
        if node.split_kind == "missing":
            continue
        yi = y_idx[idx]
        node.missing_go_left, _ = choose_missing_direction(
            class_counts(yi[left_obs & ~miss], k), class_counts(yi[~left_obs & ~miss], k),
            class_counts(yi[miss], k), getattr(tree, "min_samples_leaf", 1))
    return tree


def missing_report(tree, X, y, feature_names=None, classes=None, categorical_features=None):
    """Tabel per node split: fitur, jenis split, n null, arah null, Gini kedua arah.

    Kolom ``cocok`` = True bila arah yang disimpan tree sama dengan hasil
    ``choose_missing_direction`` (harus selalu True untuk tree CART dtl.py).
    Return list of dict (bisa langsung ``pd.DataFrame(...)``).
    """
    classes = getattr(tree, "classes_", None) if classes is None else classes
    y_idx = encode_labels(y, classes)
    k = len(classes)
    rows = []
    for node, idx, left_obs, miss in _walk_training_data(tree, X, y, classes, categorical_features):
        yi = y_idx[idx]
        fname = feature_names[node.feature_idx] if feature_names is not None else f"x[{node.feature_idx}]"
        row = {"fitur": fname, "split": node.split_kind, "n_node": int(len(idx)),
               "n_null": int(miss.sum()), "null_ke_kiri": bool(node.missing_go_left)}
        if node.split_kind == "missing":
            row.update(aturan="split null vs tidak null", gini_null_kiri=None,
                       gini_null_kanan=None, cocok=True)
        else:
            expected, info = choose_missing_direction(
                class_counts(yi[left_obs & ~miss], k), class_counts(yi[~left_obs & ~miss], k),
                class_counts(yi[miss], k), getattr(tree, "min_samples_leaf", 1))
            row.update(aturan=info["rule"], gini_null_kiri=info["gini_if_left"],
                       gini_null_kanan=info["gini_if_right"],
                       cocok=expected == bool(node.missing_go_left))
        rows.append(row)
    return rows
