# Tes sederhana untuk KNN buatan sendiri, dibandingkan dengan scikit-learn.
# Tiap fungsi test_... memakai assert. Kalau ada yang gagal, muncul AssertionError.

import os
import sys

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src", "models"))
from knn import KNN


def siapkan_data():
    # data breast cancer -> bagi latih/uji, lalu standardisasi pakai rata-rata dan std data latih
    X, y = load_breast_cancer(return_X_y=True)
    X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    rata = X_latih.mean(axis=0)
    std = X_latih.std(axis=0)
    return (X_latih - rata) / std, (X_uji - rata) / std, y_latih, y_uji


def bolongi(X, seed=0):
    # kosongkan sekitar 8% nilai secara acak
    rng = np.random.default_rng(seed)
    X = X.copy()
    X[rng.random(X.shape) < 0.08] = np.nan
    return X


def matriks_jarak(model, X):
    # jarak tiap baris X ke semua data latih
    return np.array([model._jarak_data(x) for x in X])


def harus_error(fungsi, jenis_error):
    # memastikan fungsi menimbulkan error 
    try:
        fungsi()
    except jenis_error:
        return
    raise AssertionError("seharusnya error, tapi tidak error")


def test_sama_sklearn():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    for k in (1, 3, 5, 15):
        for metric in ("euclidean", "manhattan"):
            for weights in ("uniform", "distance"):
                punya = KNN(k=k, metric=metric, weights=weights).fit(X_latih, y_latih)
                sk = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights).fit(X_latih, y_latih)
                assert np.array_equal(punya.predict(X_uji), sk.predict(X_uji)), (k, metric, weights)
                assert np.allclose(punya.predict_proba(X_uji), sk.predict_proba(X_uji)), (k, metric, weights)


def test_prediksi_data_latih():
    # jarak 0 (data yang sama persis) harus diproses seperti sklearn
    X_latih, _, y_latih, _ = siapkan_data()
    punya = KNN(k=5, weights="distance").fit(X_latih, y_latih)
    sk = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(X_latih, y_latih)
    # sklearn menghitung jarak 0 sebagai ~1e-7 (pembulatan), jadi toleransinya dilonggarkan
    assert np.allclose(punya.predict_proba(X_latih), sk.predict_proba(X_latih), atol=1e-6)
    assert np.array_equal(punya.predict(X_latih), y_latih)


def test_tiga_kelas():
    X, y = load_iris(return_X_y=True)
    punya = KNN(k=7, weights="distance").fit(X, y)
    sk = KNeighborsClassifier(n_neighbors=7, weights="distance").fit(X, y)
    assert np.array_equal(punya.predict(X), sk.predict(X))
    assert np.allclose(punya.predict_proba(X), sk.predict_proba(X))


def test_proba_valid():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    proba = KNN(k=9, weights="distance").fit(X_latih, y_latih).predict_proba(X_uji)
    assert proba.shape == (len(X_uji), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_save_load():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    model = KNN(k=11, metric="manhattan", weights="distance").fit(X_latih, y_latih)
    model.save("tmp_knn")
    model2 = KNN.load("tmp_knn")
    os.remove("tmp_knn.npz")
    assert (model2.k, model2.metric, model2.weights) == (11, "manhattan", "distance")
    assert np.array_equal(model2.predict_proba(X_uji), model.predict_proba(X_uji))


def test_hasil_sama_kalau_diulang():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    a = KNN(k=5, weights="distance").fit(X_latih, y_latih).predict_proba(X_uji)
    b = KNN(k=5, weights="distance").fit(X_latih, y_latih).predict_proba(X_uji)
    assert np.array_equal(a, b)


def test_label_text():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    label = np.where(y_latih == 1, "jinak", "ganas")
    hasil = KNN(k=5).fit(X_latih, label).predict(X_uji)
    assert set(hasil) <= {"jinak", "ganas"}


def test_input_salah():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    harus_error(lambda: KNN(k=0), ValueError)
    harus_error(lambda: KNN(metric="cosine"), ValueError)
    harus_error(lambda: KNN(weights="aneh"), ValueError)
    harus_error(lambda: KNN(k=len(X_latih) + 1).fit(X_latih, y_latih), ValueError)   # k terlalu besar
    harus_error(lambda: KNN().predict(X_uji), RuntimeError)                          # belum di-fit
    harus_error(lambda: KNN().fit(bolongi(X_latih), y_latih), ValueError)            # ada NaN
    model = KNN().fit(X_latih, y_latih)
    harus_error(lambda: model.predict(X_uji[:, :5]), ValueError)                     # jumlah fitur beda
    harus_error(lambda: model.predict(bolongi(X_uji)), ValueError)                   # data uji ada NaN


def test_nan_jarak_sklearn():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    X_latih, X_uji = bolongi(X_latih), bolongi(X_uji, seed=1)
    model = KNN(missing="partial").fit(X_latih, y_latih)
    assert np.allclose(matriks_jarak(model, X_uji), nan_euclidean_distances(X_uji, X_latih))


def test_nan_manhattan_manual():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    X_latih, X_uji = bolongi(X_latih)[:60], bolongi(X_uji, seed=1)[:15]
    model = KNN(metric="manhattan", missing="partial").fit(X_latih, y_latih[:60])
    jarak = matriks_jarak(model, X_uji)
    jumlah_fitur = X_uji.shape[1]
    for i in range(len(X_uji)):
        for j in range(len(X_latih)):
            ada = ~np.isnan(X_uji[i]) & ~np.isnan(X_latih[j])
            manual = np.abs(X_uji[i][ada] - X_latih[j][ada]).sum() * jumlah_fitur / ada.sum()
            assert abs(jarak[i, j] - manual) < 1e-9


def test_nan_prediksi():
    X_latih, X_uji, y_latih, y_uji = siapkan_data()
    X_latih, X_uji = bolongi(X_latih), bolongi(X_uji, seed=1)
    for metric in ("euclidean", "manhattan"):
        model = KNN(k=7, metric=metric, weights="distance", missing="partial").fit(X_latih, y_latih)
        assert (model.predict(X_uji) == y_uji).mean() > 0.9


def test_saveload_partial():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    X_latih, X_uji = bolongi(X_latih), bolongi(X_uji, seed=1)
    model = KNN(k=9, metric="manhattan", weights="distance", missing="partial").fit(X_latih, y_latih)
    model.save("tmp_knn")
    model2 = KNN.load("tmp_knn")
    os.remove("tmp_knn.npz")
    assert model2.missing == "partial"
    assert np.array_equal(model2.predict_proba(X_uji), model.predict_proba(X_uji))


def test_without_nan():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    biasa = KNN(k=7, metric="manhattan", weights="distance").fit(X_latih, y_latih)
    parsial = KNN(k=7, metric="manhattan", weights="distance", missing="partial").fit(X_latih, y_latih)
    assert np.allclose(biasa.predict_proba(X_uji), parsial.predict_proba(X_uji))


def test_bobot_fitur():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    # bobot semua 1 harus sama dengan tanpa bobot
    a = KNN(k=7, metric="manhattan", weights="distance").fit(X_latih, y_latih)
    b = KNN(k=7, metric="manhattan", weights="distance", bobot_fitur=np.ones(X_latih.shape[1])).fit(X_latih, y_latih)
    assert np.array_equal(a.predict_proba(X_uji), b.predict_proba(X_uji))
    # bobot 0 pada suatu fitur sama dengan membuang fitur itu (euclidean, cocok dengan sklearn)
    w = np.ones(X_latih.shape[1]); w[:10] = 0
    c = KNN(k=7, weights="distance", bobot_fitur=w).fit(X_latih, y_latih)
    sk = KNeighborsClassifier(n_neighbors=7, weights="distance").fit(X_latih[:, 10:], y_latih)
    assert np.allclose(c.predict_proba(X_uji), sk.predict_proba(X_uji[:, 10:]))
    # bobot yang panjangnya salah ditolak
    harus_error(lambda: KNN(bobot_fitur=np.ones(3)).fit(X_latih, y_latih), ValueError)


def test_saveload_bobot():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    w = np.linspace(0.1, 1, X_latih.shape[1])
    model = KNN(k=9, metric="manhattan", weights="distance", bobot_fitur=w).fit(X_latih, y_latih)
    model.save("tmp_knn")
    model2 = KNN.load("tmp_knn")
    os.remove("tmp_knn.npz")
    assert np.array_equal(model2.bobot_fitur, w)
    assert np.array_equal(model2.predict_proba(X_uji), model.predict_proba(X_uji))


def test_pangkat_p():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    p1 = KNN(k=9, weights="distance", p=1).fit(X_latih, y_latih).predict_proba(X_uji)
    sk = KNeighborsClassifier(n_neighbors=9, weights="distance").fit(X_latih, y_latih).predict_proba(X_uji)
    assert np.allclose(p1, sk)
    # p=3 harus sama dengan bobot 1/jarak^3 yang dihitung manual
    model = KNN(k=9, weights="distance", p=3).fit(X_latih, y_latih)
    p3 = model.predict_proba(X_uji[:20])
    for i, x in enumerate(X_uji[:20]):
        jarak = np.sqrt(((X_latih - x) ** 2).sum(axis=1))
        idx = np.argsort(jarak, kind="stable")[:9]
        bobot = 1.0 / jarak[idx] ** 3
        manual = np.array([bobot[y_latih[idx] == c].sum() for c in model.classes_])
        assert np.allclose(p3[i], manual / manual.sum())
    # p besar tidak boleh menghasilkan NaN
    besar = KNN(k=15, weights="distance", p=50).fit(X_latih, y_latih).predict_proba(X_uji)
    assert not np.isnan(besar).any()
    harus_error(lambda: KNN(p=0), ValueError)


def test_saveload_p():
    X_latih, X_uji, y_latih, _ = siapkan_data()
    model = KNN(k=11, metric="manhattan", weights="distance", p=4,
                bobot_fitur=np.linspace(0.1, 1, X_latih.shape[1])).fit(X_latih, y_latih)
    model.save("tmp_knn")
    model2 = KNN.load("tmp_knn")
    os.remove("tmp_knn.npz")
    assert model2.p == 4.0
    assert np.array_equal(model2.predict_proba(X_uji), model.predict_proba(X_uji))


if __name__ == "__main__":
    test_sama_sklearn()
    test_prediksi_data_latih()
    test_tiga_kelas()
    test_proba_valid()
    test_save_load()
    test_hasil_sama_kalau_diulang()
    test_label_text()
    test_input_salah()
    test_nan_jarak_sklearn()
    test_nan_manhattan_manual()
    test_nan_prediksi()
    test_saveload_partial()
    test_without_nan()
    test_bobot_fitur()
    test_saveload_bobot()
    test_pangkat_p()
    test_saveload_p()
    print("semua tes lolos")
