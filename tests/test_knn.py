import os
import sys
import tempfile
import unittest

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "models"))
from knn import KNN


def matriks_jarak(model, X):
    """jarak tiap baris X ke semua data latih, disusun jadi satu matriks"""
    return np.array([model._jarak_satu(x) for x in X])


def data_kanker():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr)       
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


class TestKNNvsSklearn(unittest.TestCase):
    def test_semua_kombinasi_sama_dengan_sklearn(self):
        Xtr, Xte, ytr, _ = data_kanker()
        for k in (1, 3, 5, 15):
            for metric in ("euclidean", "manhattan"):
                for weights in ("uniform", "distance"):
                    punya = KNN(k=k, metric=metric, weights=weights).fit(Xtr, ytr)
                    sk = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights).fit(Xtr, ytr)
                    nama = f"k={k} {metric} {weights}"
                    np.testing.assert_array_equal(punya.predict(Xte), sk.predict(Xte), err_msg=nama)
                    np.testing.assert_allclose(punya.predict_proba(Xte), sk.predict_proba(Xte),
                                               atol=1e-9, err_msg=nama)

    def test_prediksi_di_data_latih_sendiri(self):
        # jarak yg 0 (titik nya sama persis) prosesnya sama kyk sklearn
        Xtr, _, ytr, _ = data_kanker()
        punya = KNN(k=5, weights="distance").fit(Xtr, ytr)
        sk = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(Xtr, ytr)

        # sklearn menghitung jarak titik yang sama jadi ~1e-7 (pembulatan),
        # jadi probabilitasnya beda sekitar 1e-7 dari punya kita yang membulatkannya ke 0

        np.testing.assert_allclose(punya.predict_proba(Xtr), sk.predict_proba(Xtr), atol=1e-6)
        np.testing.assert_array_equal(punya.predict(Xtr), sk.predict(Xtr))
        np.testing.assert_array_equal(punya.predict(Xtr), ytr)

    def test_multikelas(self):
        X, y = load_iris(return_X_y=True)
        punya = KNN(k=7, weights="distance").fit(X, y)
        sk = KNeighborsClassifier(n_neighbors=7, weights="distance").fit(X, y)
        np.testing.assert_array_equal(punya.predict(X), sk.predict(X))
        np.testing.assert_allclose(punya.predict_proba(X), sk.predict_proba(X), atol=1e-9)


class TestKNNLain(unittest.TestCase):
    def test_proba_valid(self):
        Xtr, Xte, ytr, _ = data_kanker()
        p = KNN(k=9, weights="distance").fit(Xtr, ytr).predict_proba(Xte)
        self.assertEqual(p.shape, (len(Xte), 2))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_save_load_identik(self):
        Xtr, Xte, ytr, _ = data_kanker()
        model = KNN(k=11, metric="manhattan", weights="distance").fit(Xtr, ytr)
        with tempfile.TemporaryDirectory() as d:
            model.save(os.path.join(d, "knn"))       
            lagi = KNN.load(os.path.join(d, "knn"))
            self.assertEqual((lagi.k, lagi.metric, lagi.weights), (11, "manhattan", "distance"))
            np.testing.assert_array_equal(lagi.predict_proba(Xte), model.predict_proba(Xte))
            np.testing.assert_array_equal(lagi.predict(Xte), model.predict(Xte))

    def test_label_string(self):
        Xtr, Xte, ytr, _ = data_kanker()
        label = np.where(ytr == 1, "jinak", "ganas").astype(object)
        model = KNN(k=5).fit(Xtr, label)
        self.assertTrue(set(model.predict(Xte)) <= {"jinak", "ganas"})
        with tempfile.TemporaryDirectory() as d:
            model.save(os.path.join(d, "m.npz"))
            np.testing.assert_array_equal(KNN.load(os.path.join(d, "m.npz")).predict(Xte),
                                          model.predict(Xte))

    def test_input_salah(self):
        Xtr, Xte, ytr, _ = data_kanker()
        with self.assertRaises(ValueError):
            KNN(k=0)
        with self.assertRaises(ValueError):
            KNN(metric="cosine")
        with self.assertRaises(ValueError):
            KNN(weights="aneh")
        with self.assertRaises(ValueError):
            KNN(k=len(Xtr) + 1).fit(Xtr, ytr)
        with self.assertRaises(RuntimeError):
            KNN().predict(Xte)
        bolong = Xtr.copy()
        bolong[0, 0] = np.nan
        with self.assertRaises(ValueError):
            KNN().fit(bolong, ytr)
        model = KNN().fit(Xtr, ytr)
        with self.assertRaises(ValueError):
            model.predict(Xte[:, :5])

    def test_deterministik(self):
        Xtr, Xte, ytr, _ = data_kanker()
        a = KNN(k=5, weights="distance").fit(Xtr, ytr).predict_proba(Xte)
        b = KNN(k=5, weights="distance").fit(Xtr, ytr).predict_proba(Xte)
        np.testing.assert_array_equal(a, b)


class TestKNNNilaiKosong(unittest.TestCase):
    def _data_bolong(self, frac=0.08, seed=0):
        Xtr, Xte, ytr, yte = data_kanker()
        rng = np.random.default_rng(seed)
        Xtr = Xtr.copy(); Xte = Xte.copy()
        Xtr[rng.random(Xtr.shape) < frac] = np.nan
        Xte[rng.random(Xte.shape) < frac] = np.nan
        return Xtr, Xte, ytr, yte

    def test_mode_default_menolak_nan(self):
        Xtr, Xte, ytr, _ = self._data_bolong()
        with self.assertRaises(ValueError):
            KNN().fit(Xtr, ytr)
        model = KNN().fit(np.nan_to_num(Xtr), ytr)
        with self.assertRaises(ValueError):
            model.predict(Xte)

    def test_jarak_euclidean_sama_dengan_sklearn_nan_euclidean(self):
        from sklearn.metrics.pairwise import nan_euclidean_distances
        Xtr, Xte, ytr, _ = self._data_bolong()
        model = KNN(missing="partial").fit(Xtr, ytr)
        np.testing.assert_allclose(matriks_jarak(model, Xte), nan_euclidean_distances(Xte, Xtr), atol=1e-8)

    def test_jarak_manhattan_parsial_sama_dengan_hitungan_manual(self):
        Xtr, Xte, ytr, _ = self._data_bolong()
        Xtr, Xte = Xtr[:60], Xte[:15]
        model = KNN(metric="manhattan", missing="partial").fit(Xtr, ytr[:60])
        manual = np.zeros((len(Xte), len(Xtr)))
        D = Xte.shape[1]
        for i in range(len(Xte)):
            for j in range(len(Xtr)):
                ok = ~np.isnan(Xte[i]) & ~np.isnan(Xtr[j])
                manual[i, j] = np.abs(Xte[i][ok] - Xtr[j][ok]).sum() * D / ok.sum()
        np.testing.assert_allclose(matriks_jarak(model, Xte), manual, atol=1e-9)

    def test_tanpa_nan_hasilnya_sama_dengan_mode_biasa(self):
        Xtr, Xte, ytr, _ = data_kanker()
        for metric in ("euclidean", "manhattan"):
            a = KNN(k=7, metric=metric, weights="distance").fit(Xtr, ytr).predict_proba(Xte)
            b = KNN(k=7, metric=metric, weights="distance", missing="partial").fit(Xtr, ytr).predict_proba(Xte)
            np.testing.assert_allclose(a, b)

    def test_prediksi_dengan_nan_valid_dan_masih_akurat(self):
        Xtr, Xte, ytr, yte = self._data_bolong()
        for metric in ("euclidean", "manhattan"):
            model = KNN(k=7, metric=metric, weights="distance", missing="partial").fit(Xtr, ytr)
            p = model.predict_proba(Xte)
            np.testing.assert_allclose(p.sum(axis=1), 1.0)
            self.assertGreater((model.predict(Xte) == yte).mean(), 0.9)

    def test_save_load_mode_parsial(self):
        Xtr, Xte, ytr, _ = self._data_bolong()
        model = KNN(k=9, metric="manhattan", weights="distance", missing="partial").fit(Xtr, ytr)
        with tempfile.TemporaryDirectory() as d:
            model.save(os.path.join(d, "m"))
            lagi = KNN.load(os.path.join(d, "m"))
            self.assertEqual(lagi.missing, "partial")
            np.testing.assert_array_equal(lagi.predict_proba(Xte), model.predict_proba(Xte))


if __name__ == "__main__":
    unittest.main()
