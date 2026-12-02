# Penjelasan nilai kosong (NaN):
# missing="error"   : NaN ditolak, harus diisi dulu di preprocessing
# missing="partial" : jarak hanya dihitung dari fitur yang terisi di KEDUA data, lalu dikali (jumlah fitur / jumlah fitur yang dipakai).
#                     Rumusnya sama dengan nan_euclidean di scikit-learn.
#
# Parameter p (pangkat bobot jarak), hanya dipakai kalau weights="distance":
#   bobot tetangga = 1 / jarak^p. p=1 sama persis dengan 1/jarak biasa.
#   Untuk p != 1 dihitung sebagai (jarak_min / jarak)^p, hasilnya identik setelah dinormalisasi tetapi tidak underflow untuk p besar.

#   Referensi: Dudani (1976), IEEE Trans. SMC 6(4):325-327; Shepard (1968), Proc. ACM
#   National Conference, 517-524; Cunningham & Delany (2020), arXiv:2004.04523.
#
# Parameter bobot_fitur (bonus 5): bobot tiap fitur pada jarak, None = semua sama.

import numpy as np


class KNN:
    def __init__(self, k=5, metric="euclidean", weights="uniform", missing="error", bobot_fitur=None, p=1.0):
        if k < 1:
            raise ValueError("k harus >= 1")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric harus 'euclidean' atau 'manhattan'")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights harus 'uniform' atau 'distance'")
        if missing not in ("error", "partial"):
            raise ValueError("missing harus 'error' atau 'partial'")
        self.k = int(k)
        self.metric = metric
        self.weights = weights
        self.missing = missing
        if p <= 0:
            raise ValueError("p harus > 0")
        self.p = float(p)
        self.bobot_fitur = None if bobot_fitur is None else np.array(bobot_fitur, dtype=float)

    def _cek_nan(self, X):
        if self.missing == "error" and np.isnan(X).any():
            raise ValueError("X mengandung NaN. Isi dulu, atau pakai KNN(missing='partial')")

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X harus 2 dimensi dan jumlah barisnya sama dengan panjang y")
        if self.bobot_fitur is not None and len(self.bobot_fitur) != X.shape[1]:
            raise ValueError("panjang bobot_fitur harus sama dengan jumlah fitur")
        if self.k > len(X):
            raise ValueError("k lebih besar dari jumlah data latih")
        self._cek_nan(X)
        if y.dtype == object:
            y = y.astype(str)

        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = np.unique(y)
        return self

    def _jarak_data(self, x):
        """jarak satu data uji x ke semua data latih (hasilnya array sepanjang jumlah data latih)"""
        selisih = self.X_train_ - x           
        ada = ~np.isnan(selisih)                # true kalau kedua nilainya terisi
        selisih = np.where(ada, selisih, 0.0)   # fitur yang kosong gaikut dihitung

        if self.bobot_fitur is None:
            w = np.ones(len(x))
        else:
            w = self.bobot_fitur

        if self.metric == "euclidean":
            total = (w * selisih ** 2).sum(axis=1)
        else:
            total = (w * np.abs(selisih)).sum(axis=1)

        bobot_ada = (w * ada).sum(axis=1)
        total = total * w.sum() / np.maximum(bobot_ada, 1e-12)
        total[bobot_ada == 0] = np.inf          # tdk ada fitur yang bisa dibandingkan

        if self.metric == "euclidean":
            return np.sqrt(total)
        return total

    _jarak_satu = _jarak_data  

    def _bobot(self, jarak):
        if self.weights == "uniform":
            return np.ones(len(jarak))
        # kalo ada tetangga berjarak 0 (data yang sama persis), hanya tetangga itu yang dihitung
        if (jarak == 0).any():
            return (jarak == 0).astype(float)
        if self.p == 1.0:
            return 1.0 / jarak
        return (jarak.min() / jarak) ** self.p   # = 1/jarak^p setelah dinormalisasi

    def predict_proba(self, X):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Model belum di-fit")
        X = np.array(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("jumlah fitur X berbeda dengan data latih")
        self._cek_nan(X)

        hasil = np.zeros((len(X), len(self.classes_)))
        for i, x in enumerate(X):
            jarak = self._jarak_data(x)
            terdekat = np.argsort(jarak, kind="stable")[:self.k]   
            label = self.y_train_[terdekat]
            bobot = self._bobot(jarak[terdekat])
            for j, kelas in enumerate(self.classes_):
                hasil[i, j] = bobot[label == kelas].sum()
            hasil[i] = hasil[i] / hasil[i].sum()
        return hasil

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def save(self, path):
        np.savez(path, X_train=self.X_train_, y_train=self.y_train_,
                 k=self.k, metric=self.metric, weights=self.weights, missing=self.missing,
                 bobot_fitur=np.ones(0) if self.bobot_fitur is None else self.bobot_fitur, p=self.p)

    @classmethod
    def load(cls, path):
        path = str(path)
        if not path.endswith(".npz"):
            path = path + ".npz"
        data = np.load(path)
        model = cls(k=int(data["k"]), metric=str(data["metric"]),
                    weights=str(data["weights"]), missing=str(data["missing"]),
                    p=float(data["p"]) if "p" in data.files else 1.0)
        if len(data["bobot_fitur"]) > 0:
            model.bobot_fitur = data["bobot_fitur"]
        model.X_train_ = data["X_train"]
        model.y_train_ = data["y_train"]
        model.classes_ = np.unique(model.y_train_)
        return model
