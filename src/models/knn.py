# Penjelasan nilai kosong (NaN):
# missing="error" : NaN ditolak, harus diisi dulu di preprocessing
# missing="partial" : jarak nya hanya dihitung dari fitur yang terisi di kedua data,lalu dikali (jumlah fitur / jumlah fitur yang dipakai)
#
# Parameter p (pangkat bobot jarak), hanya dipakai kalau weights="distance":
#   bobot tetangga = 1 / jarak^p. p=1 sama persis dengan versi sebelumnya.
#   p > 1 membuat tetangga yang paling dekat jauh lebih berpengaruh daripada
#   tetangga ke-k, sehingga k boleh besar tanpa "mencairkan" skor probabilitas.
#   Sumber eksternal (dicantumkan di referensi laporan):
#   - S. A. Dudani, "The Distance-Weighted k-Nearest-Neighbor Rule," IEEE Trans.
#     Systems, Man, and Cybernetics, SMC-6(4), 325-327, 1976.
#   - D. Shepard, "A two-dimensional interpolation function for irregularly-spaced
#     data," Proc. ACM National Conference, 517-524, 1968 (inverse distance
#     weighting dengan pangkat p).
#   - P. Cunningham dan S. J. Delany, "k-Nearest Neighbour Classifiers, 2nd ed.,"
#     arXiv:2004.04523, 2020 (bagian distance-weighted kNN).
#   Untuk p != 1 bobot dihitung sebagai (jarak_min / jarak)^p. Hasilnya identik
#   dengan 1/jarak^p setelah dinormalisasi (dibagi total bobot), tetapi tidak
#   underflow untuk p besar.


import numpy as np

class KNN:
    def __init__(self, k=5, metric="euclidean", weights="uniform", missing="error", p=1.0):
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

    def _cek_nan(self, X):
        if self.missing == "error" and np.isnan(X).any():
            raise ValueError("X mengandung NaN. Isi dulu, atau pakai KNN(missing='partial')")

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X harus 2 dimensi dan jumlah barisnya sama dengan panjang y")
        if self.k > len(X):
            raise ValueError("k lebih besar dari jumlah data latih")
        self._cek_nan(X)
        if y.dtype == object:
            y = y.astype(str)

        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = np.unique(y)
        return self

    def _jarak_satu(self, x):
        """jarak satu data uji x ke semua data latih"""
        selisih = self.X_train_ - x         
        ada = ~np.isnan(selisih)                # true kalo kedua nilainya terisi
        selisih = np.where(ada, selisih, 0.0)   # fitur yang kosong gaikut dihitung

        if self.metric == "euclidean":
            total = (selisih ** 2).sum(axis=1)
        else:
            total = np.abs(selisih).sum(axis=1)

        jumlah_ada = ada.sum(axis=1)
        total = total * len(x) / np.maximum(jumlah_ada, 1)
        total[jumlah_ada == 0] = np.inf         # tdk ada fitur yang bisa dibandingkan

        if self.metric == "euclidean":
            return np.sqrt(total)
        return total

    def _bobot(self, jarak):
        if self.weights == "uniform":
            return np.ones(len(jarak))
        
        # kalo ada tetangga yg jaraknya 0 (datanya sama persis), berarti hanya tetangga itu yang dihitung
        if (jarak == 0).any():
            return (jarak == 0).astype(float)
        if self.p == 1.0:
            return 1.0 / jarak                  # versi lama, hasil bit-identik
        return (jarak.min() / jarak) ** self.p  # = 1/jarak^p setelah dinormalisasi

    def predict_proba(self, X):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Model belum di-fit")
        X = np.array(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("jumlah fitur X berbeda dengan data latih")
        self._cek_nan(X)

        hasil = np.zeros((len(X), len(self.classes_)))
        for i, x in enumerate(X):
            jarak = self._jarak_satu(x)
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
                 k=self.k, metric=self.metric, weights=self.weights, missing=self.missing, p=self.p)

    @classmethod
    def load(cls, path):
        path = str(path)
        if not path.endswith(".npz"):
            path = path + ".npz"
        data = np.load(path)
        model = cls(k=int(data["k"]), metric=str(data["metric"]),
                    weights=str(data["weights"]), missing=str(data["missing"]),
                    p=float(data["p"]) if "p" in data.files else 1.0)
        model.X_train_ = data["X_train"]
        model.y_train_ = data["y_train"]
        model.classes_ = np.unique(model.y_train_)
        return model