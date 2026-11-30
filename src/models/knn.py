# Nilai kosong (NaN):
# missing="error" (default) NaN ditolak, harus isi dulu di preprocessing
# missing="partial" jarak nya dihitung dari fitur yang terisi di kedua baris,lalu dikali (jumlah fitur / jumlah fitur yang dipakai), tidak ada nilai yang diisi/ditebak

import numpy as np


class KNN:
    def __init__(self, k=5, metric="euclidean", weights="uniform", batch_size=None, missing="error"):
        if k < 1:
            raise ValueError("k harus >= 1")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric harus 'euclidean' atau 'manhattan'")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights harus 'uniform' atau 'distance'")
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size harus >= 1 atau None")
        if missing not in ("error", "partial"):
            raise ValueError("missing harus 'error' atau 'partial'")
        self.k = int(k)
        self.metric = metric
        self.weights = weights
        self.batch_size = batch_size   
        self.missing = missing

    # cek input 

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X harus array 2 dimensi")
        if np.isinf(X).any():
            raise ValueError("X mengandung inf")
        if self.missing == "error" and np.isnan(X).any():
            raise ValueError("X mengandung NaN, harus isi dulu di preprocessing, atau pakai KNN(missing='partial')")
        return X

    def _check_fitted(self):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Model belum di fit")

    #  training 

    def fit(self, X, y):
        X = self._check_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y harus 1 dimensi dan panjangnya sama dengan jumlah baris X")
        if self.k > len(X):
            raise ValueError("k lebih besar dari jumlah data latih")
        if y.dtype == object:
            y = y.astype(str)   

        self.classes_, self.y_idx_ = np.unique(y, return_inverse=True)
        self.X_train_ = X
        self._siapkan_cache()
        return self

    def _siapkan_cache(self):
        """hitungan yang dipakai berulang saat prediksi"""
        mask = ~np.isnan(self.X_train_)
        self._train_ada_nan = not mask.all()
        train0 = np.where(mask, self.X_train_, 0.0)    
        self._train_sq = (train0 ** 2).sum(axis=1)
        self._train_T = None                            
        if self.missing == "partial":
            self._train_m = mask.astype(float)
            self._train0 = train0
            self._train0_sq = train0 ** 2
            self._train0_T = None
            self._train_m_T = None


    def _ukuran_batch(self):
        if self.batch_size is not None:
            return self.batch_size
  
        return int(min(2048, max(1, 5_000_000 // len(self.X_train_))))

    def _distances(self, Xb):
        """matriks jarak (len(Xb) x n_latih) dihitung sekaligus """
        if self.missing == "partial" and (self._train_ada_nan or np.isnan(Xb).any()):
            return self._distances_parsial(Xb)

        if self.metric == "euclidean":
            d2 = (Xb ** 2).sum(axis=1)[:, None] + self._train_sq[None, :] - 2.0 * (Xb @ self.X_train_.T)
            d2[d2 < 1e-10] = 0.0
            return np.sqrt(d2)

        if self._train_T is None:
            self._train_T = np.ascontiguousarray(self.X_train_.T)
        XbT = np.ascontiguousarray(Xb.T)
        d = np.zeros((len(Xb), len(self.X_train_)))
        tmp = np.empty_like(d)
        for j in range(XbT.shape[0]):
            np.subtract(XbT[j][:, None], self._train_T[j][None, :], out=tmp)
            np.abs(tmp, out=tmp)
            d += tmp
        return d

    def _distances_parsial(self, Xb):
        """jarak yang hanya memakai fitur terisi di kedua baris, lalu diskalakan ke D fitur"""
        D = Xb.shape[1]
        mx = (~np.isnan(Xb)).astype(float)
        xb0 = np.where(mx > 0, Xb, 0.0)
        cnt = mx @ self._train_m.T                     

        if self.metric == "euclidean":
            s = (xb0 ** 2) @ self._train_m.T + mx @ self._train0_sq.T - 2.0 * (xb0 @ self._train0.T)
            s[s < 1e-10] = 0.0
        else:
            if self._train0_T is None:
                self._train0_T = np.ascontiguousarray(self._train0.T)
                self._train_m_T = np.ascontiguousarray(self._train_m.T)
            x0T = np.ascontiguousarray(xb0.T)
            mxT = np.ascontiguousarray(mx.T)
            s = np.zeros_like(cnt)
            tmp = np.empty_like(cnt)
            for j in range(D):
                np.subtract(x0T[j][:, None], self._train0_T[j][None, :], out=tmp)
                np.abs(tmp, out=tmp)
                tmp *= mxT[j][:, None]
                tmp *= self._train_m_T[j][None, :]
                s += tmp

        with np.errstate(divide="ignore", invalid="ignore"):
            d = s * (D / cnt)
        d[cnt == 0] = np.inf                       
        return np.sqrt(d) if self.metric == "euclidean" else d

    def _neighbors(self, Xb):
        """jarak dan indeks k tetangga terdekat, urutan dari yang paling dekat"""
        d = self._distances(Xb)
        k = self.k
        if k < d.shape[1]:
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        else:
            idx = np.tile(np.arange(d.shape[1]), (len(d), 1))
        dk = np.take_along_axis(d, idx, axis=1)
        urut = np.argsort(dk, axis=1, kind="stable")
        return np.take_along_axis(dk, urut, axis=1), np.take_along_axis(idx, urut, axis=1)

    def _bobot(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        with np.errstate(divide="ignore"):
            w = 1.0 / dist

        ada_nol = np.isinf(w).any(axis=1)
        w[ada_nol] = (dist[ada_nol] == 0).astype(float)
        return w

    #  prediksi 

    def predict_proba(self, X):
        self._check_fitted()
        X = self._check_X(X)
        if X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("jumlah fitur X berbeda dengan data latih")

        n_kelas = len(self.classes_)
        hasil = np.zeros((len(X), n_kelas))
        ukuran = self._ukuran_batch()
        for awal in range(0, len(X), ukuran):
            Xb = X[awal:awal + ukuran]
            dist, idx = self._neighbors(Xb)
            label = self.y_idx_[idx]
            w = self._bobot(dist)
            for c in range(n_kelas):
                hasil[awal:awal + len(Xb), c] = (w * (label == c)).sum(axis=1)
        return hasil / hasil.sum(axis=1, keepdims=True)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    # save load  

    @staticmethod
    def _npz(path):
        path = str(path)
        return path if path.endswith(".npz") else path + ".npz"

    def save(self, path):
        self._check_fitted()
        np.savez(self._npz(path),
                 X_train=self.X_train_, y_idx=self.y_idx_, classes=self.classes_,
                 k=self.k, metric=self.metric, weights=self.weights, missing=self.missing,
                 batch_size=-1 if self.batch_size is None else self.batch_size)

    @classmethod
    def load(cls, path):
        data = np.load(cls._npz(path), allow_pickle=False)
        bs = int(data["batch_size"])
        model = cls(k=int(data["k"]), metric=str(data["metric"]), weights=str(data["weights"]),
                    batch_size=None if bs < 0 else bs, missing=str(data["missing"]))
        model.X_train_ = data["X_train"]
        model.y_idx_ = data["y_idx"]
        model.classes_ = data["classes"]
        model._siapkan_cache()
        return model
