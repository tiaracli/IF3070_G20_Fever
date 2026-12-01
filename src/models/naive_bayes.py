import json
from pathlib import Path

import numpy as np


class NaiveBayes:
    def __init__(self, alpha=1.0, varians_smoothing=1e-9, total_bin=None):
        self.alpha = alpha
        self.varians_smoothing = varians_smoothing
        self.total_bin = total_bin
        self.classes = np.array([])
        self.biner_column = np.array([], dtype=int)
        self.numerik_column = np.array([], dtype=int)
        self.prior_probability = np.array([])
        self.biner_probability = np.array([])
        self.mean = np.array([])
        self.varians = np.array([])
        self.batas_bin = []
        self.bin_probability = []

    def _nomor_bin(self, X):
        return [
            np.searchsorted(edges, X[:, j], side="right")
            for edges, j in zip(self.batas_bin, self.numerik_column)
        ]

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes = np.unique(y)
        is_biner = np.all(np.isin(X, [0, 1]), axis=0)
        self.biner_column = np.flatnonzero(is_biner)
        self.numerik_column = np.flatnonzero(~is_biner)
        if self.total_bin:
            kuantil_point = np.linspace(0, 1, self.total_bin + 1)[1:-1]
            self.batas_bin = [
                np.unique(np.quantile(X[:, j], kuantil_point)) for j in self.numerik_column
            ]
            x_bin = self._nomor_bin(X)
            jumlah_kategori = [len(edges) + 1 for edges in self.batas_bin]
        tambahanvalue_varians = self.varians_smoothing * X.var(axis=0).max()
        value_prior, value_biner, value_mean, value_varians, value_bin = [], [], [], [], []
        for class_value in self.classes:
            x_class = X[y == class_value]
            jumlahvalue_satu = x_class[:, self.biner_column].sum(axis=0)
            value_prior.append(len(x_class) / len(X))
            value_biner.append((jumlahvalue_satu + self.alpha) / (len(x_class) + 2 * self.alpha))
            if self.total_bin:
                value_bin.append(
                    [
                        (np.bincount(kode[y == class_value], minlength=k) + self.alpha)
                        / (len(x_class) + k * self.alpha)
                        for kode, k in zip(x_bin, jumlah_kategori)
                    ]
                )
            else:
                value_mean.append(x_class[:, self.numerik_column].mean(axis=0))
                value_varians.append(
                    x_class[:, self.numerik_column].var(axis=0) + tambahanvalue_varians
                )
        self.prior_probability = np.array(value_prior)
        self.biner_probability = np.array(value_biner)
        self.mean = np.array(value_mean)
        self.varians = np.array(value_varians)
        self.bin_probability = value_bin
        return self

    def _skor_kelas(self, X):
        X = np.asarray(X, dtype=float)
        X_biner = X[:, self.biner_column]
        X_numerik = X[:, self.numerik_column]
        x_bin = self._nomor_bin(X) if self.total_bin else []
        value_skorlog = []
        for i in range(len(self.classes)):
            biner_log = X_biner @ np.log(self.biner_probability[i]) + (1 - X_biner) @ np.log(
                1 - self.biner_probability[i]
            )
            if self.total_bin:
                numerik_log = sum(
                    np.log(probability[kode])
                    for probability, kode in zip(self.bin_probability[i], x_bin)
                )
            else:
                numerik_log = -0.5 * (
                    np.log(2 * np.pi * self.varians[i])
                    + (X_numerik - self.mean[i]) ** 2 / self.varians[i]
                ).sum(axis=1)
            value_skorlog.append(np.log(self.prior_probability[i]) + biner_log + numerik_log)
        return np.column_stack(value_skorlog)

    def predict_proba(self, X):
        skor = self._skor_kelas(X)
        skor = skor - skor.max(axis=1, keepdims=True)
        probability = np.exp(skor)
        return probability / probability.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self._skor_kelas(X), axis=1)]

    def save(self, lokasi_file):
        isi_file = {
            "alpha": self.alpha,
            "varians_smoothing": self.varians_smoothing,
            "total_bin": self.total_bin,
            "classes": self.classes.tolist(),
            "biner_column": self.biner_column.tolist(),
            "numerik_column": self.numerik_column.tolist(),
            "prior_probability": self.prior_probability.tolist(),
            "biner_probability": self.biner_probability.tolist(),
            "mean": self.mean.tolist(),
            "varians": self.varians.tolist(),
            "batas_bin": [edges.tolist() for edges in self.batas_bin],
            "bin_probability": [
                [probability.tolist() for probability in value_bin]
                for value_bin in self.bin_probability
            ],
        }
        Path(lokasi_file).parent.mkdir(parents=True, exist_ok=True)
        Path(lokasi_file).write_text(json.dumps(isi_file, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, lokasi_file):
        isi_file = json.loads(Path(lokasi_file).read_text(encoding="utf-8"))
        model = cls(isi_file["alpha"], isi_file["varians_smoothing"], isi_file["total_bin"])
        model.classes = np.array(isi_file["classes"])
        model.biner_column = np.array(isi_file["biner_column"], dtype=int)
        model.numerik_column = np.array(isi_file["numerik_column"], dtype=int)
        model.prior_probability = np.array(isi_file["prior_probability"])
        model.biner_probability = np.array(isi_file["biner_probability"])
        model.mean = np.array(isi_file["mean"])
        model.varians = np.array(isi_file["varians"])
        model.batas_bin = [np.array(edges) for edges in isi_file["batas_bin"]]
        model.bin_probability = [
            [np.array(probability) for probability in value_bin]
            for value_bin in isi_file["bin_probability"]
        ]
        return model
