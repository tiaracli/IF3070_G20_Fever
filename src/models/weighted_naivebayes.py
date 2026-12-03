import json
from pathlib import Path

import numpy as np

from .naive_bayes import NaiveBayes


class NaiveBayesWeighted(NaiveBayes):
    def __init__(
        self, alpha=1.0, varians_smoothing=1e-9, total_bin=50, learning_rate=1.0, total_iterasi=3000
    ):
        super().__init__(alpha, varians_smoothing, total_bin)
        self.learning_rate = learning_rate
        self.total_iterasi = total_iterasi
        self.fitur_weight = np.array([])

    def _log_per_column(self, X):
        X = np.asarray(X, dtype=float)
        x_bin = self._nomor_bin(X) if self.total_bin else []
        hasil = []
        for i in range(len(self.classes)):
            log_column = np.zeros(X.shape)
            X_biner = X[:, self.biner_column]
            log_column[:, self.biner_column] = X_biner * np.log(self.biner_probability[i]) + (
                1 - X_biner
            ) * np.log(1 - self.biner_probability[i])
            if self.total_bin:
                for k, j in enumerate(self.numerik_column):
                    log_column[:, j] = np.log(self.bin_probability[i][k][x_bin[k]])
            else:
                log_column[:, self.numerik_column] = -0.5 * (
                    np.log(2 * np.pi * self.varians[i])
                    + (X[:, self.numerik_column] - self.mean[i]) ** 2 / self.varians[i]
                )
            hasil.append(log_column)
        return np.array(hasil)

    def _probability_weight(self, log_column, bobot):
        score = np.log(self.prior_probability)[:, None] + log_column @ bobot
        score = score - score.max(axis=0)
        p = np.exp(score)
        return (p / p.sum(axis=0)).T

    def fit(self, X, y):
        super().fit(X, y)
        y = np.asarray(y)
        log_column = self._log_per_column(X)
        target = (y[:, None] == self.classes[None, :]).astype(float)
        bobot = np.ones(log_column.shape[2])
        for _ in range(self.total_iterasi):
            p = self._probability_weight(log_column, bobot)
            mean_log = np.einsum("nc,cnd->nd", p, log_column)
            selisih = (target - p) * p
            grad = -np.einsum("nc,cnd->d", selisih, log_column - mean_log[None]) / len(y)
            bobot = np.clip(bobot - self.learning_rate * grad, 0, 1)
        self.fitur_weight = bobot
        return self

    def predict_proba(self, X):
        return self._probability_weight(self._log_per_column(X), self.fitur_weight)

    def predict(self, X):
        return self.classes[np.argmax(self.predict_proba(X), axis=1)]

    def save(self, lokasi_file):
        super().save(lokasi_file)
        isi_file = json.loads(Path(lokasi_file).read_text(encoding="utf-8"))
        isi_file["learning_rate"] = self.learning_rate
        isi_file["total_iterasi"] = self.total_iterasi
        isi_file["fitur_weight"] = self.fitur_weight.tolist()
        Path(lokasi_file).write_text(json.dumps(isi_file, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, lokasi_file):
        model = super().load(lokasi_file)
        isi_file = json.loads(Path(lokasi_file).read_text(encoding="utf-8"))
        model.learning_rate = isi_file["learning_rate"]
        model.total_iterasi = isi_file["total_iterasi"]
        model.fitur_weight = np.array(isi_file["fitur_weight"])
        return model
