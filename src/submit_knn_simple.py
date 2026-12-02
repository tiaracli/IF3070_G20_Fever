import hashlib
import os

import numpy as np
import pandas as pd

from models.knn import KNN

TRAIN_CSV = "data/train.csv"
TEST_CSV = "data/test.csv"
SAMPLE_CSV = "data/sample_submission.csv"
OUT_DIR = "output"


def skor_auc(y, skor):
    # AUC = peluang suatu data positif mendapat skor lebih tinggi daripada suatu data negatif. Kalo skornya sama (seri), dihitung setengah
    positif = skor[y == 1]
    negatif = skor[y == 0]
    lebih_tinggi = (positif[:, None] > negatif[None, :]).mean()
    seri = (positif[:, None] == negatif[None, :]).mean()
    return lebih_tinggi + 0.5 * seri


def buat_fold(y, jumlah_fold=5, seed=42):
    # untuk menentukan tiap baris masuk fold yg ke berapa (0 sampai jumlah_fold -1)
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(y), dtype=int)
    for kelas in np.unique(y):
        indeks = np.where(y == kelas)[0]
        rng.shuffle(indeks)
        fold[indeks] = np.arange(len(indeks)) % jumlah_fold
    return fold


class Praproses:

    def fit(self, X):
        # kolom yang sangat miring (skewness nya besar) akan di log
        self.kolom_log = []
        for j in range(X.shape[1]):
            v = X[:, j]
            v = v[~np.isnan(v)]
            if len(np.unique(v)) > 2 and v.std() > 0:
                skew = ((v - v.mean()) ** 3).mean() / v.std() ** 3
                if abs(skew) > 1:
                    self.kolom_log.append(j)

        Z = self._log(X)
        self.rata = np.nanmean(Z, axis=0)
        self.std = np.nanstd(Z, axis=0)
        self.std[self.std == 0] = 1  
        return self

    def _log(self, X):
        # log1p yang mempertahankan tanda, supaya nilainya -1 (penanda "tidak diketahui")
        # tetap berbeda dari 0
        Z = X.copy()
        bagian = Z[:, self.kolom_log]
        Z[:, self.kolom_log] = np.sign(bagian) * np.log1p(np.abs(bagian))
        return Z

    def transform(self, X):
        # log pada kolom yang miring kemudian di standardisasi. NaN dibiarkan, KNN(missing="partial")
        return (self._log(X) - self.rata) / self.std

    def save(self, path):
        np.savez(path, kolom_log=np.array(self.kolom_log, dtype=int), rata=self.rata, std=self.std)

    @classmethod
    def load(cls, path):
        if not str(path).endswith(".npz"):
            path = str(path) + ".npz"
        data = np.load(path)
        prep = cls()
        prep.kolom_log = list(data["kolom_log"])
        prep.rata = data["rata"]
        prep.std = data["std"]
        return prep


def buat_model():
    # Manhattan lebih baik dari Euclidean (hasil validasi silang)
    return KNN(k=21, metric="manhattan", weights="distance", missing="partial")


def validasi_silang(X, y, jumlah_fold=5):
    fold = buat_fold(y, jumlah_fold)
    prediksi = np.zeros(len(y))  
    daftar_auc = []
    for f in range(jumlah_fold):
        uji = fold == f
        latih = ~uji
        prep = Praproses().fit(X[latih])
        model = buat_model().fit(prep.transform(X[latih]), y[latih])
        proba = model.predict_proba(prep.transform(X[uji]))[:, 1]
        prediksi[uji] = proba
        daftar_auc.append(skor_auc(y[uji], proba))
        print(f"  fold {f + 1}: AUC = {daftar_auc[-1]:.4f}")
    return np.mean(daftar_auc), np.std(daftar_auc), prediksi, fold + 1


def main():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    fitur = [c for c in train.columns if c not in ("id", "target")]
    X = train[fitur].to_numpy(float)
    y = train["target"].to_numpy(int)
    X_test = test[fitur].to_numpy(float)
    print(f"data latih {X.shape}, data uji {X_test.shape}, proporsi phishing = {y.mean():.3f}")

    # validasi silang
    print("validasi silang 5-fold:")
    rata, std, prediksi, nomor_fold = validasi_silang(X, y)
    print(f"  rata-rata AUC = {rata:.4f} +- {std:.4f}")

    os.makedirs(os.path.join(OUT_DIR, "predictions"), exist_ok=True)
    validasi = pd.DataFrame({"id": train["id"], "fold": nomor_fold,
                             "target_asli": y, "proba_knn": prediksi})
    path_validasi = os.path.join(OUT_DIR, "predictions", "val_knn_oof.csv")
    validasi.to_csv(path_validasi, index=False, float_format="%.6f")
    print("prediksi validasi ditulis:", path_validasi)

    # prediksi untuk data uji
    prep = Praproses().fit(X)
    model = buat_model().fit(prep.transform(X), y)
    proba = model.predict_proba(prep.transform(X_test))[:, 1]  

    # format
    assert len(proba) == len(test)
    assert (proba >= 0).all() and (proba <= 1).all()
    submisi = pd.DataFrame({"id": test["id"], "target": proba})
    if os.path.exists(SAMPLE_CSV):
        contoh = pd.read_csv(SAMPLE_CSV)
        assert set(contoh["id"]) == set(submisi["id"]), "id tidak cocok dengan sample_submission"

    os.makedirs(os.path.join(OUT_DIR, "submissions"), exist_ok=True)
    path = os.path.join(OUT_DIR, "submissions", "submission_clf_knn.csv")
    submisi.to_csv(path, index=False, float_format="%.6f")   # 6 desimal supaya hash stabil

    # simpan, praproses
    os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
    path_model = os.path.join(OUT_DIR, "models", "knn_phishing")
    path_prep = os.path.join(OUT_DIR, "models", "praproses_phishing")
    model.save(path_model)
    prep.save(path_prep)
    model2 = KNN.load(path_model)
    prep2 = Praproses.load(path_prep)
    proba2 = model2.predict_proba(prep2.transform(X_test[:300]))[:, 1]
    assert np.array_equal(proba[:300], proba2), "hasil setelah dimuat ulang berbeda"
    print("simpan dan muat model + praproses: OK")

    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    print("\nsubmisi ditulis:", path)
    print(f"jumlah baris = {len(submisi)}, rata-rata proba = {proba.mean():.4f}")
    print("MD5 =", md5)


if __name__ == "__main__":
    main()
