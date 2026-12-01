import argparse
import datetime
import hashlib
import os
import time

import numpy as np
import pandas as pd

from models.knn import KNN


K = 21
METRIC = "manhattan"
WEIGHTS = "distance"


def roc_auc(y, skor):
    """
    ROC AUC = peluang sebuah data positif mendapat skor lebih tinggi daripada
    sebuah data negatif. Kalau skornya sama (seri), dihitung setengah.
    """
    y = np.asarray(y)
    skor = np.asarray(skor, dtype=float)
    positif = skor[y == 1]
    negatif = skor[y == 0]
    lebih_tinggi = (positif[:, None] > negatif[None, :]).mean()
    seri = (positif[:, None] == negatif[None, :]).mean()
    return lebih_tinggi + 0.5 * seri


def stratified_folds(y, n_splits, seed):
    """indeks validasi per fold, proporsi kelas dijaga"""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for kelas in np.unique(y):
        idx = np.where(y == kelas)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_splits
    return [np.where(fold == f)[0] for f in range(n_splits)]


def signed_log(x):
    """log1p yang tetap bisa dipakai untuk nilai -1 (penanda 'tidak diketahui'), tanda dipertahankan"""
    return np.sign(x) * np.log1p(np.abs(x))


class SimplePrep:
    def fit(self, X):
        self.log_cols = np.zeros(X.shape[1], dtype=bool)
        for j in range(X.shape[1]):
            v = X[:, j][~np.isnan(X[:, j])]
            if len(np.unique(v)) > 2 and v.std() > 0:
                skew = ((v - v.mean()) ** 3).mean() / v.std() ** 3
                self.log_cols[j] = abs(skew) > 1.0
        Z = self._log(X)
        self.mu = np.nanmean(Z, axis=0)
        self.sd = np.nanstd(Z, axis=0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _log(self, X):
        Z = np.array(X, dtype=float)
        Z[:, self.log_cols] = signed_log(Z[:, self.log_cols])
        return Z

    def transform(self, X):
        return (self._log(X) - self.mu) / self.sd

    def save(self, path):
        np.savez(path, log_cols=self.log_cols, mu=self.mu, sd=self.sd)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        p = cls()
        p.log_cols, p.mu, p.sd = d["log_cols"], d["mu"], d["sd"]
        return p


def buat_model():
    return KNN(k=K, metric=METRIC, weights=WEIGHTS, missing="partial")


# validasi 

def cross_validate(X, y, n_splits=5, seed=42):
    """
    Mengembalikan rata-rata AUC, simpangan baku, dan prediksi tiap baris latih.
    Tiap baris diprediksi oleh model yang TIDAK pernah melihat baris itu
    (out-of-fold), jadi aman dipakai untuk tabel metrik dan kurva ROC.
    """
    folds = stratified_folds(y, n_splits, seed)
    hasil = []
    oof = np.zeros(len(y))
    nomor_fold = np.zeros(len(y), dtype=int)
    for f, vai in enumerate(folds):
        tri = np.setdiff1d(np.arange(len(y)), vai)
        prep = SimplePrep().fit(X[tri])
        model = buat_model().fit(prep.transform(X[tri]), y[tri])
        proba = model.predict_proba(prep.transform(X[vai]))[:, 1]
        oof[vai] = proba
        nomor_fold[vai] = f + 1
        auc = roc_auc(y[vai], proba)
        hasil.append(auc)
        print(f"  fold {f + 1}: AUC = {auc:.4f}")
    return float(np.mean(hasil)), float(np.std(hasil)), oof, nomor_fold


#  main 

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--sample", default="data/sample_submission.csv")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--no-cv", action="store_true", help="lewati validasi silang")
    args = ap.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    fitur = [c for c in train.columns if c not in ("id", "target")]
    if list(test.columns) != ["id"] + fitur:
        raise SystemExit("kolom test.csv tidak sama dengan train.csv (di luar id dan target)")

    X, y = train[fitur].to_numpy(float), train["target"].to_numpy(int)
    X_test = test[fitur].to_numpy(float)
    print(f"train {X.shape}, test {X_test.shape}, proporsi phishing di train = {y.mean():.3f}")
    print(f"model: KNN(k={K}, metric={METRIC}, weights={WEIGHTS}, missing='partial')")

    if not args.no_cv:
        t = time.time()
        print("validasi silang 5-fold:")
        m, s, oof, nomor_fold = cross_validate(X, y)
        print(f"  rata-rata AUC = {m:.4f} +- {s:.4f}  ({time.time() - t:.0f} detik)")


        os.makedirs(os.path.join(args.out_dir, "predictions"), exist_ok=True)
        path_val = os.path.join(args.out_dir, "predictions", "val_knn_oof.csv")
        val = pd.DataFrame({"id": train["id"], "fold": nomor_fold, "target_asli": y, "proba_knn": oof})
        val.to_csv(path_val, index=False, float_format="%.6f")
        print(f"prediksi validasi ditulis: {path_val}")


    prep = SimplePrep().fit(X)
    model = buat_model().fit(prep.transform(X), y)
    proba = model.predict_proba(prep.transform(X_test))[:, 1]   


    assert len(proba) == len(test) and np.isfinite(proba).all()
    assert (proba >= 0).all() and (proba <= 1).all()
    assert test["id"].is_unique
    sub = pd.DataFrame({"id": test["id"], "target": proba})
    if os.path.exists(args.sample):
        contoh = pd.read_csv(args.sample)
        assert list(contoh.columns) == ["id", "target"], "kolom sample_submission tidak sesuai"
        assert set(contoh["id"]) == set(sub["id"]) and len(contoh) == len(sub), "id submisi tidak cocok dengan sample"

    os.makedirs(os.path.join(args.out_dir, "submissions"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "models"), exist_ok=True)
    tgl = datetime.date.today().strftime("%Y%m%d")
    path = os.path.join(args.out_dir, "submissions", f"submission_clf_knn_{tgl}.csv")
    sub.to_csv(path, index=False, float_format="%.6f")  


    model.save(os.path.join(args.out_dir, "models", "knn_phishing"))
    prep.save(os.path.join(args.out_dir, "models", "prep_phishing.npz"))
    m2 = KNN.load(os.path.join(args.out_dir, "models", "knn_phishing"))
    p2 = SimplePrep.load(os.path.join(args.out_dir, "models", "prep_phishing.npz"))
    assert np.array_equal(m2.predict_proba(p2.transform(X_test))[:, 1], proba), "hasil load tidak identik"

    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    print(f"\nsubmisi ditulis: {path}")
    print(f"baris = {len(sub)}, proba min/maks = {proba.min():.4f}/{proba.max():.4f}, rata-rata = {proba.mean():.4f}")
    print(f"MD5 = {md5}")
    print("save/load model: OK (prediksi identik)")


if __name__ == "__main__":
    main()
