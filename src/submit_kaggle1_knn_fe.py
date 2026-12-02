"""Submisi Kaggle 1 (klasifikasi phishing): KNN from scratch + fitur turunan.

Pipeline (semua statistik di-fit di data latih saja):
    clean()                         sentinel -1 WHOIS -> NaN, clip rentang valid  (preprocessing/prep_klasifikasi.py)
    PhishingFeatureBuilder(groups)  fitur turunan rekomendasi                      (preprocessing/feature_engineering.py)
    SimplePrep                      log untuk kolom miring + z-score, NaN dibiarkan (submit_knn_simple.py, PR #3)
    KNN(k, manhattan, distance^p, missing="partial")                               (models/knn.py, PR #3 + parameter p)

Tuning skor (Orang5_final/tuning_skor): default sekarang k=51, p=8 (bobot 1/jarak^8).
Dipilih lewat CV berstrata 5-fold x 3 seed (42, 43, 44), lihat cv_kandidat.csv.
Argumen --k 21 --p 1 mengembalikan konfigurasi submisi lama (skor publik 0,98733).

Dijalankan dari folder src/:
    python submit_kaggle1_knn_fe.py --train ../data/train.csv --test ../data/test.csv \
        --sample ../data/sample_submission.csv --out-dir ../output

Reproducible: tidak ada langkah acak selain pembagian fold CV (seed tetap, --seed).
KNN dan fitur turunan deterministik, CSV ditulis dengan float_format tetap, lalu
MD5 file dicetak dan disimpan di <out-dir>/submissions/<nama>.json. Menjalankan ulang
dengan data dan argumen yang sama harus memberi MD5 yang sama.
"""
import argparse
import hashlib
import json
import os
import platform
import time

import numpy as np
import pandas as pd

from models.knn import KNN
from preprocessing.feature_engineering import PhishingFeatureBuilder, binary_auc
from preprocessing.prep_klasifikasi import ID_COL, TARGET_COL, clean, load_data, split_xy
from submit_knn_simple import SimplePrep, stratified_folds

# Fitur turunan rekomendasi (FE_Kaggle1_Orang5.ipynb). "missing" tidak dipakai karena netral.
REC_GROUPS = ["ratio", "flag_count", "binning", "interaction"]
KNN_PARAMS = dict(k=51, metric="manhattan", weights="distance", missing="partial", p=8.0)
FLOAT_FORMAT = "%.6f"


class KNNFeaturePipeline:
    """clean -> fitur turunan -> SimplePrep -> KNN, dengan fit/predict_proba/save/load."""

    def __init__(self, groups=REC_GROUPS, **knn_params):
        self.groups = list(groups)
        self.knn_params = dict(KNN_PARAMS, **knn_params)

    def _features(self, X):
        Xc = clean(X)
        if self.fe_ is not None:
            Xc = self.fe_.transform(Xc)
        return Xc.to_numpy(dtype=float)

    def fit(self, X, y):
        Xc = clean(X)
        self.fe_ = PhishingFeatureBuilder(self.groups).fit(Xc, y) if self.groups else None
        Z = self._features(X)
        self.prep_ = SimplePrep().fit(Z)
        self.model_ = KNN(**self.knn_params).fit(self.prep_.transform(Z), y)
        return self

    def predict_proba(self, X):
        """Probabilitas kelas phishing (target=1)."""
        proba = self.model_.predict_proba(self.prep_.transform(self._features(X)))
        return proba[:, list(self.model_.classes_).index(1)]

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "pipeline.json"), "w") as f:
            json.dump({"groups": self.groups, "knn_params": self.knn_params,
                       "fe": self.fe_.to_dict() if self.fe_ is not None else None}, f)
        self.prep_.save(os.path.join(folder, "prep.npz"))
        self.model_.save(os.path.join(folder, "knn"))

    @classmethod
    def load(cls, folder):
        with open(os.path.join(folder, "pipeline.json")) as f:
            d = json.load(f)
        obj = cls(d["groups"], **d["knn_params"])
        obj.fe_ = PhishingFeatureBuilder.from_dict(d["fe"]) if d["fe"] else None
        obj.prep_ = SimplePrep.load(os.path.join(folder, "prep.npz"))
        obj.model_ = KNN.load(os.path.join(folder, "knn"))
        return obj


def cross_validate(X, y, groups, n_splits, seed, knn_params):
    """CV berstrata; semua langkah di-fit ulang di fold latih."""
    aucs = []
    for f, va in enumerate(stratified_folds(y, n_splits, seed)):
        tr = np.setdiff1d(np.arange(len(y)), va)
        pipe = KNNFeaturePipeline(groups, **knn_params).fit(X.iloc[tr], y[tr])
        aucs.append(binary_auc(y[va], pipe.predict_proba(X.iloc[va])))
        print(f"  fold {f + 1}: AUC = {aucs[-1]:.4f}", flush=True)
    return aucs


def md5sum(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default="../data/train.csv")
    ap.add_argument("--test", default="../data/test.csv")
    ap.add_argument("--sample", default="../data/sample_submission.csv")
    ap.add_argument("--out-dir", default="../output")
    ap.add_argument("--name", default="submission_clf_knn_fe")
    ap.add_argument("--groups", default=",".join(REC_GROUPS),
                    help="kelompok fitur turunan dipisah koma; kosong = tanpa fitur turunan")
    ap.add_argument("--seed", type=int, default=42, help="seed pembagian fold CV")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-cv", action="store_true", help="lewati validasi silang")
    ap.add_argument("--k", type=int, default=KNN_PARAMS["k"], help="jumlah tetangga")
    ap.add_argument("--p", type=float, default=KNN_PARAMS["p"], help="pangkat bobot jarak (1/jarak^p)")
    args = ap.parse_args()
    knn_params = dict(KNN_PARAMS, k=args.k, p=args.p)
    groups = [g for g in args.groups.split(",") if g]

    train = pd.read_csv(args.train, dtype={ID_COL: str})
    test = pd.read_csv(args.test, dtype={ID_COL: str})
    X, y = split_xy(train)
    X_test, _ = split_xy(test)
    if list(X_test.columns) != list(X.columns):
        raise SystemExit("kolom test.csv tidak sama dengan train.csv")
    print(f"train {X.shape}, test {X_test.shape}, seed={args.seed}")
    print(f"fitur turunan: {groups or 'tidak ada'}; KNN: {knn_params}")

    cv = None
    if not args.no_cv:
        t = time.time()
        print(f"validasi silang {args.folds}-fold berstrata:")
        aucs = cross_validate(X, y, groups, args.folds, args.seed, knn_params)
        cv = {"mean": float(np.mean(aucs)), "std": float(np.std(aucs)), "folds": [float(a) for a in aucs]}
        print(f"  rata-rata AUC = {cv['mean']:.4f} +- {cv['std']:.4f} ({time.time() - t:.0f} detik)")

    # Model final: fit di seluruh train.csv, prediksi test.csv
    pipe = KNNFeaturePipeline(groups, **knn_params).fit(X, y)
    proba = pipe.predict_proba(X_test)
    assert len(proba) == len(test) and np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all() and test[ID_COL].is_unique
    sub = pd.DataFrame({ID_COL: test[ID_COL], TARGET_COL: proba})
    if os.path.exists(args.sample):
        sample = pd.read_csv(args.sample, dtype={ID_COL: str})
        assert list(sample.columns) == [ID_COL, TARGET_COL], "kolom sample_submission tidak sesuai"
        assert set(sample[ID_COL]) == set(sub[ID_COL]) and len(sample) == len(sub), "id tidak cocok"
        sub = sub.set_index(ID_COL).loc[sample[ID_COL]].reset_index()   # urutan id sama dengan sample

    sub_dir = os.path.join(args.out_dir, "submissions")
    os.makedirs(sub_dir, exist_ok=True)
    path = os.path.join(sub_dir, f"{args.name}.csv")
    sub.to_csv(path, index=False, float_format=FLOAT_FORMAT)

    # Save/load: prediksi dari model yang dimuat ulang harus identik
    model_dir = os.path.join(args.out_dir, "models", args.name)
    pipe.save(model_dir)
    again = KNNFeaturePipeline.load(model_dir).predict_proba(X_test)
    assert np.array_equal(again, pipe.predict_proba(X_test)), "hasil load tidak identik"

    md5 = md5sum(path)
    meta = {"file": os.path.basename(path), "md5": md5, "rows": len(sub), "seed": args.seed,
            "groups": groups, "knn": knn_params, "cv_auc": cv,
            "train_md5": md5sum(args.train), "test_md5": md5sum(args.test),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    with open(os.path.join(sub_dir, f"{args.name}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nsubmisi ditulis: {path}")
    print(f"baris = {len(sub)}, proba min/maks/rata-rata = {proba.min():.4f}/{proba.max():.4f}/{proba.mean():.4f}")
    print(f"MD5 = {md5}")
    print("save/load model: OK (prediksi identik)")


if __name__ == "__main__":
    main()
