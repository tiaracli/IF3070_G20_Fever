# Bonus 5 optimasi KNN dengan pembobotan fitur (feature weighting)
#
# Di KNN biasa semua fitur dianggap sama penting, padahal sebagian fitur lebih berhubungan dengan target
# Tiap fitur diberi bobot dari |korelasi|-nya dengan target: bobot = (|r| / |r| terbesar) ** pangkat
# Bobot dipakai pada jarak (parameter bobot_fitur di models/knn.py) dan dihitung hanya dari data latih.
#
# Referensi:
# 1. Wettschereck, Aha, Mohri (1997). A review and empirical evaluation of feature weighting methods for a class of lazy learning algorithms. 
#    Artificial Intelligence Review 11(1-5):273-314. doi:10.1023/A:1006593614256
# 2. Kononenko (1994). Estimating attributes: analysis and extensions of RELIEF.
#    ECML-94, LNCS 784, hlm. 171-182. doi:10.1007/3-540-57868-4_57

import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.knn import KNN
from submit_knn_simple import SimplePrep, stratified_folds, roc_auc

TRAIN_CSV = "data/train.csv"
TEST_CSV = "data/test.csv"
SAMPLE_CSV = "data/sample_submission.csv"
OUT_DIR = "output"

PANGKAT_BOBOT = 0.5   # dipilih dari validasi silang: 0, 0.5, 1.0
K_AKHIR = 51     
P_AKHIR = 8.0


def hitung_bobot(Z, y, pangkat=PANGKAT_BOBOT):
    r = np.zeros(Z.shape[1])
    for j in range(Z.shape[1]):
        ada = ~np.isnan(Z[:, j])
        if ada.sum() > 2 and Z[ada, j].std() > 0:
            r[j] = abs(np.corrcoef(Z[ada, j], y[ada])[0, 1])
    return (r / r.max()) ** pangkat


def buat_model(k, p, bobot):
    return KNN(k=k, metric="manhattan", weights="distance", missing="partial", p=p, bobot_fitur=bobot)


def validasi_silang(X, y, k, p, pakai_bobot, n_splits=5, seed=42):
    # mengembalikan rata-rata AUC, simpangan baku, dan prediksi out-of-fold
    oof = np.zeros(len(y))
    daftar = []
    for vai in stratified_folds(y, n_splits, seed):
        tri = np.setdiff1d(np.arange(len(y)), vai)
        prep = SimplePrep().fit(X[tri])
        Zl = prep.transform(X[tri])
        bobot = hitung_bobot(Zl, y[tri]) if pakai_bobot else None
        model = buat_model(k, p, bobot).fit(Zl, y[tri])
        oof[vai] = model.predict_proba(prep.transform(X[vai]))[:, 1]
        daftar.append(roc_auc(y[vai], oof[vai]))
    return float(np.mean(daftar)), float(np.std(daftar)), oof


def main():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    fitur = [c for c in train.columns if c not in ("id", "target")]
    X = train[fitur].to_numpy(float)
    y = train["target"].to_numpy(int)
    X_test = test[fitur].to_numpy(float)

    # tabel perbandingan tanpa bobot dan dengan bobot fitur, di dua pengaturan (k, p)
    print("validasi silang 5-fold (AUC):")
    for k, p in [(21, 1.0), (K_AKHIR, P_AKHIR)]:
        for pakai_bobot in (False, True):
            rata, std, _ = validasi_silang(X, y, k, p, pakai_bobot)
            nama = "dengan bobot fitur" if pakai_bobot else "tanpa bobot fitur "
            print(f"  k={k:<3} p={p:<3} {nama}: {rata:.4f} +- {std:.4f}")

    # model akhir bonus
    rata, std, oof = validasi_silang(X, y, K_AKHIR, P_AKHIR, True)
    print(f"model akhir bonus: k={K_AKHIR}, p={P_AKHIR}, bobot fitur -> AUC {rata:.4f} +- {std:.4f}")

    os.makedirs(os.path.join(OUT_DIR, "predictions"), exist_ok=True)
    fold = np.zeros(len(y), dtype=int)
    for f, vai in enumerate(stratified_folds(y, 5, 42)):
        fold[vai] = f + 1
    pd.DataFrame({"id": train["id"], "fold": fold, "target_asli": y, "proba_knn_bobot": oof}).to_csv(
        os.path.join(OUT_DIR, "predictions", "val_knn_bobot_oof.csv"), index=False, float_format="%.6f")

    # prediksi data uji
    prep = SimplePrep().fit(X)
    Z = prep.transform(X)
    model = buat_model(K_AKHIR, P_AKHIR, hitung_bobot(Z, y)).fit(Z, y)
    proba = model.predict_proba(prep.transform(X_test))[:, 1]

    assert len(proba) == len(test) and np.isfinite(proba).all()
    assert (proba >= 0).all() and (proba <= 1).all()
    sub = pd.DataFrame({"id": test["id"], "target": proba})
    if os.path.exists(SAMPLE_CSV):
        assert set(pd.read_csv(SAMPLE_CSV)["id"]) == set(sub["id"])
    os.makedirs(os.path.join(OUT_DIR, "submissions"), exist_ok=True)
    path = os.path.join(OUT_DIR, "submissions", "submission_clf_knn_bobot.csv")
    sub.to_csv(path, index=False, float_format="%.6f")

    # simpan
    os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
    path_model = os.path.join(OUT_DIR, "models", "knn_phishing_bobot")
    model.save(path_model)
    model2 = KNN.load(path_model)
    assert np.array_equal(proba[:300], model2.predict_proba(prep.transform(X_test[:300]))[:, 1])
    print("simpan dan muat model berbobot: OK")

    with open(path, "rb") as f:
        print("submisi ditulis:", path, "\nMD5 =", hashlib.md5(f.read()).hexdigest())


if __name__ == "__main__":
    main()
