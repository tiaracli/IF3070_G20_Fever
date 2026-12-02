# Bonus 5 optimasi KNN dengan pembobotan fitur (feature weighting)
#
# di KNN biasa semua fitur dianggap sama penting, pdhl sebagian fitur lebih berhubungan dgn target
# Tiap fitur diberi bobot dari |korelasi| nya dengan target, bobot = (|r| / |r| terbesar) ** pangkat
# Bobot dipakai pada jarak (parameter bobot_fitur di knn.py), dihitung hanya dari data latih
#
# Referensi:
# 1. Wettschereck, Aha, Mohri (1997). A review and empirical evaluation of feature weighting methods for a class of lazy learning algorithms. 
#    Artificial Intelligence Review 11(1-5):273-314. doi:10.1023/A:1006593614256
# 2. Kononenko (1994). Estimating attributes: analysis and extensions of RELIEF.
#    ECML-94, LNCS 784, hlm. 171-182. doi:10.1007/3-540-57868-4_57

import hashlib
import os

import numpy as np
import pandas as pd

from models.knn import KNN
from submit_knn_simple import (TRAIN_CSV, TEST_CSV, SAMPLE_CSV, OUT_DIR, Praproses, buat_fold, skor_auc)

PANGKAT = 0.5       # dari validasi silang: 0, 0.5, 1.0


def hitung_bobot(Z, y, pangkat=PANGKAT):
    # korelasi tiap fitur dgn target
    r = np.zeros(Z.shape[1])
    for j in range(Z.shape[1]):
        ada = ~np.isnan(Z[:, j])
        if ada.sum() > 2 and Z[ada, j].std() > 0:
            r[j] = abs(np.corrcoef(Z[ada, j], y[ada])[0, 1])
    return (r / r.max()) ** pangkat


def buat_model(bobot):
    return KNN(k=21, metric="manhattan", weights="distance", missing="partial", bobot_fitur=bobot)


def main():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    fitur = [c for c in train.columns if c not in ("id", "target")]
    X = train[fitur].to_numpy(float)
    y = train["target"].to_numpy(int)
    X_test = test[fitur].to_numpy(float)

    # validasi silang 5-fold 
    fold = buat_fold(y, 5)
    prediksi = np.zeros(len(y))
    for f in range(5):
        uji = fold == f
        latih = ~uji
        prep = Praproses().fit(X[latih])
        Zl = prep.transform(X[latih])
        model = buat_model(hitung_bobot(Zl, y[latih])).fit(Zl, y[latih])
        prediksi[uji] = model.predict_proba(prep.transform(X[uji]))[:, 1]
        print(f"  fold {f + 1}: AUC = {skor_auc(y[uji], prediksi[uji]):.4f}")
    daftar = [skor_auc(y[fold == f], prediksi[fold == f]) for f in range(5)]
    print(f"rata-rata AUC = {np.mean(daftar):.4f} +- {np.std(daftar):.4f}  (baseline tanpa bobot: 0.9854)")

    os.makedirs(os.path.join(OUT_DIR, "predictions"), exist_ok=True)
    pd.DataFrame({"id": train["id"], "fold": fold + 1, "target_asli": y, "proba_knn_bobot": prediksi}
                 ).to_csv(os.path.join(OUT_DIR, "predictions", "val_knn_bobot_oof.csv"),
                          index=False, float_format="%.6f")

    # prediksi data uji
    prep = Praproses().fit(X)
    Z = prep.transform(X)
    bobot = hitung_bobot(Z, y)
    model = buat_model(bobot).fit(Z, y)
    proba = model.predict_proba(prep.transform(X_test))[:, 1]

    submisi = pd.DataFrame({"id": test["id"], "target": proba})
    assert len(proba) == len(test) and (proba >= 0).all() and (proba <= 1).all()
    if os.path.exists(SAMPLE_CSV):
        assert set(pd.read_csv(SAMPLE_CSV)["id"]) == set(submisi["id"])
    os.makedirs(os.path.join(OUT_DIR, "submissions"), exist_ok=True)
    path = os.path.join(OUT_DIR, "submissions", "submission_clf_knn_bobot.csv")
    submisi.to_csv(path, index=False, float_format="%.6f")

    # simpan, cek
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
