# Mengecek save/load semua model tim dengan alur:
#   fit -> prediksi -> save -> load -> prediksi lagi -> hasilnya harus sama persis.

import importlib
import os
import shutil
import sys
import tempfile

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.append(RAIZ)                          
sys.path.append(os.path.join(RAIZ, "src"))     


def ambil(nama_modul, nama_isi):
    return getattr(importlib.import_module(nama_modul), nama_isi)


# Tiap model: (nama, jenis, fungsi buat, fungsi simpan, fungsi muat, akhiran file)

def buat_knn():
    return ambil("models.knn", "KNN")(k=5, weights="distance")

def buat_naive_bayes():
    return ambil("models.naive_bayes", "NaiveBayes")()

def buat_dtl():
    return ambil("src.dtl", "DecisionTreeScratch")(max_depth=5)

def buat_linreg():
    return ambil("models.linreg", "LinearRegression")()

def simpan_biasa(model, path):
    model.save(path)

def muat_dari(modul, nama_class):
    def muat(path):
        return ambil(modul, nama_class).load(path)
    return muat

def simpan_dtl(model, path):
    ambil("src.dtl_tools.tree_io", "save_model")(model, path)

def muat_dtl(path):
    return ambil("src.dtl_tools.tree_io", "load_model")(path)[0]


DAFTAR_MODEL = [
    ("KNN",               "klasifikasi", buat_knn,         simpan_biasa, muat_dari("models.knn", "KNN"),                       ".npz"),
    ("Decision Tree",     "klasifikasi", buat_dtl,         simpan_dtl,   muat_dtl,                                             ".json"),
    ("Naive Bayes",       "klasifikasi", buat_naive_bayes, simpan_biasa, muat_dari("models.naive_bayes", "NaiveBayes"),        ".json"),
    ("Linear Regression", "regresi",     buat_linreg,      simpan_biasa, muat_dari("models.linreg", "LinearRegression"),       ".npz"),
]


def siapkan_data(jenis):
    if jenis == "klasifikasi":
        X, y = load_breast_cancer(return_X_y=True)
        X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    else:
        X, y = load_diabetes(return_X_y=True)
        X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42)
    rata = X_latih.mean(axis=0)
    std = X_latih.std(axis=0)
    return (X_latih - rata) / std, (X_uji - rata) / std, y_latih, y_uji


def cek_satu_model(nama, jenis, buat, simpan, muat, akhiran):
    try:
        model = buat()
    except (ImportError, AttributeError) as e:
        print(f"LEWATI  {nama}: belum bisa di-import ({e})")
        return "LEWATI"

    X_latih, X_uji, y_latih, _ = siapkan_data(jenis)
    model.fit(X_latih, y_latih)

    folder = tempfile.mkdtemp()
    try:
        path = os.path.join(folder, "model_uji" + akhiran)
        simpan(model, path)
        model2 = muat(path)

        # klasifikasi: bandingkan predict dan predict_proba. regresi: predict saja
        pembanding = [("predict", model.predict(X_uji), model2.predict(X_uji))]
        if jenis == "klasifikasi":
            pembanding.append(("predict_proba", model.predict_proba(X_uji), model2.predict_proba(X_uji)))

        hasil = "LOLOS"
        for nama_fungsi, sebelum, sesudah in pembanding:
            if not np.array_equal(sebelum, sesudah):
                selisih = np.abs(np.asarray(sebelum, dtype=float) - np.asarray(sesudah, dtype=float)).max()
                print(f"GAGAL   {nama}: {nama_fungsi} berbeda setelah dimuat (selisih terbesar {selisih:.3g})")
                hasil = "GAGAL"
        if hasil == "LOLOS":
            print(f"LOLOS   {nama}: prediksi identik sebelum dan sesudah save/load")
        return hasil
    except Exception as e:
        print(f"GAGAL   {nama}: error saat save/load ({type(e).__name__}: {e})")
        return "GAGAL"
    finally:
        shutil.rmtree(folder)


if __name__ == "__main__":
    hasil = [cek_satu_model(*m) for m in DAFTAR_MODEL]
    print(f"\nlolos={hasil.count('LOLOS')} gagal={hasil.count('GAGAL')} dilewati={hasil.count('LEWATI')}")
    if "GAGAL" in hasil:
        sys.exit(1)
