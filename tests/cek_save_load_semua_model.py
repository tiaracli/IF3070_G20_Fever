# Mengecek save/load semua model tim dengan:
# fit -> prediksi -> save -> load -> prediksi lagi -> hasilnya harus sama persis.

import importlib
import os
import shutil
import sys
import tempfile

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split


RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.append(os.path.join(RAIZ, "src"))
sys.path.append(os.path.join(RAIZ, "src", "models"))

# formatnya (nama tampil, nama file tanpa .py di src/models, nama class, jenis, pengaturan constructor)
DAFTAR_MODEL = [
    ("KNN", "knn", "KNN", "klasifikasi", {"k": 5, "weights": "distance"}),
    ("Decision Tree", "dtl", "DecisionTree", "klasifikasi", {}),         # nanti di update 
    ("Naive Bayes", "naive_bayes", "NaiveBayes", "klasifikasi", {}),     # nanti di update 
    ("Linear Regression", "linreg", "LinearRegression", "regresi", {}),  # nanti di update 
]


def siapkan_data(jenis):
    # data breast cancer-> bagi latih/uji, lalu standardisasi pake rata-rata dan std data latih
    if jenis == "klasifikasi":
        X, y = load_breast_cancer(return_X_y=True)
        X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    else:
        X, y = load_diabetes(return_X_y=True)
        X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42)
    rata = X_latih.mean(axis=0)
    std = X_latih.std(axis=0)
    return (X_latih - rata) / std, (X_uji - rata) / std, y_latih, y_uji


def cek_satu_model(nama, nama_file, nama_class, jenis, pengaturan):
    try:
        modul = importlib.import_module(nama_file)
        kelas = getattr(modul, nama_class)
    except (ImportError, AttributeError) as e:
        print(f"LEWATI  {nama}: belum bisa di-import ({e})")
        return "LEWATI"

    X_latih, X_uji, y_latih, _ = siapkan_data(jenis)
    model = kelas(**pengaturan)
    model.fit(X_latih, y_latih)    

    folder = tempfile.mkdtemp()
    try:
        path = os.path.join(folder, "model_uji")
        model.save(path)
        model2 = kelas.load(path)

        # klasifikasi: membandingkan predict_proba dan predict. regresi: predict aja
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
