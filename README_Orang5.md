# Preprocessing Klasifikasi Phishing (Orang 5)

Isi folder ini mengikuti struktur repo kelompok, jadi bisa langsung disalin ke root repo `IF3070_G20_Fever`.

```
src/preprocessing/__init__.py
src/preprocessing/prep_klasifikasi.py   # modul pipeline (NumPy + pandas saja)
src/Prep_Klasifikasi_Orang5.ipynb       # EDA + pipeline, sudah dijalankan dengan output
output/preprocessing/*.json             # pipeline yang sudah di-fit (train split & full train)
output/figures/clf_*.png                # gambar untuk laporan
```

Data diletakkan di `data/train.csv` dan `data/test.csv` (atau set env `PHISHING_DATA_DIR`).

## Cara pakai (Orang 1, 2, 3)

```python
import sys; sys.path.insert(0, 'src')          # dari root repo
from preprocessing.prep_klasifikasi import (
    load_data, stratified_split, split_xy, PhishingPreprocessor)

train_df, test_df = load_data('data')
train_set, val_set = stratified_split(train_df, val_size=0.2, seed=42)
X_tr, y_tr = split_xy(train_set)
X_val, y_val = split_xy(val_set)

# KNN / Logistic Regression / Naive Bayes
prep = PhishingPreprocessor(mode='scaled').fit(X_tr)     # fit di train saja
A_tr  = prep.transform(X_tr, as_numpy=True)
A_val = prep.transform(X_val, as_numpy=True)

# DTL (NaN tetap ada -> ditangani missing_left di Node)
prep_t = PhishingPreprocessor(mode='tree').fit(X_tr)
T_tr  = prep_t.transform(X_tr).to_numpy()

prep.save('output/preprocessing/prep_scaled.json')
prep = PhishingPreprocessor.load('output/preprocessing/prep_scaled.json')
```

Untuk submisi Kaggle: `fit` ulang di seluruh `train.csv`, lalu `transform` `test.csv`.

## Keputusan preprocessing (untuk laporan)

| Langkah | Keputusan | Alasan |
|---|---|---|
| Split | 80/20 berstrata, seed 42, sebelum preprocessing | Validasi tetap unseen; proporsi kelas sama |
| Sentinel | `-1` di `usia_domain`, `durasi_registrasi_domain` → NaN | -1 berarti WHOIS tidak diketahui, bukan umur negatif |
| Data error | Rasio di-clip ke [0,1], persen ke [0,100], `peringkat_halaman` ke [0,10] | 143 rasio > 1 dan 90 PageRank = 11 mustahil secara definisi |
| Duplikat | Tidak ada | Dicek baris, fitur, dan id |
| Seleksi | Buang `id`, `jumlah_koma`, `jumlah_dolar` | Dua kolom terakhir 0 di > 99,9% baris latih |
| Missing | Imputasi median latih (mode scaled); NaN dibiarkan (mode tree) | Fitur miring, median tahan outlier; DTL punya `missing_left` |
| Indikator | `usia_domain__missing`, `jumlah_css_eksternal__missing` (missing ≥ 10%) | `usia_domain` hilang lebih sering phishing (0,55 vs 0,49); indikator untuk semua kolom NaN menurunkan AUC KNN |
| Transformasi | log1p untuk 40 fitur non-biner, ≥ 0, \|skew\| > 1 | AUC val KNN 0,970 → 0,973, LogReg 0,979 → 0,981 |
| Outlier | Winsorizing kuantil 0,5%–99,5% latih | Netral di validasi, pengaman untuk nilai test ekstrem dan gradient descent |
| Scaling | z-score (mean/std latih) | Wajib KNN: tanpa scaling AUC 0,973 → 0,889 |
| Encoding | Tidak perlu | Semua fitur sudah numerik/biner |
| PCA | Opsional, default mati | 81 → 63 dimensi tidak menaikkan AUC; NB turun 0,91 → 0,84 |
| Imbalance | Tidak ditangani | 50,2% vs 49,8% |
| Shift | Adversarial validation AUC 0,48 | Train dan test tidak bisa dibedakan |

Leakage dicek otomatis di notebook: statistik sama dengan perhitungan manual di X_train, `transform` tidak mengubah state, hasil per baris tidak bergantung batch, id train/val terpisah, dan hasil `save`/`load` identik.
