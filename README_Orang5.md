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

## Feature engineering Kaggle 1

`src/FE_Kaggle1_Orang5.ipynb` (sudah dijalankan) dan modul `src/preprocessing/feature_engineering.py`. Fitur turunan dinyalakan lewat parameter baru `PhishingPreprocessor`; default mati, jadi hasil lama identik (dicek di notebook).

```python
prep = PhishingPreprocessor(mode="scaled",
                            feature_groups=["ratio", "flag_count", "binning", "interaction"])
prep.fit(X_train, y_train)          # y wajib (arah flag dihitung dari train)
# opsional khusus KNN: select_top_k=100
```

Protokol: repeated stratified 5-fold × 3, seed 42, hanya train; semua statistik (bin, arah flag, median, scaling, skor seleksi) di-fit di fold latih. "Naik konsisten" = rata-rata naik dan naik di ≥ 13/15 fold. Baseline AUC CV: KNN 0,9745, LogReg 0,9822.

| Fitur | ΔAUC KNN | ΔAUC LogReg | Kesimpulan |
|---|---|---|---|
| `binning` (one-hot 5 bin kuantil, 8 fitur kontinu) | +0,0067 (15/15) | +0,0020 (15/15) | naik konsisten |
| `interaction` (indeks Google × PageRank/trafik/umur, dll.) | +0,0028 (14/15) | +0,0008 (14/15) | naik konsisten |
| `ratio` (14 rasio URL/hyperlink/domain) | −0,0004 (6/15) | +0,0017 (15/15) | LogReg saja |
| `flag_count` (jumlah flag biner searah phishing/legit) | +0,0006 (13/15) | −0,0000 (4/15) | KNN saja |
| `missing` (jumlah missing per baris) | −0,0004 | −0,0000 | netral, tidak dipakai |
| seleksi top-45 tanpa fitur baru | +0,0094 | −0,0030 (0/15) | KNN saja |
| **rekomendasi** ratio+flag_count+binning+interaction | **+0,0088 (15/15)** | **+0,0036 (15/15)** | naik konsisten, 148 fitur |
| rekomendasi + top-100 | +0,0101 (15/15) | +0,0016 (14/15) | opsi khusus KNN |

Kenaikan stabil di KNN k = 15/25/50 dan LogReg C = 1/0,1. Hold-out 80/20: KNN 0,9731 → 0,9846, LogReg 0,9805 → 0,9852. Decision Tree sklearn turun sedikit dengan fitur baru, jadi untuk DTL tetap pakai mode tree tanpa fitur turunan. HistGradientBoosting (probe, bukan model final) tetap ≈ 0,992: fitur baru tidak menambah informasi, hanya membuat pola non-linear lebih mudah dipakai model linear dan berbasis jarak.

Hasil: `output/fe_kaggle1_summary.csv`, `output/figures/clf_fe_delta_auc.png`, `output/preprocessing/prep_scaled_fe_full.json` (fit di seluruh train) dan `prep_scaled_fe_trainsplit.json` (fit di 80% split).

Dasar salindia: Attribute Construction (`ratio`, `flag_count`, `interaction`), Data Smoothing (Binning) / Discretization + one-hot Encoding (`binning`), Feature Selection berbasis Filter (`select_top_k`). Sumber eksternal dikomentari di kepala `feature_engineering.py`.

Uji: `python -m unittest tests/test_feature_engineering.py` (data sintetis, tidak butuh `data/`). Dicek juga di data asli: dengan `feature_groups=None`, hasil `transform` mode `scaled` dan `tree` identik bit per bit dengan versi `prep_klasifikasi.py` sebelumnya, dan file JSON lama tetap bisa di-`load`.
