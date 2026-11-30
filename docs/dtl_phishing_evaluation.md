# Evaluasi DTL klasifikasi phishing

CART scratch dan pembanding scikit-learn memakai Gini, kedalaman maksimum 5,
minimum 8 sampel untuk split, dan minimum 4 sampel per leaf. Data berasal dari
`train.csv` kompetisi kelompok. Pipeline tree Orang 5 mempertahankan nilai
hilang. Split 80/20 berstrata (seed 42) menghasilkan 6.417 baris latih dan
1.604 baris validasi. Kelas positif adalah phishing (`target=1`).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| CART scratch | 0.9096 | 0.8947 | 0.9292 | 0.9116 | 0.9596 | 57 | 88 |
| CART scikit-learn | 0.9096 | 0.8957 | 0.9280 | 0.9115 | 0.9595 | 58 | 87 |

![Kurva ROC kedua model CART pada validasi](../output/figures/dtl_phishing_roc.png)

## Analisis kesalahan CART scratch

| Kelompok | FN / phishing aktual | FP / benign aktual |
|---|---:|---:|
| `indeks_google=0` | 44/85 (51,8%) | 15/652 (2,3%) |
| `indeks_google=1` | 13/720 (1,8%) | 73/147 (49,7%) |
| `usia_domain` hilang | 10/133 (7,5%) | 7/88 (8,0%) |
| `usia_domain` tersedia | 47/672 (7,0%) | 81/711 (11,4%) |

Sebanyak 44 dari 57 phishing yang lolos memiliki `indeks_google=0`. Sebanyak
73 dari 88 alarm palsu memiliki `indeks_google=1`. Perbedaan tingkat kesalahan
ini bersifat deskriptif pada split tersebut. Untuk `usia_domain`, tingkat
phishing yang lolos mirip antara kelompok dengan dan tanpa nilai usia.

## Eksperimen bonus cost-sensitive

Biaya mengikuti spek, yaitu `2 × FN + FP`. Ambang dipilih dengan meminimalkan
biaya pada bagian kalibrasi dari split berstrata internal di data latih.
Setelah model di-fit pada seluruh bagian latih luar, ambang yang sudah
ditetapkan diterapkan pada holdout bersama.

| Keputusan CART scratch | FN | FP | Biaya | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Prediksi bawaan | 57 | 88 | 202 | 0.8947 | 0.9292 | 0.9116 |
| Probabilitas phishing ≥ 0.238806 | 47 | 101 | 195 | 0.8824 | 0.9416 | 0.9111 |

Biaya turun 7 poin (3,5%) pada holdout ini. Ada 10 phishing lebih sedikit yang
lolos dan 13 alarm palsu tambahan. ROC-AUC tetap 0.9596 karena aturan
ambang memakai skor probabilitas yang sama.

## Reproduksi dan penggabungan model tim

```bash
python -m src.validate_dtl_phishing --train-csv /path/to/train.csv \
  --output-dir /tmp/phishing-evaluation --cost-sensitive
```

Ekspor lokal memuat kurva ROC (`roc.png`) dan prediksi per ID
(`validation_predictions.csv`). Plot membutuhkan Matplotlib. Untuk
membandingkan KNN dan Naive Bayes, gunakan split yang sama dan gabungkan
hasil berdasarkan `id`. Untuk tiap model, periksa kecocokan `target` dan
satu prediksi serta skor phishing per ID sebelum menghitung metrik.
Hasil kedua model tim tersebut masih diperlukan untuk tabel dan ROC gabungan.

### Tabel dan ROC gabungan

Ekspor KNN dan Naive Bayes masing-masing dengan header
`id,target,prediction,phishing_score`. Isi `prediction` dengan label asli
model (0 atau 1) dan `phishing_score` dengan probabilitas kelas 1.
Pakai berkas latih dengan urutan baris yang sama seperti pada run CART.
Berkas CART dihasilkan oleh skrip validasi di atas.

```bash
python -m src.compare_phishing_models \
  --train-csv /path/to/train.csv \
  --cart-csv /tmp/phishing-evaluation/validation_predictions.csv \
  --knn-csv /path/to/knn_validation.csv \
  --naive-bayes-csv /path/to/naive_bayes_validation.csv \
  --output-dir /tmp/phishing-comparison
```

Skrip merekonstruksi holdout dari data latih. Setiap CSV harus berisi tepat
satu baris per ID holdout dengan target yang cocok. Urutan baris CSV boleh
berbeda. Jika ketiganya lolos, skrip menulis `metrics.csv` dan `roc.png`.
Cek ini memverifikasi keanggotaan holdout dari ekspor. Masing-masing PIC tetap
perlu memastikan pelatihan dan tuning sesuai pembagian data yang disepakati.

Bagian **Model Evaluation** di `src/Prep_Klasifikasi_Orang5.ipynb` menampilkan
tabel dan ROC CART setelah sel **Decision Tree Learning** dijalankan.
Untuk mengaktifkan evaluasi gabungan di notebook, letakkan
`knn_validation.csv` dan `naive_bayes_validation.csv` di
`output/evaluation/`. Notebook menjalankan validasi ID dan target yang sama
sebelum menampilkan hasil gabungan.
