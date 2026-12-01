# IF3070_G20_Fever

## Validasi CART untuk klasifikasi phishing

Dari root repo, jalankan dengan Python 3.13 dan paket NumPy, pandas, serta
scikit-learn dengan dukungan NaN untuk `DecisionTreeClassifier`.

```bash
python -m src.validate_dtl_phishing --train-csv /path/to/train.csv
```

Tanpa argumen, skrip membaca `data/train.csv` atau `train.csv` di
`PHISHING_DATA_DIR` jika variabel tersebut disetel. Gunakan data latih
kompetisi Klasifikasi Phishing dari folder Drive kelompok.

Skrip memakai split berstrata 80/20 (seed 42) dan preprocessor mode tree
dari Orang 5. Preprocessor di-fit pada bagian latih dan mempertahankan NaN.
Kedua model menerima matriks yang sama dan memakai Gini, kedalaman maksimum
5, minimum 8 sampel untuk split, dan minimum 4 sampel per leaf. Kelas positif
adalah phishing (`target=1`).

Hasil pada 6.417 baris latih dan 1.604 baris validasi (81 fitur), dengan
NumPy 2.5.5, pandas 3.1.1, dan scikit-learn 1.9.1:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| CART scratch | 0.9096 | 0.8947 | 0.9292 | 0.9116 | 0.9596 |
| CART sklearn | 0.9096 | 0.8957 | 0.9280 | 0.9115 | 0.9595 |

Lihat [analisis kesalahan dan eksperimen biaya](docs/dtl_phishing_evaluation.md)
untuk kurva ROC, hasil per kelompok fitur, dan cara mengekspor prediksi validasi.
