# IF3070_G20_Fever

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027

Kelompok G20 Fever, Sekolah Teknik Elektro dan Informatika, Institut Teknologi Bandung

Repository ini berisi implementasi empat algoritma supervised learning from scratch, yaitu Decision Tree Learning (CART), K-Nearest Neighbors, Naive Bayes, dan Linear Regression. Tiga algoritma pertama digunakan untuk mendeteksi situs phishing pada Kaggle 1, sedangkan Linear Regression digunakan untuk memprediksi rating overall pemain sepak bola pada Kaggle 2.

![Tree CART top-7](output/figures/dtl_tree_top7_bfs.png)

Sumber: hasil eksperimen kelompok (`output/figures/dtl_tree_top7_bfs.png`)

## Deskripsi Tugas Besar

Situs phishing meniru halaman tepercaya, seperti bank, e-mail, atau toko daring, untuk mencuri data pengguna. Pada Kaggle 1, setiap baris data mewakili satu situs yang sudah diringkas menjadi 81 fitur dari struktur URL, isi halaman, dan informasi domain. Program menghitung peluang sebuah situs termasuk phishing, lalu peluang itu dinilai dengan ROC AUC.

Pada Kaggle 2, program memprediksi rating overall pemain sepak bola dari 48 atribut, mulai dari profil pemain, nilai pasar, atribut teknis dan fisik, sampai atribut khusus kiper. Rating berupa angka kontinu, sehingga persoalan ini diselesaikan dengan regresi dan dinilai dengan RMSE.

Kedua persoalan dikerjakan dengan alur yang sama. Data latih dibagi menjadi train set dan validation set sebelum preprocessing, preprocessing hanya belajar dari train set, lalu model from scratch dilatih, dibandingkan dengan versi scikit-learn, disimpan, dan dipakai untuk submisi Kaggle.

![Graf Naive Bayes](output/figures/grafnaivebayes_chosen.png)

Sumber: hasil eksperimen kelompok (`output/figures/grafnaivebayes_chosen.png`)

## Persiapan dan Menjalankan Notebook

Program ditulis dengan Python 3. Library yang digunakan adalah NumPy, pandas, matplotlib, dan scikit-learn, dengan scikit-learn hanya dipakai sebagai pembanding. Pada Windows, ganti `python3` dengan `python` di semua perintah.

1. Clone repository lalu masuk ke folder repository.

    ```bash
    git clone https://github.com/tiaracli/IF3070_G20_Fever.git
    cd IF3070_G20_Fever
    ```

2. Install library yang dibutuhkan.

    ```bash
    python3 -m pip install numpy pandas matplotlib scikit-learn
    ```

3. Unduh dataset dari dua kompetisi Kaggle, lalu simpan di folder `data` seperti pada bagian Dataset.

4. Buka `src/G20_Fever_Notebook_Tugas_Besar_2.ipynb` menggunakan VS Code, Jupyter, atau Google Colab.

5. Pilih kernel Python yang sudah berisi library di langkah 2.

6. Klik Restart, lalu Run All. Sel Environment Setup akan menambahkan folder `src` ke path. Jika notebook dibuka di Google Colab, sel tersebut juga meng-clone repository ini secara otomatis.

7. Lihat hasilnya di notebook. Bagian klasifikasi phishing ada di awal notebook, sedangkan bagian regresi rating pemain ada di bawah heading Regresi.

8. Buka folder `output` jika diperlukan. Model, pipeline preprocessing, gambar, dan file submisi disimpan otomatis ke folder `output/models`, `output/preprocessing`, `output/figures`, dan `output/submissions`.

## Menjalankan Eksperimen

Beberapa bagian klasifikasi memiliki file Python tersendiri untuk menjalankan percobaan dengan seed yang tetap.

| File Python | Isi | Folder hasil |
| --- | --- | --- |
| `src/validate_dtl_phishing.py` | Perbandingan CART from scratch dengan DecisionTreeClassifier | `output/evaluation/cart` |
| `src/gambar_tree_phishing.py` | Pelatihan CART dan gambar tree dengan parameter top-N | `output/models` dan `output/figures` |
| `src/compare_phishing_models.py` | Perbandingan seluruh classifier pada validation set yang sama | `output/evaluation/combined` |
| `src/bonus_knn_bobot.py` | Optimasi KNN dengan pembobotan fitur | `output` |
| `src/cost_sensitive_phishing.py` | Cost-sensitive classification | `output/evaluation/cost_sensitive` |

Contoh menjalankannya adalah `python3 -m src.gambar_tree_phishing --train-csv data/train.csv` dari folder utama repository. Pengujian fungsi tersedia di folder `tests`, misalnya `tests/cek_save_load_semua_model.py` untuk memastikan semua model dapat disimpan dan dimuat kembali. Karena seed-nya tetap, nilai dan file submisi yang dihasilkan akan selalu sama.

## Dataset

Dataset diambil dari dua kompetisi Kaggle dalam format CSV.

| Dataset | Data latih | Data uji | Jumlah fitur | Target | Kegunaan |
| --- | --- | --- | --- | --- | --- |
| Klasifikasi phishing | 8.021 baris | 3.409 baris | 81 | `target` 1 untuk phishing, 0 untuk aman | Kaggle 1 |
| Prediksi rating pemain | 12.883 baris | 5.522 baris | 48 | `target` berupa rating 47 sampai 91 | Kaggle 2 |

Kedua dataset sama-sama memakai nama `train.csv` dan `test.csv`, sehingga harus disimpan di folder yang berbeda. Notebook membaca data phishing dari folder `data` dan data rating pemain dari folder `data/prediksi-bola`, relatif terhadap folder tempat notebook dijalankan.

```
data/
├── train.csv
├── test.csv
├── sample_submission.csv
└── prediksi-bola/
    ├── train.csv
    └── test.csv
```

Data latih dibagi menjadi train set dan validation set dengan rasio 80:20 dan seed 42. Data uji hanya digunakan untuk submisi Kaggle. Folder `data` tidak di-commit ke repository, sehingga dataset perlu diunduh sendiri.

## Model dan Preprocessing

- Decision Tree Learning memakai varian CART dengan Gini impurity, dan dapat menangani nilai null langsung di dalam pohon.
- K-Nearest Neighbors dipilih dari dua opsi spesifikasi (Logistic Regression atau KNN). Model final Kaggle 1 memakai fitur turunan dengan k = 51 dan bobot jarak berpangkat p = 8.
- Naive Bayes memakai model campuran, yaitu frekuensi dengan Laplace smoothing untuk kolom biner dan Gaussian untuk kolom numerik, lalu dioptimasi dengan diskretisasi kuantil dan pemilihan fitur.
- Linear Regression dilatih dengan gradient descent, mendukung regularisasi L1 dan L2, mini-batch, serta normal equation sebagai pembanding. Model final Kaggle 2 adalah satu model untuk setiap posisi pemain.
- Preprocessing klasifikasi dikerjakan oleh `PhishingPreprocessor` dan `PhishingFeatureBuilder`, sedangkan preprocessing regresi dikerjakan oleh `PrepRegresi`. Ketiganya memakai pola fit dan transform, dan statistiknya hanya diambil dari train set.

Bonus yang dikerjakan adalah visualisasi tree dengan parameter top-N (Bonus 2), graf Naive Bayes (Bonus 4), optimasi KNN dengan pembobotan fitur dan optimasi Naive Bayes dengan Weighted Naive Bayes WANBIA (Bonus 5), serta cost-sensitive classification (Bonus 6).

## Metrik Evaluasi

1. ROC AUC, yaitu kemampuan model membedakan situs phishing dan situs aman pada berbagai threshold. Metrik ini dipakai untuk Kaggle 1, ditambah accuracy, precision, recall, dan F1-score pada validation set.
2. RMSE, yaitu rata-rata besar kesalahan prediksi rating dalam satuan rating. Metrik ini dipakai untuk Kaggle 2, ditambah MAE dan R² pada validation set.

Hasil pada validation set:

| Model | Kaggle | Metrik utama |
| --- | --- | --- |
| CART from scratch | 1 | ROC AUC 0,9596 |
| Naive Bayes from scratch | 1 | ROC AUC 0,9826 |
| KNN from scratch (final) | 1 | ROC AUC 0,9907 |
| Linear Regression satu model | 2 | RMSE 1,365 |
| Linear Regression per posisi (final) | 2 | RMSE 0,4254 |

## Struktur File Repository

```
IF3070_G20_Fever/
├── docs/
├── output/
│   ├── evaluation/
│   ├── figures/
│   ├── models/
│   ├── predictions/
│   ├── preprocessing/
│   └── submissions/
├── src/
│   ├── dtl_tools/
│   ├── models/
│   │   ├── knn.py
│   │   ├── linreg.py
│   │   ├── naive_bayes.py
│   │   ├── naivebayes_gambargraf.py
│   │   └── weighted_naivebayes.py
│   ├── preprocessing/
│   │   ├── feature_engineering.py
│   │   ├── prep_klasifikasi.py
│   │   ├── prep_regresi.py
│   │   └── selection_fitur.py
│   ├── dtl.py
│   ├── phishing_cart_pipeline.py
│   ├── validate_dtl_phishing.py
│   ├── gambar_tree_phishing.py
│   ├── compare_phishing_models.py
│   ├── bonus_knn_bobot.py
│   ├── cost_sensitive_phishing.py
│   ├── submit_knn_simple.py
│   ├── G20_Fever_Notebook_Tugas_Besar_2.ipynb
│   ├── FE_Kaggle1_Orang5.ipynb
│   ├── NaiveBayes_Phishing.ipynb
│   └── Tubes2DAI_PrediksiBola.ipynb
├── tests/
└── README.md
```

## Pembagian Tugas

| Nama | NIM | Tugas |
| --- | --- | --- |
| Tsabita Khoirunnisa | 18224006 | • Data cleaning dan preprocessing klasifikasi<br>• Penanganan nilai null pada DTL<br>• Perbandingan DTL dengan scikit-learn<br>• Bonus visualisasi tree top-N<br>• Release dan pengumpulan |
| Indah Ramadhani | 18224037 | • Implementasi Linear Regression from scratch<br>• Perbandingan dengan LinearRegression, Ridge, dan Lasso<br>• Model per posisi dan submisi Kaggle 2<br>• Laporan BAB I, subbab 3.4, 4.6, 4.7, BAB VI, dan Pembagian Tugas<br>• Penyuntingan laporan dan README |
| Tiara Clianta Andiwi | 18224078 | • Implementasi KNN from scratch<br>• Penyimpanan dan pemuatan model<br>• Submisi Kaggle 1<br>• Bonus optimasi KNN<br>• Repository |
| Salsabila Shofiyah | 18224088 | • Data understanding dan preprocessing regresi<br>• Implementasi Naive Bayes from scratch beserta optimasinya<br>• Bonus graf Naive Bayes dan Weighted Naive Bayes<br>• Laporan subbab 1.3, 2.2, 3.3, 4.4, 5.2, dan 5.3.2<br>• README |
| Ibrahim Ferizarizqi Permana | 18224120 | • Implementasi DTL (CART) from scratch<br>• Perbandingan seluruh classifier dan error analysis<br>• Bonus cost-sensitive classification<br>• Referensi laporan |
