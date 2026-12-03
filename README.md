# IF3070_G20_Fever

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027

Kelompok G20-Fever, Sekolah Teknik Elektro dan Informatika, Institut Teknologi Bandung

Repository ini berisi tugas besar kami tentang implementasi materi kuliah supervised learning, yaitu membuat model yang belajar dari data berlabel kemudian dipakai untuk menebak data baru atau melakukan prediksi terhadap suatu hal. Dari dua kompetisi Kaggle, terdapat dua study case yang harus diselesaikan berdasarkan dataset yang diberika. Kaggle 1 menebak apakah sebuah situs itu termasuk situs phishing atau situs yang aman, dan Kaggle 2 menebak rating overall dari pemain sepak bola.

Kami mengimplementasikan empat algoritma from scratch dengan NumPy yang telah dipelajari, yaitu Decision Tree Learning (Classification and Regression Trees), K-Nearest Neighbors (KNN), dan Naive Bayes untuk Kaggle 1, serta Linear Regression untuk Kaggle 2. Setiap model nantikan akan dibandingkan dengan versi scikit-learn, bisa disimpan dan dimuat berkali ali, lalu dipakai untuk membuat file submisi Kaggle.

## Deskripsi Tugas Besar

Situs phishing meniru halaman agar terlihat tepercaya, seperti bank, e-mail, atau toko daring, untuk mencuri data user. Di Kaggle 1, setiap baris data mewakili satu situs yang sudah diringkas menjadi 81 fitur, seperti panjang URL, jumlah tautan di halaman, dan umur dari domain. Model nantikan akan menghitung peluang sebuah situs termasuk phishing, lalu hasilnya dinilai dengan metrik ROC AUC.

Gambar di bawah adalah tujuh node pertama dari pohon CART yang kami latih untuk Kaggle 1. Dari sini terlihat fitur yang paling awal dipakai untuk memisahkan situs phishing dan situs aman, yaitu `indeks_google`.

![Tree CART top-7](output/figures/dtl_tree_top7_bfs.png)

Sumber: hasil percobaan kelompok (`output/figures/dtl_tree_top7_bfs.png`)

Di Kaggle 2, model menebak rating overall pemain dari 48 atribut, dari profil pemain, nilai pasar, kemampuan teknis pemain, dan fisik, sampai atribut khusus untuk kiper. Karena rating berupa angka, persoalan ininanrinya diselesaikan dengan regresi dan dinilai dengan rumus RMSE.

Kedua persoalan dikerjakan dengan alur yang sama. Data train akan dibagi dulu menjadi data train dan data validasi, lalu preprocessing akan belajar dari data train, kemudian model ditrain, dibandingkan dengan scikit-learn, disimpan, dan dipakai untuk submisi Kaggle. 

## Cara menjalankan Notebook 

Kami mengimplementasikan kode dengan python versi Python 3. Library yang dipakai adalah NumPy, pandas, matplotlib, dan scikit-learn, dan scikit-learn hanya dipakai sebagai pembanding untuk membandingkan beberapa model. 

1. Clone repository lalu masuk ke folder repository.

    ```bash
    git clone https://github.com/tiaracli/IF3070_G20_Fever.git
    cd IF3070_G20_Fever
    ```

2. Install library yang dibutuhkan.

    ```bash
    python3 -m pip install numpy pandas matplotlib scikit-learn
    ```

3. Unduh dataset dari dua kompetisi Kaggle secara lengkap, lalu simpan di folder `data` seperti di bagian Dataset.

4. Buka `src/G20_Fever_Notebook_Tugas_Besar_2.ipynb` dengan aplikasi seperti VS Code, Jupyter, atau Google Colab.

5. Pilih kernel Python yang sudah berisi library di langkah 2.

6. Klik Restart, kemudian Run All. Sel Environment Setup memunculkan folder `src` ke path. Kalau notebook dibuka di Google Colab, sel akan otomatis clone repository ini. 

7. Lihat hasil runnya di notebook. Bagian Kaggle 1 (klasifikasi phishing) ada di awal notebook, sedangkan bagian Kaggle 2 (regresi rating pemain) ada di bawah heading Regresi.

8. Buka folder `output`. Model, pipeline preprocessing, gambar, dan file submisi otomatis tersimpan di `output/models`, `output/preprocessing`, `output/figures`, dan `output/submissions`.

## Menjalankan Ulang Hasil Percobaan 

Selain melalui notebook, beberapa hasil percobaan Kaggle 1 bisa dijalankan ulang lewat file Python dengan seed yang tetap.

| File Python | Isi | Folder hasil |
| --- | --- | --- |
| `src/validate_dtl_phishing.py` | Perbandingan CART from scratch dengan DecisionTreeClassifier | `output/evaluation/cart` |
| `src/gambar_tree_phishing.py` | Pelatihan CART dan gambar tree dengan parameter top-N | `output/models` dan `output/figures` |
| `src/compare_phishing_models.py` | Perbandingan semua classifier pada data validasi yang sama | `output/evaluation/combined` |
| `src/bonus_knn_bobot.py` | Optimasi KNN dengan pembobotan fitur | `output` |
| `src/cost_sensitive_phishing.py` | Cost-sensitive classification | `output/evaluation/cost_sensitive` |

- Jalankan dari folder utama repository, contohnya `python3 -m src.gambar_tree_phishing --train-csv data/train.csv`.
- File di folder `tests` dipakai untuk mengecek fungsi, contohnya `tests/cek_save_load_semua_model.py` untuk memastikan semua model bisa disimpan dan dimuat kembali.
- Seed-nya tetap, jadi nilai dan file submisi yang keluar akan selalu sama setiap dijalankan.
- Semua file di tabel dijalankan dari folder utama repository dengan pola `python3 -m src.<nama_file>`, tanpa `.py` di belakangnya. Kami pakai `-m` karena file-file ini mengimpor file lain lewat folder `src`, jadi kalau dijalankan langsung dengan `python3 src/nama_file.py` bisa muncul error modul tidak ditemukan.
- Contohnya `python3 -m src.gambar_tree_phishing --train-csv data/train.csv`. File ini kami pakai sebagai contoh karena cuma butuh `train.csv` phishing dan hasilnya paling gampang dicek, yaitu gambar tree yang langsung muncul di `output/figures`. Bagian `--train-csv` menunjukkan lokasi data, jadi kalau datanya disimpan di tempat lain, cukup bagian itu yang diganti. Untuk `bonus_knn_bobot.py` tidak perlu argumen apa pun, cukup `python3 -m src.bonus_knn_bobot`.
- Untuk mengecek apakah semua model bisa disimpan dan dimuat kembali, jalankan `python3 tests/cek_save_load_semua_model.py` dari folder utama. File ini kami pilih karena save dan load diwajibkan spesifikasi, dan kelima model dicek sekaligus. Setiap model akan ditandai LOLOS atau GAGAL, lalu jumlahnya diringkas di akhir. File ini memakai dataset bawaan scikit-learn, jadi bisa langsung dijalankan tanpa data Kaggle.
- Seed-nya tetap, jadi nilai dan file hasilnya akan selalu sama setiap dijalankan.

## Dataset

Dataset diambil dari dua competition Kaggle dalam format CSV.

| Dataset | Data train | Data test | Jumlah fitur | Target | Kegunaan |
| --- | --- | --- | --- | --- | --- |
| Klasifikasi phishing | 8.021 baris | 3.409 baris | 81 | `target` 1 untuk phishing, 0 untuk aman | Kaggle 1 |
| Prediksi rating pemain | 12.883 baris | 5.522 baris | 48 | `target` berupa rating 47 sampai 91 | Kaggle 2 |

Kedua dataset sama-sama bernama `train.csv` dan `test.csv`, jadi harus disimpan di folder yang berbeda. Notebook membaca data phishing dari folder `data` dan data rating pemain dari folder `data/prediksi-bola`, relatif terhadap folder tempat notebook dijalankan.

```
data/
├── train.csv
├── test.csv
├── sample_submission.csv
└── prediksi-bola/
    ├── train.csv
    └── test.csv
```

Sebelum preprocessing, data train kami bagi 80:20 menjadi data train dan data validasi dengan seed 42. Data test tidak ikut dipakai saat melatih model dan hanya dipakai untuk membuat file submisi Kaggle. Folder `data` tidak ikut di-commit ke repository, jadi dataset perlu diunduh sendiri dari Kaggle.

## Model dan Preprocessing

- Decision Tree Learning memakai varian CART dengan Gini impurity, dan bisa menangani nilai kosong langsung di dalam pohon.
- K-Nearest Neighbors dipilih dari dua opsi di spesifikasi (Logistic Regression atau KNN). Model final Kaggle 1 memakai fitur turunan dengan k = 51 dan bobot jarak berpangkat p = 8.
- Naive Bayes memakai model campuran, yaitu frekuensi dengan Laplace smoothing untuk kolom biner dan distribusi Gaussian untuk kolom numerik, lalu dioptimasi dengan diskretisasi kuantil dan pemilihan fitur.
- Linear Regression dilatih dengan gradient descent, mendukung regularisasi L1 dan L2, mini-batch, serta normal equation sebagai pembanding. Model final Kaggle 2 adalah satu model untuk setiap posisi pemain.
- Preprocessing Kaggle 1 dikerjakan oleh `PhishingPreprocessor` dan `PhishingFeatureBuilder`, sedangkan preprocessing Kaggle 2 dikerjakan oleh `PrepRegresi`. Ketiganya memakai pola fit dan transform, dan semua statistiknya hanya diambil dari data train.

Gambar di bawah adalah graf Naive Bayes setelah pemilihan fitur. Panah yang lebih tebal berarti fitur itu lebih berpengaruh terhadap kelas, dan garis putus-putus menandai pasangan fitur yang masih saling berkorelasi.

![Graf Naive Bayes](output/figures/grafnaivebayes_chosen.png)

Sumber: hasil percobaan kelompok (`output/figures/grafnaivebayes_chosen.png`)

Bonus yang kami kerjakan adalah visualisasi tree dengan parameter top-N (Bonus 2), graf Naive Bayes (Bonus 4), optimasi KNN dengan pembobotan fitur dan optimasi Naive Bayes dengan Weighted Naive Bayes WANBIA (Bonus 5), serta cost-sensitive classification (Bonus 6).

## Metrik Evaluasi

1. ROC AUC, yaitu seberapa baik model membedakan situs phishing dan situs aman di berbagai threshold. Metrik ini dipakai untuk Kaggle 1, ditambah detail seperti accuracy, precision, recall, dan F1-score di data validasi.
2. RMSE, yaitu rata-rata besar kesalahan dalam menebak rating, dnegan satuan rating. Metrik ini dipakai untuk Kaggle 2, ditambah MAE dan R² di data validasi.

Hasil di data validasi:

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
| Tiara Clianta Andiwi | 18224078 | • Implementasi KNN from scratch<br>• Penyimpanan dan pemuatan seluruh model (save dan load)<br>• Evaluasi percobaan berdasarkan submisi Kaggle 1<br>• Bonus optimasi KNN<br>• Laporan subbab 1.4, 3.2, 3.5, 4.3, 4.7, dan 5.3.1<br>• Repository |
| Salsabila Shofiyah | 18224088 | • Data understanding dan preprocessing regresi<br>• Implementasi Naive Bayes from scratch beserta optimasinya<br>• Bonus graf Naive Bayes dan Weighted Naive Bayes<br>• Laporan subbab 1.3, 2.2, 3.3, 4.4, 5.2, dan 5.3.2<br>• README |
| Ibrahim Ferizarizqi Permana | 18224120 | • Implementasi DTL (CART) from scratch<br>• Perbandingan seluruh classifier dan error analysis<br>• Bonus cost-sensitive classification<br>• Referensi laporan |
