# IMDb Spoiler Detector

**Final Project — Mata Kuliah Text Mining | Kelompok 8**

Klasifikasi deteksi spoiler dari ulasan film IMDb menggunakan text mining dan supervised machine learning, dengan prototipe aplikasi interaktif berbasis Streamlit.

## Anggota Kelompok

| Nama | NRP |
| --- | --- |
| Regina Avril | 5052231021 |
| Keira Myeisharinna | 50522321006 |
| M Rayvan Guevhara | 5052231029 |
| Akmal Sharif | 50522313034 |

## Deskripsi Proyek

Ulasan film dapat memuat informasi mengenai alur cerita, plot twist, atau akhir film yang dapat mengurangi pengalaman penonton. Proyek ini bertujuan membangun sistem klasifikasi otomatis yang mampu mengidentifikasi kemungkinan adanya spoiler pada ulasan film berbahasa Inggris.

Permasalahan diformulasikan sebagai **binary text classification**, dengan dua kelas:

- **0 — Non-Spoiler:** ulasan yang tidak ditandai mengandung spoiler.
- **1 — Spoiler:** ulasan yang ditandai mengandung spoiler.

Proyek mencakup eksplorasi data, preprocessing teks, ekstraksi fitur, perbandingan algoritma klasifikasi, tuning hyperparameter, evaluasi model, dan implementasi prototipe Streamlit.

## Sumber Data

Dataset yang digunakan adalah **IMDb Spoiler Dataset**, dipublikasikan oleh akun `rmisra` di Kaggle.

- Sumber: [IMDb Spoiler Dataset — Kaggle](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset)
- File utama: `IMDB_reviews.json`
- Bahasa: Inggris
- Unit observasi: satu ulasan film
- Jumlah data mentah berdasarkan hasil EDA: **573.913 ulasan**

### Variabel utama

| Variabel | Deskripsi | Penggunaan |
| --- | --- | --- |
| `review_text` | Isi ulasan film | Input model |
| `is_spoiler` | Label boolean yang menyatakan apakah ulasan ditandai sebagai spoiler | Target klasifikasi |
| `movie_id` | Identitas film | Pengelompokan dalam pembagian data, bukan fitur prediksi |
| `user_id` | Identitas pengguna | Eksplorasi data, bukan fitur prediksi |

### Distribusi kelas data mentah

| Kelas | Jumlah | Persentase |
| --- | ---: | ---: |
| Non-Spoiler | 422.989 | 73,70% |
| Spoiler | 150.924 | 26,30% |
| Total | 573.913 | 100% |

Dataset memiliki ketidakseimbangan kelas. Oleh karena itu, evaluasi tidak hanya menggunakan accuracy, tetapi juga precision, recall, F1-score kelas Spoiler, dan PR-AUC.

### Pembagian data penelitian

Setelah validasi, penghapusan duplikasi, dan penghapusan grup teks dengan konflik label, diambil 50.000 ulasan sebagai working dataset. Pembagian menggunakan pendekatan **group-aware stratified split** berbasis `movie_id` untuk mencegah film yang sama muncul di beberapa split.

| Dataset | Jumlah | Non-Spoiler | Spoiler | Proporsi |
| --- | ---: | ---: | ---: | ---: |
| Training | 35.000 | 25.824 | 9.176 | 70% |
| Validation | 7.500 | 5.459 | 2.041 | 15% |
| Testing | 7.500 | 5.565 | 1.935 | 15% |
| Total | 50.000 | 36.848 | 13.152 | 100% |

Hasil pemeriksaan notebook preprocessing menunjukkan tidak ada overlap `movie_id` antar ketiga split. Random seed yang digunakan adalah 42.

## Metodologi

```mermaid
flowchart TD
    A[IMDb Spoiler Dataset] --> B[EDA dan pembersihan data]
    B --> C[Group-aware split: Train, Validation, Test]
    C --> D[Text preprocessing]
    D --> E[Feature extraction: BoW dan TF-IDF]
    E --> F[Training dan tuning classifier]
    F --> G[Pemilihan model dan threshold pada Validation]
    G --> H[Evaluasi akhir pada Test]
    H --> I[Ekspor model dan metadata]
    I --> J[Prototipe Streamlit]
```

### 1. Exploratory Data Analysis dan preprocessing

Analisis dilakukan terhadap distribusi kelas, kualitas data, duplikasi, konflik label, panjang ulasan, serta karakteristik teks. Empat skenario preprocessing dibandingkan:

- **Basic:** normalisasi Unicode, pembersihan HTML/URL, lowercase, ekspansi kontraksi, dan pembersihan karakter non-alfabet.
- **Stopword:** basic cleaning dan penghapusan stopword bahasa Inggris.
- **Stemming:** stopword removal dan Snowball stemming.
- **Lemmatization:** tokenisasi, POS tagging dan WordNet lemmatization, disertai penghapusan stopword.

Kata negasi, kontras, dan temporal yang relevan seperti `not`, `but`, `before`, dan `after` dipertahankan pada daftar stopword khusus.

### 2. Feature extraction

Dua metode representasi teks dibandingkan:

| Metode | Deskripsi |
| --- | --- |
| Bag of Words (BoW) | Merepresentasikan teks berdasarkan frekuensi kemunculan term. |
| TF-IDF | Memberikan bobot term berdasarkan frekuensi dalam dokumen dan kelangkaannya dalam korpus. |

Konfigurasi awal menggunakan maksimum 50.000 fitur, unigram dan bigram (`ngram_range=(1, 2)`), `min_df=2`, serta `max_df=0.95`. Vectorizer di-fit hanya pada data Train, kemudian digunakan untuk mentransformasi Validation dan Test.

### 3. Pemodelan

Algoritma yang dibandingkan:

- Multinomial Naive Bayes (MNB)
- Complement Naive Bayes (CNB)
- Logistic Regression (LR)
- Linear Support Vector Machine (LinearSVC)

Eksperimen mencakup variasi preprocessing, representasi teks, tuning hyperparameter serta penanganan ketidakseimbangan kelas sesuai algoritma. Model final dipilih berdasarkan F1-score pada Validation dengan PR-AUC sebagai tie-breaker. Threshold keputusan dioptimasi pada Validation sebelum evaluasi akhir pada Test.

### 4. Evaluasi

Metrik dan analisis yang digunakan pada notebook pemodelan:

- Accuracy, Precision, Recall, F1-score, Balanced Accuracy, Macro F1 dan MCC.
- PR-AUC dan ROC-AUC.
- Confusion matrix dan kurva ROC/Precision–Recall.
- Perbandingan model dan baseline, interval kepercayaan bootstrap, uji McNemar, learning curve, serta analisis kesalahan.

Hasil evaluasi aktual dan model terpilih dibaca dari artefak hasil notebook, bukan angka yang ditetapkan secara manual.

## Prototipe Streamlit

Aplikasi menyediakan:

- Klasifikasi langsung melalui input teks ulasan berbahasa Inggris.
- Klasifikasi batch menggunakan file CSV atau TXT.
- Label Spoiler/Non-Spoiler, skor model, threshold, dan hasil preprocessing.
- Visualisasi frekuensi kata, distribusi prediksi, dan word cloud.
- Halaman evaluasi model berdasarkan metadata Test serta gambar confusion matrix dan kurva evaluasi jika tersedia.
- Unduh hasil klasifikasi dalam format CSV.

Skor LinearSVC merupakan decision score, bukan probabilitas. Mode demo sintetis hanya untuk mencoba antarmuka tanpa model penelitian dan tidak merepresentasikan hasil penelitian IMDb.

## Struktur Repository

```text
imdb-spoiler-streamlit/
├── app.py
├── README.md
├── requirements.txt
├── export_from_notebook.py
├── .gitignore
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── inference.py
│   └── nltk_setup.py
├── models/
│   ├── final_model.joblib
│   └── final_model_meta.json
├── artifacts/
│   └── figures/
│       ├── evaluation_confusion_matrix.png
│       └── evaluation_roc_pr_curves.png
└── tests/
    └── test_inference.py
```

Folder `models/` dan gambar evaluasi diisi menggunakan hasil ekspor notebook pemodelan.

## Cara Menjalankan Aplikasi

### Prasyarat

- Python (gunakan versi yang kompatibel dengan lingkungan training).
- Git.
- Koneksi internet untuk instalasi dependencies dan resource NLTK.

### 1. Clone repository

```bash
git clone https://github.com/akmalsharif/imdb-spoiler-streamlit.git
cd imdb-spoiler-streamlit
```

### 2. Buat virtual environment dan instal dependencies

**Windows — PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.nltk_setup
```

**Linux/macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.nltk_setup
```

### 3. Jalankan Streamlit

**Windows:**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux/macOS:**

```bash
.venv/bin/python -m streamlit run app.py
```

Buka [http://localhost:8501](http://localhost:8501) pada browser.

Jika artefak model penelitian belum tersedia, pilih **Demo sintetis** di sidebar untuk mencoba antarmuka. Gunakan **Model penelitian** untuk inferensi model IMDb asli.

### 4. Contoh penggunaan

Masukkan teks ulasan, misalnya:

- Spoiler: `At the end, the hero dies and his brother is revealed to be the killer.`
- Non-Spoiler: `The acting is excellent and the cinematography is beautiful.`

Contoh tersebut hanya ilustrasi input; hasil aktual mengikuti prediksi classifier.

Untuk klasifikasi batch, unggah CSV dengan kolom `review_text` atau TXT dengan satu ulasan per baris. Contoh CSV:

```csv
review_text
"The acting is excellent and the cinematography is beautiful."
"At the end, the hero dies."
```

Batas unggahan: 5 MB, maksimal 1.000 ulasan per file, dan 20.000 karakter per ulasan. Hasil dapat diunduh sebagai CSV.

## Reproduksi Penelitian dan Ekspor Model

Jalankan notebook penelitian secara berurutan dari lingkungan proyek:

| Notebook | Tahapan |
| --- | --- |
| `01_EDA_and_Preprocessing.ipynb` | EDA, deduplikasi, train/validation/test split, dan preprocessing. |
| `02_Feature_Extraction.ipynb` | Ekstraksi BoW dan TF-IDF serta penyimpanan vectorizer. |
| `03_Pemodelan dan Analisis.ipynb` | Pemodelan, pemilihan model, tuning, evaluasi dan analisis. |

Notebook pertama dapat menggunakan `IMDB_reviews.json` yang ditempatkan pada `data/raw/` atau mengunduh dataset melalui KaggleHub apabila file lokal belum tersedia.

Setelah notebook ketiga selesai sampai Bagian 8:

1. Salin isi `export_from_notebook.py` ke sel terakhir notebook ketiga dan jalankan.
2. Ekstrak file `streamlit_artifacts.zip` ke root repository aplikasi.
3. Pastikan `models/final_model.joblib`, `models/final_model_meta.json`, serta gambar evaluasi tersedia.
4. Gunakan `requirements.txt` hasil ekspor untuk menyamakan versi library inti dengan lingkungan training. Instal ulang dependencies jika diperlukan.
5. Jalankan aplikasi menggunakan instruksi sebelumnya.

Artefak joblib harus berasal dari sumber tepercaya. Aplikasi tidak perlu mengunduh dataset mentah atau melakukan training ulang untuk memprediksi dengan model penelitian yang telah diekspor.

## Deployment ke Streamlit Community Cloud

1. Pastikan source code, requirements, dan artefak model telah diunggah pada repository GitHub.
2. Buka [Streamlit Community Cloud](https://share.streamlit.io/) dan hubungkan akun GitHub.
3. Pilih **Create app** dan isi konfigurasi berikut:

   | Pengaturan | Nilai |
   | --- | --- |
   | Repository | `akmalsharif/imdb-spoiler-streamlit` |
   | Branch | `main` |
   | Main file path | `app.py` |

4. Sesuaikan versi Python dengan environment training pada pengaturan lanjutan.
5. Klik Deploy.

Tidak perlu mengunggah `.venv/`, data mentah, atau matriks training berukuran besar ke GitHub.

## Pengujian

```bash
python -m unittest discover -s tests -v
```

Pengujian unit memeriksa inferensi probabilitas dan decision function, penerapan threshold, dan penanganan input kosong atau term yang tidak dikenal. Pengujian unit tidak menggantikan evaluasi model pada data Test.

## Teknologi

- Python, Streamlit
- pandas, NumPy, SciPy
- scikit-learn, joblib
- NLTK
- Matplotlib, WordCloud

## Batasan

Model ditujukan untuk ulasan film berbahasa Inggris. Klasifikasi merupakan prediksi dan dapat menghasilkan false positive atau false negative. Ketidakseimbangan kelas, konteks plot yang kompleks, dan kata yang tidak terdapat dalam vocabulary saat training dapat memengaruhi prediksi.

---

**Final Project Text Mining — Kelompok 8**
