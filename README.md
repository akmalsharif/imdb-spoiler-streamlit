# IMDb Spoiler Detector — Streamlit

Prototipe Text Mining Kelompok 8: klasifikasi biner spoiler pada ulasan film bahasa Inggris.
Label 0 = Non-Spoiler, 1 = Spoiler.

## 1. Menyiapkan model penelitian

Ketiga notebook asli menyediakan tahap preprocessing, ekstraksi fitur, pemodelan, dan evaluasi. Notebook yang diunggah belum memuat output Bagian 7–8 notebook 03, sehingga model final dan hasil Test tidak diasumsikan.

1. Jalankan notebook 01 untuk menghasilkan train, val, test parquet.
2. Jalankan notebook 02 untuk menghasilkan vectorizer dan matriks BoW/TF-IDF.
3. Jalankan notebook 03 **sampai Bagian 8 selesai**. Model dipilih di Validation berdasarkan F1 (tie-breaker PR-AUC), lalu threshold dituning pada Validation dan dinilai pada Test.
4. Salin seluruh isi `export_from_notebook.py` sebagai sel terakhir notebook 03 dan jalankan. Skrip menggunakan variabel PROJECT_ROOT yang telah dibuat di notebook.
5. Unduh `streamlit_artifacts.zip` dari direktori proyek notebook, lalu ekstrak **langsung di folder aplikasi ini**. Timpa requirements.txt dengan versi yang ikut diekspor agar versi paket inti sesuai training. Pastikan versi Python juga sesuai dengan lingkungan training (disarankan Python 3.11 jika cocok).
6. Pastikan struktur file seperti di bawah. Jangan unggah data mentah IMDb atau file sparse matrix ke GitHub; aplikasi hanya membutuhkan artefak final. Gunakan artefak joblib milik sendiri karena format tersebut dapat menjalankan kode saat dimuat.

```text
streamlit_spoiler/
  app.py
  requirements.txt
  export_from_notebook.py
  README.md
  .streamlit/config.toml
  src/
    preprocessing.py
    nltk_setup.py
    inference.py
  models/
    final_model.joblib
    final_model_meta.json
  artifacts/figures/
    evaluation_confusion_matrix.png
    evaluation_roc_pr_curves.png
  tests/
    test_inference.py
```

Mode Demo sintetis tersedia untuk mencoba aplikasi tanpa artefak. Mode tersebut melatih classifier kecil pada 12 ulasan buatan dan **bukan model atau hasil penelitian IMDb**. Default adalah model penelitian; ketika artefak belum tersedia, tombol prediksi penelitian dinonaktifkan.

## 2. Menjalankan di Windows (PowerShell)

Buka terminal pada folder hasil ekstrak, lalu:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.nltk_setup
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka http://localhost:8501. Perintah NLTK mengambil resources bahasa Inggris; internet diperlukan saat pertama kali mengunduh. Aplikasi juga mencoba menyiapkan resource yang dibutuhkan secara otomatis.

Linux/macOS: gunakan `.venv/bin/python` menggantikan path python Windows.

## 3. Penggunaan

- **Deteksi teks**: masukkan ulasan Inggris, tekan Deteksi spoiler. Hasil berisi label, skor, threshold, dan teks setelah preprocessing.
- **Unggah file**: CSV dengan kolom `review_text` atau pilihan kolom teks, atau TXT satu ulasan per baris. Maksimal 1000 ulasan, 20.000 karakter per ulasan dan 5 MB per file. Unduh hasil sebagai CSV.
- **Evaluasi model**: F1, Precision, Recall, Accuracy, PR-AUC, ROC-AUC, metrik lain dan confusion matrix dari data Test asli. Tidak ada evaluasi palsu saat metadata belum tersedia.
- **Metodologi**: alur model dan konfigurasi final.

Model menggunakan preprocessing yang sama dengan notebook 01 serta vectorizer/model yang sudah di-fit; tidak melakukan fit ulang saat inferensi penelitian. Jika score_kind = decision (LinearSVC), skor bukan probabilitas. Prediksi menggunakan threshold_tuned jika tersedia, jika tidak threshold_default. Ulasan kosong atau tanpa term yang dikenal tidak dipaksa diklasifikasikan.

## 4. Pengumpulan GitHub

Buat repository baru di GitHub, misalnya `imdb-spoiler-streamlit`. Ekstrak paket dan letakkan artefak dari notebook sesuai langkah 1. Dari folder aplikasi jalankan:

```bash
git init
git add .
git commit -m "Add IMDb spoiler detection Streamlit prototype"
git branch -M main
git remote add origin https://github.com/USERNAME/imdb-spoiler-streamlit.git
git push -u origin main
```

Ganti USERNAME dengan username GitHub Anda. Pastikan artefak yang boleh dibagikan turut terunggah dan ukuran file sesuai batas GitHub. Jika model terlalu besar, gunakan penyimpanan artefak yang sesuai dan dokumentasikan langkah pengambilannya. Jangan commit token, kredensial atau data pribadi.

Alternatif: pilih Add file > Upload files di repository GitHub dan unggah isi folder aplikasi, termasuk subfolder.

## 5. Deployment opsional melalui Streamlit Community Cloud

1. Masuk ke https://share.streamlit.io/ menggunakan akun yang terhubung ke GitHub.
2. Buat aplikasi dari repository Anda, pilih branch main dan main file path app.py.
3. Pilih versi Python yang kompatibel dengan requirements.txt hasil ekspor.
4. Deploy. Pastikan model dan metadata ikut tersedia di repo. Setelah berjalan, gunakan link aplikasi di laporan/presentasi.

## 6. Pemeriksaan kode

```bash
python -m unittest discover -s tests -v
```

Test memakai model kecil untuk memeriksa keputusan threshold, input kosong/out-of-vocabulary, skor probabilitas dan decision function. Ini bukan uji akurasi pada dataset penelitian. Evaluasi asli diperoleh dari notebook 03.
