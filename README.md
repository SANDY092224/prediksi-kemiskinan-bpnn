# Prediksi Tingkat Kemiskinan Kabupaten/Kota di Indonesia Menggunakan Backpropagation Neural Network (BPNN)

Project ini dikembangkan untuk memenuhi **Tugas Project 3 Mata Kuliah Data Sains** (*Pengembangan Aplikasi Prediksi/Klasifikasi Menggunakan Backpropagation*). Sistem memprediksi **Persentase Penduduk Miskin ($P_0$)** pada tingkat kabupaten/kota di Indonesia berdasarkan indikator modal manusia (*human capital*) dan ketenagakerjaan menggunakan metode **Backpropagation Neural Network (`MLPRegressor`)**.

---

## Fitur Utama Project

1. **Pipeline Data Sains Lengkap (`train.py`)**:
   - *Data cleaning* format numerik lokal (koma desimal dan spasi), penanganan *missing value* (`485` baris kosong dihapus dari `999` baris awal → `514` kabupaten/kota bersih), pemeriksaan duplikat (`0` duplikat), analisis *outlier* berbasis **IQR**, analisis korelasi Pearson, dan standardisasi fitur (`StandardScaler` di dalam `Pipeline` bebas *data leakage*).
   - Pembagian data **70% Training (`359`) – 15% Validation (`77`) – 15% Testing (`78`)**.
   - **3 Eksperimen Konfigurasi BPNN**:
     - `Model 1`: Arsitektur `4-8-1` (1 *hidden layer*, `lr=0.01`, `epoch=300`, `batch=16`) → **Model Terbaik** (`RMSE Val = 5.136%`, `RMSE Test = 5.155%`, `R² Test = 0.577`).
     - `Model 2`: Arsitektur `4-16-8-1` (2 *hidden layer*, `lr=0.01`, `epoch=300`, `batch=16`).
     - `Model 3`: Arsitektur `4-32-16-8-1` (3 *hidden layer*, `lr=0.001`, `epoch=500`, `batch=16`).
2. **Aplikasi Web Interaktif Bertema Monoton (`app.py`)**:
   - Antarmuka **Streamlit** dengan palet warna *warm-slate / stone gray* yang tenang dan nyaman di mata (`.streamlit/config.toml`).
   - Memiliki 4 tab: **Prediksi** (isi otomatis 514 kab/kota atau simulasi manual), **Data & Preprocessing**, **Evaluasi & Eksperimen**, serta **Metodologi & Referensi**.
3. **Pengujian Otomatis & Dokumentasi Lengkap**:
   - Skrip pengujian otomatis `test_app.py` (8 skenario *black-box testing* aplikasi).
   - Laporan lengkap BAB I – BAB V beserta Daftar Pustaka pada `LAPORAN_PROJECT.docx` (format Word siap kumpul dengan gambar tertanam) dan `LAPORAN_PROJECT.md`.
   - Dokumentasi pengujian lengkap pada `DOKUMENTASI_PENGUJIAN.md`.

---

## Struktur Berkas Project

| Berkas | Deskripsi |
| :--- | :--- |
| `Klasifikasi Tingkat Kemiskinan di Indonesia.csv` | Dataset publik indikator sosial-ekonomi 514 kabupaten/kota di Indonesia (BPS / Kaggle). |
| `train.py` | Skrip *preprocessing*, pelatihan 3 eksperimen BPNN, pemilihan model terbaik, dan pembuatan grafik. |
| `app.py` | Aplikasi web prediksi kemiskinan berbasis Streamlit. |
| `test_app.py` | Skrip pengujian fungsional otomatis aplikasi & model (`AppTest`). |
| `.streamlit/config.toml` | Konfigurasi tema warna monoton (*soft slate*) Streamlit. |
| `model.joblib` | Artefak pipeline model BPNN terbaik beserta metadata evaluasi dan *preprocessing*. |
| `statistik_deskriptif.csv` | Statistik deskriptif (`count`, `mean`, `std`, kuartil, `min`, `max`) 514 kab/kota. |
| `analisis_outlier.csv` | Hasil deteksi *outlier* menggunakan metode *Interquartile Range* (IQR). |
| `korelasi_fitur.csv` | Matriks korelasi Pearson antarfitur dan target kemiskinan ($P_0$). |
| `hasil_eksperimen.csv` | Ringkasan metrik evaluasi validasi (`MAE`, `MSE`, `RMSE`, `MAPE`, `R²`) ke-3 eksperimen. |
| `hasil_eksperimen_lengkap.csv` | Perbandingan lengkap metrik validasi, testing, dan *final training loss* ke-3 model. |
| `hasil_pengujian_aplikasi.csv` | Log keluaran 8 skenario pengujian otomatis aplikasi (`TC-01` s.d. `TC-08`). |
| `loss.png`, `aktual_vs_prediksi.png`, `perbandingan_model.png`, `boxplot_fitur.png`, `korelasi_fitur.png`, `arsitektur_bpnn.png` | Grafik visualisasi evaluasi model, eksplorasi data, dan diagram arsitektur jaringan BPNN. |
| `LAPORAN_PROJECT.docx` | Dokumen Microsoft Word laporan akhir lengkap (BAB I s.d. BAB V & Daftar Pustaka) dengan seluruh tabel dan gambar `.png` tertanam. |
| `LAPORAN_PROJECT.md` | Versi Markdown dari laporan akhir lengkap (BAB I s.d. BAB V & Daftar Pustaka). |
| `DOKUMENTASI_PENGUJIAN.md` | Dokumentasi hasil pengujian eksperimen model dan aplikasi. |
| `requirements.txt` | Daftar pustaka Python yang dibutuhkan. |

---

## Cara Instalasi dan Menjalankan Aplikasi

### 1. Instalasi Dependensi
```powershell
pip install -r requirements.txt
```

### 2. Melatih Model & Menghasilkan Evaluasi (Opsional jika `model.joblib` sudah tersedia)
```powershell
python train.py
```

### 3. Menjalankan Aplikasi Web Streamlit
```powershell
streamlit run app.py
```

### 4. Menjalankan Pengujian Otomatis Aplikasi
```powershell
python test_app.py
```
