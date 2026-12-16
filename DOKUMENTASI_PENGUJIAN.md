# Dokumentasi Hasil Pengujian Model BPNN & Aplikasi Prediksi Kemiskinan

Dokumen ini merupakan bagian dari **Produk Akhir (Poin 6: Dokumentasi Hasil Pengujian)** untuk **Project 3 Mata Kuliah Data Sains** (*Pengembangan Aplikasi Prediksi/Klasifikasi Menggunakan Backpropagation*).

Pengujian mencakup dua aspek utama:
1. **Pengujian Eksperimen & Evaluasi Model Backpropagation Neural Network (BPNN)** pada data validasi dan data testing.
2. **Pengujian Fungsional (*Black-Box Testing*) Aplikasi Streamlit** melalui skrip otomatis `test_app.py` (hasil terekam di `hasil_pengujian_aplikasi.csv`).

---

## 1. Lingkungan Pengujian

| Komponen | Spesifikasi |
| :--- | :--- |
| **Bahasa Pemrograman** | Python 3.x |
| **Pustaka Pemodelan** | `scikit-learn` (`MLPRegressor`, `StandardScaler`, `Pipeline`) |
| **Kerangka Aplikasi Web** | `Streamlit` (antarmuka web bertema monoton *warm-slate*) |
| **Dataset Uji** | `Klasifikasi Tingkat Kemiskinan di Indonesia.csv` (514 Kab/Kota bersih dari 999 baris awal) |
| **Pembagian Data** | 70% Training (`359` data), 15% Validation (`77` data), 15% Testing (`78` data), `random_state=42` |

---

## 2. Dokumentasi Pengujian Eksperimen Konfigurasi BPNN

Sesuai ketentuan minimal 3 eksperimen konfigurasi arsitektur dan parameter jaringan, berikut adalah hasil pengujian ketiga model pada **data validasi (`n = 77`)** dan **data testing (`n = 78`)**:

### 2.1 Tabel Hasil Pengujian pada Data Validasi (`hasil_eksperimen.csv`)

| Eksperimen | Arsitektur | Hidden Layer | Hidden Neuron | Learning Rate | Epoch | Batch Size | Training Loss Akhir | MAE (%) | MSE | RMSE (%) | MAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 (Terbaik)** | `4-8-1` | 1 | `8` | `0.01` | `300` | `16` | `11.4517` | **3.9251** | **26.3816** | **5.1363** | **37.8068** | **0.4694** |
| **Model 2** | `4-16-8-1` | 2 | `16-8` | `0.01` | `300` | `16` | `8.5460` | `3.9934` | `27.0764` | `5.2035` | `40.0413` | `0.4554` |
| **Model 3** | `4-32-16-8-1` | 3 | `32-16-8` | `0.001` | `500` | `16` | `6.5681` | `4.5141` | `35.9354` | `5.9946` | `42.0696` | `0.2772` |

### 2.2 Tabel Hasil Pengujian pada Data Testing (`hasil_eksperimen_lengkap.csv`)

| Eksperimen | Arsitektur | MAE Testing (%) | MSE Testing | RMSE Testing (%) | MAPE Testing (%) | R² Testing | Status Pemilihan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model 1** | `4-8-1` | **4.0336** | **26.5750** | **5.1551** | **51.7740** | **0.5775** | **Model Terpilih (Deploy ke Aplikasi)** |
| **Model 2** | `4-16-8-1` | `4.6411` | `35.8930` | `5.9911` | `60.2329` | `0.4293` | Pembanding (indikasi penurunan kemampuan generalisasi) |
| **Model 3** | `4-32-16-8-1` | `4.5781` | `36.0214` | `6.0018` | `59.3365` | `0.4273` | Pembanding (indikasi penurunan kemampuan generalisasi) |

### 2.3 Temuan Pengujian Model
* **Konsistensi Generalisasi:** `Model 1` (`4-8-1`) menunjukkan konsistensi tinggi antara data validasi (`RMSE = 5.1363%`, `R² = 0.4694`) dan data testing (`RMSE = 5.1551%`, `R² = 0.5775` atau `0.577` pada pembulatan 3 desimal).
* **Deteksi Overfitting:** Penambahan lapisan tersembunyi pada `Model 2` (225 parameter) dan `Model 3` (833 parameter) memang menurunkan *training loss* dari `11.45` menjadi `8.55` dan `6.57`, namun justru memperbesar `RMSE` pada data validasi maupun data testing. Hal ini membuktikan bahwa untuk dataset berukuran `359` sampel latih dengan `4` fitur makro, arsitektur `4-8-1` (`49` parameter) merupakan titik keseimbangan (*bias-variance tradeoff*) paling optimal.
* **Analisis Karakteristik MAPE pada Data Kemiskinan Daerah (Bahan Pembahasan BAB IV Laporan):** Nilai `MAPE` pada data testing (`51.7740%`) terlihat cukup besar meskipun simpangan absolut rata-ratanya rendah (`MAE = 4.0336%`, `RMSE = 5.1551%`, dan *Median APE* = `30.19%`). Hal ini wajar secara matematis karena formula $\text{MAPE} = \frac{100\%}{n}\sum \frac{|y_i - \hat{y}_i|}{y_i}$ sangat sensitif terhadap penyebut ($y_i$) yang bernilai kecil mendekati nol:
  * Pada kabupaten/kota dengan tingkat kemiskinan aktual sangat rendah (`P0 < 6%`), seperti **Kota Sawahlunto** (`P0 = 2.38%`, prediksi `8.72%`, selisih `6.34%` → `APE = 266.33%`) atau **Kabupaten Lamandau** (`P0 = 3.56%`, prediksi `13.39%`, selisih `9.83%` → `APE = 276.23%`), rata-rata `MAPE` kelompok ini melonjak hingga **`102.34%`**.
  * Sebaliknya, pada kabupaten/kota dengan tingkat kemiskinan menengah-tinggi (`P0 >= 10%`), rata-rata `MAPE` turun drastis menjadi hanya **`21.24%`**.
  * Sesuai ketentuan evaluasi regresi (*"MAPE, jika sesuai dengan karakteristik data"*), karakteristik sebaran $P_0$ yang mencakup angka mendekati `2%` membuat **`RMSE`**, **`MAE`** (dalam satuan poin persentase kemiskinan), dan **`R²`** lebih tepat dijadikan tolok ukur utama pemilihan model terbaik dibandingkan `MAPE`.

---

## 3. Dokumentasi Pengujian Fungsional Aplikasi (`Black-Box Testing`)

Pengujian aplikasi dilakukan secara terotomasi menggunakan `streamlit.testing.v1.AppTest` pada berkas `test_app.py`. Seluruh hasil terekam pada `hasil_pengujian_aplikasi.csv`.

| ID Uji | Skenario Pengujian | Data Uji / Masukan | Hasil yang Diharapkan | Hasil Aktual | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **TC-01** | Pemuatan artefak `model.joblib` & kelengkapan metadata | File `model.joblib` | Seluruh kunci metadata tersedia & jumlah data bersih = 514 kab/kota | Kunci lengkap = `True`, baris = `514`, model aktif = `Model 1` | **LULUS** |
| **TC-02** | Inisialisasi antarmuka Streamlit & pemuatan 4 tab utama | Akses halaman utama `app.py` | 4 tab (`Prediksi`, `Data & Preprocessing`, `Evaluasi & Eksperimen`, `Metodologi & Referensi`) dirender tanpa *exception* | Jumlah tab = `4`, *exception* = `0` | **LULUS** |
| **TC-03** | Prediksi mode manual menggunakan nilai median nasional | `RLS=8.30`, `UHH=69.97`, `TPT=4.56`, `TPAK=68.95` | Menampilkan persentase prediksi P0 valid (`0%–100%`) dan rata-rata nasional | Prediksi = `9.63%`, Rata-rata = `12.27%` | **LULUS** |
| **TC-04** | Prediksi fitur isi otomatis daerah kemiskinan rendah | `ACEH - Kota Banda Aceh` (`RLS=12.83`, `UHH=71.52`, `TPT=8.94`, `TPAK=63.00`) | Menampilkan prediksi, rata-rata nasional, nilai aktual daerah, dan kategori di bawah rata-rata | Prediksi = `5.84%`, Aktual = `7.61%` (selisih `-1.77%`), Kategori sesuai | **LULUS** |
| **TC-05** | Prediksi fitur isi otomatis daerah kemiskinan tinggi | `PAPUA - Intan Jaya` (`RLS=3.09`, `UHH=65.69`, `TPT=1.43`, `TPAK=75.75`) | Menampilkan prediksi di atas rata-rata nasional serta kategori prioritas intervensi | Prediksi = `43.96%`, Aktual = `41.66%` (selisih `+2.30%`), Kategori sesuai | **LULUS** |
| **TC-06** | Simulasi nilai input di luar rentang historis BPS (uji batas & ekstrapolasi) | Manual: `RLS=15.0` tahun, `UHH=82.0` tahun | Muncul catatan ekstrapolasi dan output tetap terjaga dalam rentang `[0%, 100%]` | Catatan ekstrapolasi muncul = `True`, Prediksi = `0.16%` | **LULUS** |
| **TC-07** | Filter tabel data berdasarkan Provinsi pada Tab Data & Preprocessing | `Provinsi = ACEH` | Menampilkan tepat 23 kabupaten/kota di Provinsi Aceh tanpa *error* | Jumlah baris terfilter = `23` | **LULUS** |
| **TC-08** | Verifikasi tabel 3 eksperimen BPNN & 5 metrik testing pada Tab Evaluasi | Buka Tab `Evaluasi & Eksperimen` | Menampilkan 3 baris eksperimen dan 5 kartu metrik testing (`MAE`, `MSE`, `RMSE`, `MAPE`, `R²`) | Baris eksperimen = `3`, Kartu metrik testing = `5` | **LULUS** |

---

## 4. Cara Menjalankan Ulang Pengujian

Untuk memverifikasi ulang seluruh pelatihan model dan pengujian fungsional aplikasi secara mandiri, jalankan perintah berikut di terminal pada direktori project:

```powershell
# 1. Melatih ulang 3 skenario model BPNN dan memperbarui seluruh CSV & grafik
python train.py

# 2. Menjalankan 8 skenario pengujian otomatis aplikasi Streamlit
python test_app.py
```
