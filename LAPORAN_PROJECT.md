# LAPORAN TUGAS PROJECT 3 MATA KULIAH DATA SAINS
## Pengembangan Aplikasi Prediksi Tingkat Kemiskinan Kabupaten/Kota di Indonesia Menggunakan Backpropagation Neural Network (BPNN)

---

## BAB I – PENDAHULUAN

### 1.1 Latar Belakang
Kemiskinan merupakan persoalan pembangunan multidimensi yang masih menunjukkan ketimpangan lebar antarwilayah di Indonesia. Berdasarkan data Badan Pusat Statistik (BPS), Persentase Penduduk Miskin ($P_0$) pada tingkat kabupaten/kota bervariasi secara ekstrem, mulai dari daerah perkotaan dengan tingkat kemiskinan sangat rendah seperti Kota Sawahlunto ($2,38\%$) hingga kabupaten tertinggal di wilayah timur Indonesia seperti Kabupaten Intan Jaya ($41,66\%$), dengan rata-rata kabupaten/kota nasional sebesar $12,27\%$.

Tingkat kemiskinan daerah sangat dipengaruhi oleh kualitas modal manusia (*human capital*)—khususnya pendidikan dan kesehatan—serta dinamika pasar tenaga kerja. Namun, interaksi antarindikator tersebut di Indonesia tidak selalu bersifat linear sederhana. Di banyak kabupaten bercorak agraris dan perdesaan, tingkat partisipasi kerja penduduk justru sangat tinggi karena masyarakat bekerja di sektor informal berproduktivitas rendah (*working poor*), sehingga angka pengangguran terbuka tampak rendah tetapi persentase penduduk miskin tetap tinggi.

Metode **Backpropagation Neural Network (BPNN)** memiliki kemampuan memodelkan hubungan non-linear yang kompleks melalui lapisan tersembunyi (*hidden layer*) dan penyesuaian bobot berbasis perambatan balik galat (*error backpropagation*). Oleh karena itu, pengembangan model prediksi tingkat kemiskinan kabupaten/kota berbasis BPNN yang diintegrasikan ke dalam aplikasi web interaktif sangat relevan sebagai instrumen pendukung analisis kebijakan pembangunan daerah berbasis data.

### 1.2 Rumusan Masalah
1. Bagaimana merancang dan memilih fitur indikator modal manusia dan ketenagakerjaan yang memiliki landasan referensi ilmiah kuat serta melakukan *preprocessing* data untuk pemodelan tingkat kemiskinan kabupaten/kota di Indonesia?
2. Bagaimana pengaruh variasi konfigurasi arsitektur *Backpropagation Neural Network* (jumlah *hidden layer*, jumlah neuron, *learning rate*, dan *epoch*) terhadap kinerja prediksi Persentase Penduduk Miskin ($P_0$)?
3. Konfigurasi model BPNN manakah yang memberikan performa generalisasi terbaik berdasarkan metrik evaluasi regresi (`MAE`, `MSE`, `RMSE`, `R²`, dan analisis karakteristik `MAPE`)?
4. Bagaimana mengimplementasikan model BPNN terbaik ke dalam aplikasi web sederhana yang mudah digunakan untuk simulasi dan prediksi tingkat kemiskinan daerah?

### 1.3 Tujuan
1. Mengidentifikasi permasalahan ketimpangan kemiskinan daerah serta menyiapkan dataset publik BPS (`514` kabupaten/kota) beserta fitur-fitur relevan yang didukung referensi ilmiah.
2. Melaksanakan tahapan *data preprocessing* numerik secara sistematis dan bebas kebocoran data (*data leakage*), meliputi pembersihan format angka, penanganan *missing value*, pemeriksaan duplikat, analisis *outlier* berbasis IQR, pembagian data (`70%` *training*, `15%` *validation*, `15%` *testing*), dan standardisasi fitur (`StandardScaler`).
3. Membangun, melatih, dan membandingkan minimal 3 skenario konfigurasi arsitektur BPNN untuk menentukan model terbaik.
4. Mengembangkan aplikasi prediksi berbasis web menggunakan **Streamlit** serta menyusun dokumentasi pengujian dan analisis hasil evaluasi secara menyeluruh.

### 1.4 Manfaat
* **Bagi Pemerintah Daerah & Bappeda:** Menyediakan alat bantu simulasi berbasis data untuk mengestimasi sensitivitas tingkat kemiskinan wilayah terhadap perubahan indikator pendidikan (`RLS`), kesehatan (`UHH`), dan ketenagakerjaan (`TPT`, `TPAK`).
* **Bagi Peneliti & Akademisi:** Memberikan rujukan empiris penerapan *Backpropagation Neural Network* pada data sosial-ekonomi lintas kabupaten/kota di Indonesia, termasuk kajian *bias-variance tradeoff* (*overfitting*) pada dataset tabular berukuran menengah.
* **Bagi Mahasiswa:** Mengintegrasikan siklus lengkap Data Sains mulai dari perumusan masalah, seleksi fitur berbasis literatur, *preprocessing*, eksperimen pemodelan BPNN, evaluasi metrik regresi, hingga *deployment* aplikasi.

---

## BAB II – TINJAUAN PUSTAKA

### 2.1 Data Science
Data Sains (*Data Science*) adalah disiplin interdisipliner yang memadukan statistika, ilmu komputer, pemelajaran mesin, dan pengetahuan domain (*domain knowledge*) untuk mengekstraksi pola serta wawasan yang dapat ditindaklanjuti dari data. Siklus kerja Data Sains mencakup tahapan terstruktur mulai dari pemahaman masalah (*business/problem understanding*), pengumpulan dan pemahaman data (*data understanding*), persiapan data (*data preprocessing*), pemodelan (*modeling*), evaluasi (*evaluation*), hingga implementasi (*deployment*).

### 2.2 Machine Learning
*Machine Learning* (Pemelajaran Mesin) merupakan cabang kecerdasan buatan yang memungkinkan sistem komputer mempelajari pola dari data historis tanpa diprogram secara eksplisit menggunakan aturan statis. Dalam kategori *supervised learning* (pemelajaran terawasi), model dilatih menggunakan pasangan fitur masukan ($X$) dan target keluaran ($y$). Apabila variabel target berupa nilai numerik kontinu—seperti Persentase Penduduk Miskin ($P_0$) dalam satuan persen—maka permasalahan tersebut dikategorikan sebagai tugas **prediksi/regresi**.

### 2.3 Backpropagation Neural Network
*Backpropagation Neural Network* (BPNN) adalah algoritma pelatihan terawasi pada jaringan saraf tiruan berlapis banyak (*Multi-Layer Perceptron* / MLP) yang diperkenalkan secara luas oleh Rumelhart, Hinton, dan Williams (1986). Arsitektur BPNN terdiri atas tiga komponen lapisan:
1. **Input Layer:** Menerima vektor fitur masukan yang telah dinormalisasi/distandardisasi.
2. **Hidden Layer:** Satu atau lebih lapisan tersembunyi yang mentransformasikan kombinasi linear bobot dan bias menggunakan fungsi aktivasi non-linear seperti *Rectified Linear Unit* ($\text{ReLU}(z) = \max(0, z)$).
3. **Output Layer:** Menghasilkan nilai estimasi akhir (menggunakan fungsi aktivasi linear/identitas $f(z) = z$ untuk tugas regresi kontinu).

Proses pelatihan BPNN berlangsung secara iteratif dalam dua fase pada setiap *epoch*: (a) *forward pass* untuk menghitung nilai prediksi dan fungsi kerugian (*squared error loss*), serta (b) *backward pass* untuk menghitung gradien galat terhadap setiap bobot jaringan menggunakan aturan rantai (*chain rule*) dan memperbarui bobot melalui algoritma optimisasi seperti **Adam** (*Adaptive Moment Estimation*).

### 2.4 Permasalahan/Domain yang Diteliti
Kemiskinan di Indonesia diukur oleh BPS menggunakan pendekatan kebutuhan dasar (*basic needs approach*). Indikator makro utama yang digunakan adalah *Headcount Index* atau **Persentase Penduduk Miskin ($P_0$)**, yaitu proporsi penduduk yang memiliki rata-rata pengeluaran per kapita per bulan di bawah Garis Kemiskinan. Keragaman struktur geografis dan ekonomi antar-514 kabupaten/kota menyebabkan adanya interaksi non-linear antara capaian pembangunan manusia dan penyerapan tenaga kerja terhadap nilai $P_0$.

### 2.5 Dataset
Dataset yang digunakan adalah dataset publik **"Klasifikasi Tingkat Kemiskinan di Indonesia"** yang bersumber dari publikasi resmi indikator sosial-ekonomi **Badan Pusat Statistik (BPS) Republik Indonesia** tahun 2021 dan dipublikasikan secara terbuka melalui repositori Kaggle (`https://www.kaggle.com/datasets/ermila/klasifikasi-tingkat-kemiskinan-di-indonesia`). Dataset mencakup seluruh **514 kabupaten/kota** di 34 provinsi di Indonesia.

### 2.6 Fitur yang Digunakan
Pemilihan keempat fitur input didasarkan pada teori ekonomi pembangunan dan hasil penelitian ilmiah terdahulu:

1. **Rata-rata Lama Sekolah / RLS (`rls`, satuan: tahun)**
   * *Definisi:* Rata-rata jumlah tahun yang dihabiskan oleh penduduk berusia 15 tahun ke atas untuk menempuh semua jenis pendidikan formal.
   * *Alasan & Referensi Pendukung:* Berdasarkan *Human Capital Theory* (**Becker, 1993**) serta studi empiris **Utami & Faizin (2025)** dalam *Elastisitas: Jurnal Ekonomi Pembangunan* dan **Samudra & Wahed (2023)** dalam *Journal of Economics and Business UBS*, peningkatan RLS memperbesar keterampilan dan daya tawar upah pekerja sehingga berpengaruh negatif signifikan terhadap tingkat kemiskinan kabupaten/kota.
2. **Umur Harapan Hidup / UHH (`uhh`, satuan: tahun)**
   * *Definisi:* Rata-rata perkiraan lama hidup (dalam tahun) yang dapat dicapai oleh bayi baru lahir pada suatu wilayah dengan asumsi pola mortalitas tidak berubah.
   * *Alasan & Referensi Pendukung:* Berdasarkan penelitian **Utami & Faizin (2025)** dan **Samudra & Wahed (2023)** serta pedoman komponen kesehatan BPS, derajat kesehatan dan gizi masyarakat yang direpresentasikan oleh UHH menentukan kapasitas fisik serta produktivitas ekonomi penduduk usia kerja dalam keluar dari jebakan kemiskinan.
3. **Tingkat Pengangguran Terbuka / TPT (`tpt`, satuan: %)**
   * *Definisi:* Persentase jumlah pengangguran terhadap total angkatan kerja pada suatu kabupaten/kota.
   * *Alasan & Referensi Pendukung:* Berdasarkan penelitian **Utami & Faizin (2025)** mengenai determinan kemiskinan kabupaten/kota, ketiadaan pekerjaan formal maupun informal menghilangkan sumber pendapatan rumah tangga, sekaligus menangkap karakteristik kontras antara pasar kerja perkotaan dan perdesaan.
4. **Tingkat Partisipasi Angkatan Kerja / TPAK (`tpak`, satuan: %)**
   * *Definisi:* Persentase penduduk usia kerja (15 tahun ke atas) yang aktif secara ekonomi dalam angkatan kerja.
   * *Alasan & Referensi Pendukung:* Berdasarkan penelitian **Fitria & Novita (2024)** pada *Journal Transformation of Mandalika* dan **Amin & Marta (2026)** pada *Jurnal Kajian Ekonomi dan Pembangunan*, variabel TPAK krusial untuk menangkap fenomena *working poor* di daerah tertinggal/agraris, di mana partisipasi kerja masyarakat sangat tinggi pada sektor subsisten berupah rendah namun tingkat kemiskinan tetap tinggi. Pola non-linear antara TPT, TPAK, dan kemiskinan inilah yang menjadi alasan kuat penggunaan model BPNN.

### 2.7 Penelitian Terdahulu
* **Mulyani (2016)** dalam *Jurnal Techno Nusa Mandiri* menerapkan jaringan saraf tiruan *Backpropagation* untuk memprediksi angka kemiskinan di Indonesia dan membuktikan bahwa variasi arsitektur neuron tersembunyi serta *learning rate* menentukan kecepatan konvergensi dan ketepatan prediksi.
* **Wanto (2018)** dalam jurnal *KLIK (Kumpulan Jurnal Ilmu Komputer)* menguji optimisasi parameter BPNN pada prediksi persentase penduduk miskin di Indonesia dan menunjukkan bahwa jaringan berlapis dengan pembagian data latih-uji yang terukur mampu memetakan pola indikator makroekonomi secara akurat.
* **Samudra & Wahed (2023)** serta **Utami & Faizin (2025)** menegaskan signifikansi indikator komponen modal manusia (`RLS`, `UHH`) dan pengangguran (`TPT`) terhadap variasi tingkat kemiskinan antardaerah di Indonesia.
* **Fitria & Novita (2024)** serta **Amin & Marta (2026)** membuktikan keterkaitan antara `TPAK`, struktur lapangan kerja daerah, dan tingkat kemiskinan wilayah.

---

## BAB III – METODOLOGI

### 3.1 Tahapan Penelitian
Alur pengerjaan project mengikuti metodologi Data Sains secara berurutan:
`Identifikasi Masalah` → `Pengumpulan Data BPS/Kaggle` → `Seleksi Fitur Berbasis Referensi` → `Data Preprocessing & Analisis Outlier` → `Pembagian Data (70/15/15)` → `Pelatihan 3 Eksperimen BPNN` → `Evaluasi & Pemilihan Model Terbaik` → `Implementasi & Pengujian Aplikasi Streamlit` → `Analisis Hasil`.

### 3.2 Sumber Data
Data diperoleh dari dataset publik **Klasifikasi Tingkat Kemiskinan di Indonesia** (`Klasifikasi Tingkat Kemiskinan di Indonesia.csv`) yang dikompilasi dari data resmi **Badan Pusat Statistik (BPS) RI** periode publikasi tahun **2021** pada tautan `https://www.kaggle.com/datasets/ermila/klasifikasi-tingkat-kemiskinan-di-indonesia`.

### 3.3 Deskripsi Dataset
Berkas CSV mentah berformat pemisah titik-koma (`;`) dengan `999` baris data (`514` baris data kabupaten/kota valid dan `485` baris kosong pada akhir berkas) serta `13` kolom atribut:
1. `Provinsi` (teks identitas provinsi)
2. `Kab/Kota` (teks identitas kabupaten/kota)
3. `Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)` → **Variabel Target ($y$)**
4. `Rata-rata Lama Sekolah Penduduk 15+ (Tahun)` → **Fitur Input 1 (`rls`)**
5. `Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)`
6. `Indeks Pembangunan Manusia`
7. `Umur Harapan Hidup (Tahun)` → **Fitur Input 2 (`uhh`)**
8. `Persentase rumah tangga yang memiliki akses terhadap sanitasi layak`
9. `Persentase rumah tangga yang memiliki akses terhadap air minum layak`
10. `Tingkat Pengangguran Terbuka` → **Fitur Input 3 (`tpt`)**
11. `Tingkat Partisipasi Angkatan Kerja` → **Fitur Input 4 (`tpak`)**
12. `PDRB atas Dasar Harga Konstan menurut Pengeluaran (Rupiah)`
13. `Klasifikasi Kemiskinan` (label biner `0`/`1`)

### 3.4 Pemilihan Fitur
Empat fitur numerik dipilih sebagai prediktor (`rls`, `uhh`, `tpt`, `tpak`) untuk memprediksi target kontinu `Persentase Penduduk Miskin (P0)`. Alasan metodologis tidak dimasukkannya kolom sisanya adalah:
* **Pencegahan *Target Leakage*:** Kolom `Klasifikasi Kemiskinan` adalah label biner yang diturunkan langsung dari ambang batas nilai $P_0$, sehingga wajib dibuang agar tidak membocorkan target.
* **Pencegahan Multikolinearitas Struktural:** `Indeks Pembangunan Manusia (IPM)` secara matematis dihitung langsung oleh BPS dari indeks `RLS`, `UHH`, dan pengeluaran per kapita, sehingga penyertaannya bersama `RLS` dan `UHH` menimbulkan redudansi struktural.
* **Fokus Domain Kebijakan SDM & Pasar Kerja:** Kolom `Pengeluaran per Kapita`, `PDRB`, `Sanitasi`, dan `Air Minum` dikeluarkan agar model secara spesifik mengukur daya penjelas kualitas SDM (pendidikan & kesehatan) serta pasar tenaga kerja proporsional terhadap kemiskinan daerah.

### 3.5 Preprocessing
Tahapan *preprocessing* pada data numerik diimplementasikan dalam `train.py`:
1. **Data Cleaning:** Menghapus spasi berlebih (`strip()`) dan mengonversi tanda pemisah desimal lokal Indonesia dari koma (`,`) menjadi titik (`.`) sebelum dikonversi menjadi tipe numerik `float`.
2. **Penanganan *Missing Value*:** Mendeteksi nilai kosong (`NaN`) per kolom dan menghapus `485` baris kosong di bagian bawah CSV menggunakan `dropna()`, menghasilkan `514` baris kabupaten/kota utuh.
3. **Penanganan Data Duplikat:** Memeriksa duplikasi observasi dengan `duplicated()` dan `drop_duplicates()` (ditemukan `0` baris duplikat).
4. **Encoding Data Kategorikal:** Tidak diperlukan pada matriks fitur $X$ karena seluruh fitur terpilih (`rls`, `uhh`, `tpt`, `tpak`) maupun target $y$ (`miskin`) telah bertipe numerik kontinu. Kolom teks `Provinsi` dan `Kab/Kota` disimpan terpisah sebagai metadata pencarian wilayah pada antarmuka aplikasi.
5. **Analisis & Penanganan *Outlier*:** Deteksi *outlier* dilakukan menggunakan metode *Interquartile Range* ($\text{IQR} = Q_3 - Q_1$, dengan batas bawah $Q_1 - 1,5 \times \text{IQR}$ dan batas atas $Q_3 + 1,5 \times \text{IQR}$). Nilai ekstrem **dipertahankan** karena merupakan fakta statistik resmi BPS dari wilayah dengan kondisi sosio-ekonomi riil yang ekstrem (seperti kabupaten di Papua dengan $P_0 > 35\%$ atau kota besar dengan $\text{RLS} > 12$ tahun), bukan kesalahan pencatatan.
6. **Standardisasi Fitur:** Seluruh fitur input memiliki skala satuan berbeda (`RLS` sekitar `1–13` tahun, sedangkan `UHH` dan `TPAK` berkisar `55–98`). Oleh sebab itu dilakukan standardisasi *z-score* ($z = \frac{x - \mu}{\sigma}$) menggunakan `StandardScaler` yang dibungkus di dalam `sklearn.pipeline.Pipeline`, sehingga parameter rata-rata ($\mu$) dan simpangan baku ($\sigma$) hanya dihitung dari **data training** (mencegah *data leakage* ke data validasi dan testing).

### 3.6 Pembagian Data
Dataset bersih berjumlah `514` kabupaten/kota dibagi secara acak terkontrol (`random_state = 42`) menggunakan skema **70% Training – 15% Validation – 15% Testing**:
* **Data Training (`70%`):** `359` kabupaten/kota (untuk melatih bobot jaringan BPNN dan *fitting* `StandardScaler`).
* **Data Validation (`15%`):** `77` kabupaten/kota (untuk membandingkan ke-3 skenario eksperimen dan memilih model terbaik).
* **Data Testing (`15%`):** `78` kabupaten/kota (untuk mengukur kemampuan generalisasi akhir dari model terpilih secara objektif).
* Data testing digunakan untuk mengevaluasi kemampuan generalisasi model terhadap data yang tidak digunakan selama proses pelatihan maupun pemilihan model. Ketiga konfigurasi BPNN dievaluasi menggunakan data testing untuk memperoleh nilai `MAE`, `MSE`, `RMSE`, `MAPE`, dan `R²`. Namun, penentuan model terbaik tetap didasarkan pada nilai `RMSE` terkecil pada data validasi, bukan pada hasil testing. Berdasarkan hasil validasi, `Model 1` dipilih sebagai model terbaik. Selanjutnya, hasil evaluasi pada data testing digunakan sebagai pengukuran akhir performa model dan sebagai bahan analisis perbandingan ketiga konfigurasi.

### 3.7 Perancangan Arsitektur BPNN
Jaringan dirancang menggunakan arsitektur *feed-forward Multi-Layer Perceptron* dengan pelatihan *Backpropagation* (`MLPRegressor`):
* **Alur Lapisan:** `Input Layer (4 fitur)` → `Hidden Layer 1..k (ReLU)` → `Output Layer (1 output Linear)`.
* Tiga variasi kedalaman jaringan diuji:
  * **Arsitektur 1 (`4-8-1`):** `4` fitur → `8` neuron → `1` output (`49` parameter bobot & bias).
  * **Arsitektur 2 (`4-16-8-1`):** `4` fitur → `16` neuron → `8` neuron → `1` output (`225` parameter bobot & bias).
  * **Arsitektur 3 (`4-32-16-8-1`):** `4` fitur → `32` neuron → `16` neuron → `8` neuron → `1` output (`833` parameter bobot & bias).

![Diagram Arsitektur BPNN Terbaik Model 1](arsitektur_bpnn.png)

### 3.8 Parameter Model
* **Jumlah Input Neuron:** `4` (`rls`, `uhh`, `tpt`, `tpak`)
* **Jumlah Hidden Layer:** Variasi `1`, `2`, dan `3` *hidden layer*
* **Jumlah Neuron Setiap Hidden Layer:** `(8)`, `(16, 8)`, dan `(32, 16, 8)`
* **Fungsi Aktivasi Hidden Layer:** `ReLU` (*Rectified Linear Unit*)
* **Jumlah Output Neuron:** `1` (`Persentase Penduduk Miskin / P0`)
* **Fungsi Aktivasi Output:** `Identity / Linear` ($f(x) = x$)
* **Optimizer:** `Adam` (`solver="adam"` pada pustaka `scikit-learn`)
* **Batch Size:** `16`
* **Learning Rate (`learning_rate_init`):** `0.01` dan `0.001`
* **Epoch (`max_iter`):** `300` dan `500` (disertai `n_iter_no_change = epoch` agar kurva pelatihan terekam penuh hingga *epoch* maksimum)
* **Parameter Lain:** Regularisasi L2 `alpha = 0.0001` (bawaan) dan `random_state = 42` untuk reprodusibilitas.

### 3.9 Skenario Eksperimen
Sesuai ketentuan minimal 3 eksperimen konfigurasi, skenario yang dijalankan dirangkum pada tabel berikut:

| Eksperimen | Arsitektur Jaringan | Jumlah Hidden Layer | Hidden Neuron | Learning Rate | Epoch | Batch Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | `4-8-1` | 1 | `8` | `0.01` | `300` | `16` |
| **Model 2** | `4-16-8-1` | 2 | `16-8` | `0.01` | `300` | `16` |
| **Model 3** | `4-32-16-8-1` | 3 | `32-16-8` | `0.001` | `500` | `16` |

### 3.10 Metode Evaluasi
Karena permasalahan merupakan **prediksi/regresi**, kinerja model diukur menggunakan lima metrik evaluasi standar:
1. **Mean Absolute Error (`MAE`):** $\frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|$ (rata-rata selisih mutlak dalam poin persentase kemiskinan).
2. **Mean Squared Error (`MSE`):** $\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2$ (rata-rata kuadrat galat yang memberikan penalti lebih besar pada simpangan ekstrem).
3. **Root Mean Squared Error (`RMSE`):** $\sqrt{\text{MSE}}$ (akar kuadrat MSE dalam satuan persen $P_0$; digunakan sebagai **kriteria utama pemilihan model terbaik pada data validasi**).
4. **Koefisien Determinasi (`R²`):** $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ (proporsi varians tingkat kemiskinan yang mampu dijelaskan oleh model).
5. **Mean Absolute Percentage Error (`MAPE`):** $\frac{100\%}{n}\sum_{i=1}^{n} \frac{|y_i - \hat{y}_i|}{|y_i|}$ (disertakan bersama analisis kesesuaiannya terhadap karakteristik data yang memiliki nilai $P_0$ kecil mendekati nol).

### 3.11 Perancangan Aplikasi
Aplikasi dibangun menggunakan kerangka kerja **Streamlit** (`app.py`) dengan tema visual *warm-slate* (`#F3F4F6` / `#FAFBFB` / `#3E4C59`) yang bersih, rendah silau (*low-glare*), dan terbagi menjadi 4 tab fungsional:
1. **Tab Prediksi:** Menyediakan fitur pilih otomatis (*auto-fill*) untuk `514` kabupaten/kota maupun input simulasi manual untuk ke-4 fitur, peringatan otomatis saat input berada di luar rentang historis BPS (*ekstrapolasi*), tombol eksekusi prediksi, kartu metrik hasil estimasi $P_0$ beserta selisih terhadap rata-rata nasional dan nilai aktual BPS, serta rekomendasi kategori prioritas intervensi.
2. **Tab Data & Preprocessing:** Menampilkan metrik ringkasan *preprocessing*, tabel data interaktif dengan filter provinsi, statistik deskriptif, tabel deteksi *outlier* IQR, grafik *boxplot*, matriks korelasi, dan grafik 10 wilayah dengan $P_0$ tertinggi.
3. **Tab Evaluasi & Eksperimen:** Menampilkan tabel perbandingan ke-3 eksperimen BPNN, kartu skor 5 metrik testing model terbaik, grafik perbandingan model, kurva *training loss*, diagram pencar aktual vs prediksi, dan kesimpulan analisis model.
4. **Tab Metodologi & Referensi:** Memuat dokumentasi rumusan masalah, sumber dataset, penjelasan dan referensi jurnal setiap fitur, serta spesifikasi arsitektur BPNN.

---

## BAB IV – HASIL DAN PEMBAHASAN

### 4.1 Hasil Data Understanding
Berdasarkan `514` data kabupaten/kota bersih (`statistik_deskriptif.csv`), distribusi kelima variabel menunjukkan keragaman kondisi sosial-ekonomi yang luas di Indonesia:

| Statistik | RLS (Tahun) | UHH (Tahun) | TPT (%) | TPAK (%) | Kemiskinan P0 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Jumlah Data (`count`)** | `514` | `514` | `514` | `514` | `514` |
| **Rata-rata (`mean`)** | `8.437` | `69.657` | `5.059` | `69.464` | `12.273` |
| **Simpangan Baku (`std`)** | `1.631` | `3.447` | `2.637` | `6.396` | `7.459` |
| **Minimum (`min`)** | `1.420` | `55.430` | `0.000` | `56.390` | `2.380` |
| **Kuartil 1 (`25%`)** | `7.510` | `67.388` | `3.180` | `65.070` | `7.150` |
| **Median (`50%`)** | `8.305` | `69.975` | `4.565` | `68.955` | `10.455` |
| **Kuartil 3 (`75%`)** | `9.338` | `72.042` | `6.530` | `72.342` | `14.888` |
| **Maksimum (`max`)** | `12.830` | `77.730` | `13.370` | `97.930` | `41.660` |

Analisis korelasi linear Pearson (`korelasi_fitur.csv` dan `korelasi_fitur.png`) terhadap target `Persentase Penduduk Miskin (P0)` menunjukkan:
* `RLS` berkorelasi negatif kuat terhadap kemiskinan ($r = -0,544$): semakin tinggi rata-rata lama sekolah suatu daerah, semakin rendah tingkat kemiskinannya.
* `UHH` berkorelasi negatif kuat terhadap kemiskinan ($r = -0,541$): semakin tinggi derajat kesehatan masyarakat, semakin rendah tingkat kemiskinan.
* `TPT` berkorelasi negatif moderat ($r = -0,401$) dan `TPAK` berkorelasi positif moderat ($r = +0,462$) secara lintas-wilayah. Temuan ini mengonfirmasi fenomena struktural pasar kerja di Indonesia: daerah perkotaan maju memiliki TPT tercatat lebih tinggi namun kemiskinan rendah, sedangkan kabupaten tertinggal/agraris memiliki TPAK sangat tinggi di sektor informal subsisten dengan tingkat kemiskinan tinggi (*working poor*).

![Matriks Korelasi Fitur dan Target Kemiskinan](korelasi_fitur.png)

### 4.2 Hasil Preprocessing
1. **Pembersihan & Validasi Data:** Dari `999` baris awal pada berkas CSV, teridentifikasi `485` baris kosong (`missing value`) pada seluruh kolom di bagian akhir tabel dan `0` baris duplikat. Setelah pembersihan, diperoleh `514` baris data kabupaten/kota yang valid 100%.
2. **Deteksi *Outlier* (Metode IQR):** Hasil perhitungan batas kuartil (`analisis_outlier.csv` dan `boxplot_fitur.png`) adalah sebagai berikut:

| Variabel | Q1 | Q3 | IQR | Batas Bawah | Batas Atas | Jumlah Outlier | Persentase Outlier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rls`** | `7.5100` | `9.3375` | `1.8275` | `4.7687` | `12.0788` | `14` | `2.72%` |
| **`uhh`** | `67.3875` | `72.0425` | `4.6550` | `60.4050` | `79.0250` | `8` | `1.56%` |
| **`tpt`** | `3.1800` | `6.5300` | `3.3500` | `-1.8450` | `11.5550` | `12` | `2.33%` |
| **`tpak`** | `65.0700` | `72.3425` | `7.2725` | `54.1612` | `83.2513` | `20` | `3.89%` |
| **`miskin` ($P_0$)** | `7.1500` | `14.8875` | `7.7375` | `-4.4563` | `26.4938` | `36` | `7.00%` |

Seluruh *outlier* tersebut merupakan data riil kabupaten/kota dengan karakteristik ekstrem (misalnya kabupaten-kabupaten di Papua dan Papua Barat yang memiliki $P_0 > 26,49\%$ serta $\text{RLS} < 4,77$ tahun), sehingga tetap dipertahankan agar model mampu mengenali wilayah berkemiskinan ekstrem.

![Boxplot Distribusi Variabel dan Deteksi Outlier](boxplot_fitur.png)

3. **Pembagian Data & Parameter `StandardScaler`:** Dataset terbagi menjadi `359` data *training*, `77` data *validation*, dan `78` data *testing*. Parameter `StandardScaler` yang di-*fit* pada data *training* adalah:
   * `Mean`: `rls = 8.4323`, `uhh = 69.6243`, `tpt = 5.1867`, `tpak = 69.3594`
   * `Std`: `rls = 1.5451`, `uhh = 3.2950`, `tpt = 2.6191`, `tpak = 6.1954`

### 4.3 Hasil Training
Ketiga konfigurasi BPNN dilatih pada `359` data *training*. Sebagaimana terlihat pada grafik konvergensi `loss.png`, nilai *training loss* (*Squared Error / 2*) turun tajam pada 25 *epoch* pertama dan melandai secara stabil hingga akhir pelatihan:
* **Model 1 (`4-8-1`, `lr=0.01`, `300` epoch):** *Final training loss* = `11.4517`.
* **Model 2 (`4-16-8-1`, `lr=0.01`, `300` epoch):** *Final training loss* = `8.5460`.
* **Model 3 (`4-32-16-8-1`, `lr=0.001`, `500` epoch):** *Final training loss* = `6.5681`.

![Kurva Loss Training Eksperimen BPNN](loss.png)

### 4.4 Hasil Eksperimen Model
Hasil pengujian ke-3 skenario eksperimen pada **data validasi (`n = 77`)** dan **data testing (`n = 78`)** terekam pada `hasil_eksperimen.csv` serta `hasil_eksperimen_lengkap.csv`:

**Tabel Evaluasi pada Data Validasi (`n = 77`):**

| Eksperimen | Arsitektur | LR | Epoch | Batch | MAE (%) | MSE | RMSE (%) | MAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 (Terbaik)** | `4-8-1` | `0.01` | `300` | `16` | **3.9251** | **26.3816** | **5.1363** | **37.8068** | **0.4694** |
| **Model 2** | `4-16-8-1` | `0.01` | `300` | `16` | `3.9934` | `27.0764` | `5.2035` | `40.0413` | `0.4554` |
| **Model 3** | `4-32-16-8-1` | `0.001` | `500` | `16` | `4.5141` | `35.9354` | `5.9946` | `42.0696` | `0.2772` |

**Tabel Evaluasi pada Data Testing (`n = 78`):**

| Eksperimen | Arsitektur | MAE Testing (%) | MSE Testing | RMSE Testing (%) | MAPE Testing (%) | R² Testing |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 (Terbaik)** | `4-8-1` | **4.0336** | **26.5750** | **5.1551** | **51.7740** | **0.5775** (`0.577`) |
| **Model 2** | `4-16-8-1` | `4.6411` | `35.8930` | `5.9911` | `60.2329` | `0.4293` (`0.429`) |
| **Model 3** | `4-32-16-8-1` | `4.5781` | `36.0214` | `6.0018` | `59.3365` | `0.4273` (`0.427`) |

### 4.5 Evaluasi Model
**Model 1 (`4-8-1`)** terpilih sebagai model terbaik dan diuji pada `78` kabupaten/kota data *testing* yang belum pernah dilihat selama pelatihan maupun seleksi model, menghasilkan:
* **`MAE` = `4.034%` (`4.0336%`):** Rata-rata prediksi model hanya menyimpang sekitar `4,03` poin persentase dari angka kemiskinan aktual BPS pada rentang target `2,38%–41,66%`.
* **`MSE` = `26.575` (`26.5750`)** dan **`RMSE` = `5.155%` (`5.1551%`):** Nilai `RMSE` testing (`5.155%`) relatif konsisten dengan `RMSE` validasi (`5.136%`). Hal ini menunjukkan bahwa performa `Model 1` pada kedua kelompok data tersebut relatif stabil dan tidak menunjukkan indikasi penurunan kemampuan generalisasi yang berarti.
* **`R²` = `0.577` (`0.5775`):** Sebesar **57,75%** variasi tingkat kemiskinan kabupaten/kota pada data testing mampu dijelaskan hanya oleh 4 indikator modal manusia dan ketenagakerjaan (`RLS`, `UHH`, `TPT`, `TPAK`). Sebaran titik pada grafik `aktual_vs_prediksi.png` mengikuti garis diagonal ideal $y = x$ dengan baik dari wilayah berkemiskinan rendah hingga tinggi.

![Aktual vs Prediksi Data Testing Model 1](aktual_vs_prediksi.png)

**Pembahasan Khusus Karakteristik Metrik `MAPE` pada Data Kemiskinan Daerah:**
Walaupun `MAE` rendah (`4.034%`), nilai `MAPE` pada data testing tercatat sebesar **`51.774%`** (`51.7740%`), sedangkan *Median Absolute Percentage Error* (`MdAPE`) berada pada `30.19%`. Secara matematis, tingginya `MAPE` ini sangat wajar dan disebabkan oleh karakteristik sebaran data kemiskinan daerah yang memiliki nilai aktual ($y_i$) kecil mendekati nol pada rumus $\text{MAPE} = \frac{100\%}{n}\sum \frac{|y_i - \hat{y}_i|}{y_i}$:
* Pada kelompok kabupaten/kota makmur dengan tingkat kemiskinan sangat rendah (`P0 < 6%`), pembagi $y_i$ yang kecil membuat selisih beberapa poin persentase saja menghasilkan persentase galat relatif yang sangat besar—contohnya pada data testing **Kota Sawahlunto** ($P_0 \text{ aktual} = 2,38\%$, prediksi $= 8,72\%$, selisih absolut hanya $6,34\%$ tetapi menghasilkan $\text{APE} = 266,33\%$) atau **Kabupaten Lamandau** ($P_0 \text{ aktual} = 3,56\%$, prediksi $= 13,39\%$, menghasilkan $\text{APE} = 276,23\%$). Rata-rata `MAPE` khusus wilayah dengan `P0 < 6%` mencapai **`102.34%`**.
* Sebaliknya, pada kabupaten/kota dengan tingkat kemiskinan menengah hingga tinggi (`P0 >= 10%`), rata-rata `MAPE` turun tajam menjadi hanya **`21.24%`**.
* Sesuai catatan evaluasi regresi bahwa `MAPE` digunakan dengan memperhatikan kesesuaian karakteristik data, maka untuk target yang sudah berbentuk satuan persentase ($P_0$) dengan observasi mendekati `2%`, metrik **`RMSE`**, **`MAE`** (dalam poin persentase langsung), dan **`R²`** merupakan indikator evaluasi utama yang jauh lebih proporsional dan bebas bias pembagi kecil.

### 4.6 Perbandingan Model
Grafik `perbandingan_model.png` memperlihatkan perbandingan langsung `RMSE` dan `R²` ketiga model pada data validasi:

![Perbandingan RMSE dan R2 Validasi Ketiga Model](perbandingan_model.png)

1. **Model 1 (`4-8-1`, `49` parameter):** Unggul konsisten di seluruh metrik baik pada data validasi (`RMSE = 5.136%`, `R² = 0.469`) maupun data testing (`RMSE = 5.155%`, `R² = 0.577`).
2. **Model 2 (`4-16-8-1`, `225` parameter):** Menurunkan *training loss* dari `11.45` ke `8.55`, tetapi `RMSE` validasi naik menjadi `5.203%` dan `RMSE` testing memburuk ke `5.991%` (`R² = 0.429`).
3. **Model 3 (`4-32-16-8-1`, `833` parameter):** Memiliki kapasitas jaringan terbesar dan mencapai *training loss* terendah (`6.57`), namun justru menghasilkan generalisasi paling buruk (`RMSE` validasi `5.995%`, `R²` validasi `0.277`, `RMSE` testing `6.002%`).

### 4.7 Analisis Hasil
Perbandingan ketiga eksperimen di atas memberikan bukti empiris prinsip ***bias-variance tradeoff*** pada jaringan saraf tiruan:
* Dengan ukuran sampel pelatihan sebanyak `359` kabupaten/kota, `Model 3` memiliki kapasitas jaringan yang lebih besar dibandingkan dua model lainnya. Meskipun menghasilkan *training loss* terendah (`6.5681`), performanya pada data validasi justru lebih rendah dengan nilai `RMSE = 5.9946%` dan `R² = 0.2772`. Kondisi ini menunjukkan adanya indikasi bahwa peningkatan kompleksitas arsitektur tidak selalu meningkatkan kemampuan generalisasi model pada dataset yang digunakan.
* Arsitektur Model 1 (`4-8-1` dengan `49` parameter, rasio sekitar `7,3` sampel latih per parameter) memiliki kapasitas yang lebih sederhana dibandingkan model lainnya. Berdasarkan hasil eksperimen, konfigurasi ini memberikan keseimbangan yang lebih baik antara proses pelatihan dan kemampuan generalisasi, sehingga memperoleh nilai `RMSE` validasi terendah sebesar `5.1363%`.

### 4.8 Implementasi Aplikasi
Model terbaik (`Model 1` beserta `StandardScaler` di dalam `Pipeline`) disimpan ke dalam berkas `model.joblib` dan diimplementasikan menjadi aplikasi web interaktif menggunakan **Streamlit** (`app.py`). Untuk menjamin keandalan perangkat lunak, dilakukan pengujian fungsional otomatis (*black-box testing*) menggunakan `streamlit.testing.v1.AppTest` pada `test_app.py` terhadap **8 skenario uji (`TC-01` s.d. `TC-08`)**, mencakup pemuatan model, render 4 tab, prediksi manual nilai median nasional (`9.63%`), *auto-fill* daerah kemiskinan rendah (`Kota Banda Aceh`: prediksi `5.84%` vs aktual `7.61%`), *auto-fill* daerah kemiskinan tinggi (`Kab. Intan Jaya`: prediksi `43.96%` vs aktual `41.66%`), uji batas ekstrapolasi, filter provinsi, dan verifikasi kartu metrik evaluasi. Seluruh **8 skenario dinyatakan LULUS 100%** (`DOKUMENTASI_PENGUJIAN.md` & `hasil_pengujian_aplikasi.csv`).

### 4.9 Screenshot Aplikasi
Aplikasi dijalankan melalui perintah `streamlit run app.py` dan menampilkan antarmuka web bertema *warm-slate* dengan 4 tab utama:
1. **Tampilan Tab 1 (`Prediksi`):** Menampilkan informasi arsitektur aktif (`Model 1 · 4-8-1`), pilihan *auto-fill* `514` kabupaten/kota atau input manual, 4 kotak masukan fitur (`RLS`, `UHH`, `TPT`, `TPAK`), tombol `"Jalankan Prediksi Kemiskinan (P0)"`, kartu metrik hasil prediksi dibandingkan rata-rata nasional (`12.27%`) dan nilai aktual BPS, serta kotak kesimpulan kategori wilayah.
2. **Tampilan Tab 2 (`Data & Preprocessing`):** Menampilkan 4 kartu ringkasan *preprocessing* (`999` baris awal → `514` bersih), tabel data dengan filter provinsi, statistik deskriptif, tabel *outlier* IQR, serta visualisasi `boxplot_fitur.png`, `korelasi_fitur.png`, dan grafik batang 10 kabupaten/kota dengan $P_0$ tertinggi.
3. **Tampilan Tab 3 (`Evaluasi & Eksperimen`):** Menampilkan tabel hasil ke-3 eksperimen BPNN, 5 kartu metrik evaluasi testing (`MAE`, `MSE`, `RMSE`, `MAPE`, `R²`), grafik `perbandingan_model.png`, `loss.png`, `aktual_vs_prediksi.png`, serta kotak kesimpulan analisis *overfitting* dan karakteristik `MAPE`.
4. **Tampilan Tab 4 (`Metodologi & Referensi`):** Menampilkan uraian masalah, tautan dataset BPS/Kaggle, penjelasan & referensi ilmiah ke-4 fitur, serta rincian parameter BPNN.

*(Catatan pengumpulan dokumen cetak/PDF: Lampirkan tangkapan layar jendela browser dari ke-4 tab di atas saat menjalankan `streamlit run app.py` pada bagian ini).*

### 4.10 Pembahasan
Hasil pemodelan menunjukkan bahwa kualitas modal manusia (`RLS` dan `UHH`) serta struktur ketenagakerjaan (`TPT` dan `TPAK`) secara bersama-sama mampu menjelaskan hampir tiga perlima (`57,75%`) variasi tingkat kemiskinan kabupaten/kota di Indonesia tanpa menyertakan variabel moneter langsung seperti pengeluaran per kapita atau PDRB. Simulasi pada aplikasi memperlihatkan bahwa peningkatan `RLS` dan `UHH` secara konsisten menekan estimasi kemiskinan ($P_0$), sementara tingginya `TPAK` yang tidak diimbangi pendidikan (`RLS` rendah) justru berasosiasi dengan tingginya kemiskinan akibat dominasi pekerja sektor informal berupah rendah. Sisa variasi (~`42,25%`) dipengaruhi oleh faktor struktural spesifik wilayah seperti isolasi geografis/biaya logistik daerah kepulauan-pegunungan, ketimpangan harga komoditas lokal, serta akses infrastruktur dasar.

---

## BAB V – KESIMPULAN

### 5.1 Kesimpulan
1. Pemodelan prediksi tingkat kemiskinan (`Persentase Penduduk Miskin / P0`) pada `514` kabupaten/kota di Indonesia berhasil dibangun menggunakan metode **Backpropagation Neural Network (`MLPRegressor`)** dengan empat fitur berbasis referensi ilmiah: Rata-rata Lama Sekolah (`RLS`), Umur Harapan Hidup (`UHH`), Tingkat Pengangguran Terbuka (`TPT`), dan Tingkat Partisipasi Angkatan Kerja (`TPAK`).
2. Proses *data preprocessing* berhasil membersihkan `485` baris *missing value* dari `999` baris awal menjadi `514` observasi valid tanpa duplikat, mempertahankan *outlier* riil daerah ekstrem berdasarkan analisis IQR, serta menerapkan pembagian data `70%` *training* (`359`), `15%` *validation* (`77`), `15%` *testing* (`78`) dan standardisasi `StandardScaler` di dalam `Pipeline` bebas *data leakage*.
3. Dari tiga eksperimen konfigurasi arsitektur BPNN, **Model 1 (`4-8-1`, 1 *hidden layer* 8 neuron, aktivasi `ReLU`, *optimizer* `Adam`, `lr = 0.01`, `epoch = 300`, `batch_size = 16`)** terbukti menjadi model terbaik dengan **`RMSE` validasi `5.136%`** (`R² = 0.469`) dan **`RMSE` testing `5.155%`** (`MAE = 4.034%`, `MSE = 26.575`, `R² = 0.577` / `57.75%`). Sementara itu, penambahan kompleksitas arsitektur pada `Model 2` (`4-16-8-1`) dan `Model 3` (`4-32-16-8-1`) menunjukkan indikasi penurunan kemampuan generalisasi, karena nilai *training loss* lebih rendah, tetapi hasil evaluasi pada data validasi dan testing justru lebih buruk dibandingkan Model 1.
4. Tingginya angka `MAPE` testing (`51.774%`) dibandingkan rendahnya `MAE` (`4.034%`) terbukti disebabkan oleh sensitivitas matematis penyebut kecil pada daerah dengan kemiskinan sangat rendah (`P0 < 6%` memiliki `MAPE = 102.34%`, sedangkan daerah dengan `P0 >= 10%` memiliki `MAPE = 21.24%`), sehingga `RMSE`, `MAE`, dan `R²` menjadi tolok ukur evaluasi paling representatif.
5. Model BPNN terbaik telah berhasil diintegrasikan ke dalam aplikasi web **Streamlit** (`app.py`) yang lulus `100%` pada `8` skenario pengujian fungsional otomatis (`test_app.py`).

### 5.2 Saran/Pengembangan
1. **Penambahan Variabel Infrastruktur & Geospasial:** Penelitian selanjutnya dapat menguji penambahan indikator akses infrastruktur dasar (air bersih, sanitasi, rasio elektrifikasi) dan indeks kemahalan konstruksi/geografis tanpa menimbulkan multikolinearitas untuk meningkatkan skor `R²`.
2. **Regularisasi & Validasi Silang (*K-Fold Cross Validation*):** Untuk pengujian arsitektur jaringan yang lebih dalam pada dataset kabupaten/kota berukuran ~500 baris, disarankan menambahkan variasi regularisasi L2 (`alpha`) atau *early stopping* berbasis *K-Fold Cross Validation*.
3. **Integrasi Data Panel Multi-Tahun:** Memperluas cakupan dataset BPS menjadi data panel lintas tahun (misalnya 2019–2025) agar aplikasi dapat memproyeksikan tren penurunan kemiskinan daerah secara temporal.

---

## DAFTAR PUSTAKA

* Amin, M., & Marta, J. (2026). Analisis Pengaruh Tingkat Partisipasi Angkatan Kerja dan Kualitas Sumber Daya Manusia terhadap Tingkat Kemiskinan Daerah. *Jurnal Kajian Ekonomi dan Pembangunan*, 8(1).
* Badan Pusat Statistik Republik Indonesia. (2021). *Data dan Informasi Kemiskinan Kabupaten/Kota di Indonesia Tahun 2021*. Jakarta: BPS RI.
* Becker, G. S. (1993). *Human Capital: A Theoretical and Empirical Analysis, with Special Reference to Education* (3rd ed.). Chicago: The University of Chicago Press.
* Ermila. (2022). *Dataset Klasifikasi Tingkat Kemiskinan di Indonesia* [Data set]. Kaggle. https://www.kaggle.com/datasets/ermila/klasifikasi-tingkat-kemiskinan-di-indonesia
* Fitria, N., & Novita, D. (2024). Pengaruh Tingkat Partisipasi Angkatan Kerja (TPAK) dan Indikator Makroekonomi terhadap Kemiskinan Kabupaten/Kota. *Journal Transformation of Mandalika*, 5(12).
* Mulyani, S. (2016). Prediksi Angka Kemiskinan di Indonesia Menggunakan Metode Jaringan Syaraf Tiruan Backpropagation. *Jurnal Techno Nusa Mandiri*, 13(1), 45–52.
* Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
* Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533–536.
* Samudra, R., & Wahed, M. (2023). Pengaruh Rata-Rata Lama Sekolah dan Umur Harapan Hidup terhadap Tingkat Kemiskinan Kabupaten/Kota. *Journal of Economics and Business UBS*, 12(3).
* Utami, D. P., & Faizin, M. (2025). Determinan Tingkat Kemiskinan Kabupaten/Kota di Indonesia: Peran Pendidikan, Kesehatan, dan Pengangguran. *Elastisitas: Jurnal Ekonomi Pembangunan*, 7(1).
* Wanto, A. (2018). Optimasi Parameter Jaringan Saraf Tiruan Backpropagation pada Prediksi Persentase Penduduk Miskin di Indonesia. *KLIK: Kumpulan Jurnal Ilmu Komputer*, 5(1), 1–10.
