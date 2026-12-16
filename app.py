from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Prediksi Kemiskinan Indonesia — BPNN",
    page_icon="📊",
    layout="wide",
)

d = joblib.load(BASE_DIR / "model.joblib")
data = d["data"]
FITUR = ["rls", "uhh", "tpt", "tpak"]
LABEL = {
    "rls": "Rata-rata Lama Sekolah / RLS (tahun)",
    "uhh": "Umur Harapan Hidup / UHH (tahun)",
    "tpt": "Tingkat Pengangguran Terbuka / TPT (%)",
    "tpak": "Tingkat Partisipasi Angkatan Kerja / TPAK (%)",
}
BATAS_INPUT = {
    "rls": (0.0, 20.0, 0.1),
    "uhh": (40.0, 95.0, 0.1),
    "tpt": (0.0, 100.0, 0.1),
    "tpak": (0.0, 100.0, 0.1),
}

# Tema monoton (warm slate / stone gray) berkonsep low-glare & tenang di mata
st.markdown("""<style>
:root {
    --bg-main: #F3F4F6;
    --bg-surface: #FAFBFB;
    --bg-subtle: #EAECEF;
    --border-soft: #D5DAE0;
    --text-primary: #1F2933;
    --text-secondary: #52606D;
    --accent-slate: #3E4C59;
    --accent-slate-hover: #323F4B;
}
.stApp {
    background-color: var(--bg-main);
    color: var(--text-primary);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
header[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    max-width: 1040px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.stApp h1, .stApp h2, .stApp h3 {
    color: var(--text-primary);
    letter-spacing: -0.015em;
}
.stApp p, .stApp label, .stApp li {
    color: var(--text-primary);
}
.hero {
    background: var(--bg-surface);
    border: 1px solid var(--border-soft);
    border-radius: 12px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
}
.hero h1 {
    font-size: 1.85rem;
    font-weight: 650;
    color: var(--text-primary);
    margin: 0 0 0.35rem 0;
}
.hero p {
    color: var(--text-secondary);
    font-size: 0.96rem;
    margin: 0;
}
[data-testid="stMetric"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    box-shadow: 0 1px 2px rgba(31, 41, 51, 0.04);
}
[data-testid="stMetricLabel"] p {
    color: var(--text-secondary) !important;
    font-size: 0.86rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
}
.stButton > button {
    width: 100%;
    border: 1px solid var(--accent-slate);
    border-radius: 8px;
    padding: 0.68rem 1rem;
    background-color: var(--accent-slate);
    color: #F8FAFC !important;
    transition: background-color 0.18s ease;
}
.stButton > button p {
    color: #F8FAFC !important;
    font-weight: 500;
}
.stButton > button:hover {
    background-color: var(--accent-slate-hover);
    border-color: var(--accent-slate-hover);
}
.stTabs [role="tablist"] {
    gap: 0.5rem;
    border-bottom: 1px solid var(--border-soft);
    padding-bottom: 0.25rem;
}
.stTabs [role="tab"] {
    color: var(--text-secondary);
    font-weight: 500;
    padding: 0.5rem 0.9rem;
}
.stTabs [aria-selected="true"] {
    color: var(--text-primary) !important;
    font-weight: 600;
}
[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid var(--border-soft);
}
.kotak-monoton {
    background: var(--bg-surface);
    border: 1px solid var(--border-soft);
    border-left: 4px solid var(--accent-slate);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-top: 0.85rem;
    color: var(--text-primary);
    line-height: 1.6;
    font-size: 0.94rem;
}
.kotak-catatan {
    background: var(--bg-subtle);
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0 0.9rem 0;
    color: var(--text-secondary);
    font-size: 0.89rem;
}
</style>
<div class="hero">
  <h1>Prediksi Tingkat Kemiskinan Kabupaten/Kota</h1>
  <p>Backpropagation Neural Network (BPNN) · Indikator Modal Manusia & Ketenagakerjaan (514 Kab/Kota di Indonesia)</p>
</div>
""", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs([
    "Prediksi",
    "Data & Preprocessing",
    "Evaluasi & Eksperimen",
    "Metodologi & Referensi",
])

with t1:
    info_m = d["info"]
    arsitektur_aktif = info_m.get("arsitektur", f"4-{info_m['hidden']}-1")
    st.caption(
        f"Model aktif: **{d['nama']}** · Arsitektur BPNN **{arsitektur_aktif}** "
        f"(Aktivasi Hidden: ReLU · Output: Linear · Optimizer: Adam · LR: {info_m['lr']} · "
        f"Epoch: {info_m['epoch']} · Batch: {info_m['batch']})"
    )

    nama_wilayah = data["provinsi"].astype(str) + " - " + data["kabkota"].astype(str)
    pilih = st.selectbox(
        "Pilih Kabupaten/Kota untuk isi otomatis (atau pilih manual)",
        ["(manual)"] + nama_wilayah.tolist(),
    )
    baris = None if pilih == "(manual)" else data[nama_wilayah == pilih].iloc[0]

    kolom = st.columns(2)
    nilai = {}
    for i, k in enumerate(FITUR):
        awal = float(d["median"][k] if baris is None else baris[k])
        b_min, b_max, step = BATAS_INPUT[k]
        nilai[k] = kolom[i % 2].number_input(
            LABEL[k],
            min_value=b_min,
            max_value=b_max,
            value=awal,
            step=step,
            help=(
                f"Rentang data historis BPS (514 kab/kota): "
                f"{d['min'][k]:.2f} – {d['max'][k]:.2f} (median: {d['median'][k]:.2f})"
            ),
            key=f"{k}-{pilih}",
        )

    diluar_rentang = [
        LABEL[k].split(" / ")[0]
        for k in FITUR
        if nilai[k] < float(d["min"][k]) or nilai[k] > float(d["max"][k])
    ]
    if diluar_rentang:
        st.markdown(
            "<div class='kotak-catatan'>Catatan ekstrapolasi: Nilai input untuk <b>"
            + ", ".join(diluar_rentang)
            + "</b> berada di luar rentang historis dataset pelatihan.</div>",
            unsafe_allow_html=True,
        )

    if st.button("Jalankan Prediksi Kemiskinan (P0)"):
        pred_mentah = float(d["model"].predict(pd.DataFrame([nilai]))[0])
        p = min(max(pred_mentah, 0.0), 100.0)
        rata = float(data["miskin"].mean())
        median_nas = float(data["miskin"].median())

        if baris is not None:
            a, b, c = st.columns(3)
            a.metric("Hasil Prediksi BPNN (P0)", f"{p:.2f}%")
            b.metric("Rata-rata Kab/Kota Nasional", f"{rata:.2f}%", f"Median {median_nas:.2f}%", delta_color="off")
            c.metric(
                f"Nilai Aktual ({baris['kabkota']})",
                f"{baris['miskin']:.2f}%",
                f"Selisih {p - float(baris['miskin']):+.2f}%",
                delta_color="off",
            )
        else:
            a, b = st.columns(2)
            a.metric("Hasil Prediksi BPNN (P0)", f"{p:.2f}%")
            b.metric(
                "Rata-rata Kab/Kota Nasional",
                f"{rata:.2f}%",
                f"Selisih {p - rata:+.2f}% thd rata-rata",
                delta_color="off",
            )

        if p > rata:
            teks_status = (
                f"<b>Kategori: Di Atas Rata-rata Nasional</b> — Estimasi tingkat kemiskinan (<b>{p:.2f}%</b>) "
                f"berada di atas rata-rata kabupaten/kota nasional (<b>{rata:.2f}%</b>). Wilayah dengan profil "
                f"indikator ini memerlukan prioritas intervensi penguatan pendidikan, layanan kesehatan, dan "
                f"peningkatan produktivitas tenaga kerja."
            )
        else:
            teks_status = (
                f"<b>Kategori: Di Bawah / Setara Rata-rata Nasional</b> — Estimasi tingkat kemiskinan "
                f"(<b>{p:.2f}%</b>) berada di bawah atau setara dengan rata-rata kabupaten/kota nasional "
                f"(<b>{rata:.2f}%</b>)."
            )
        st.markdown(f"<div class='kotak-monoton'>{teks_status}</div>", unsafe_allow_html=True)

with t2:
    prep = d.get("preprocessing", {})
    st.subheader("Ringkasan Data & Tahapan Preprocessing")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baris Awal CSV", f"{prep.get('baris_awal', 999)}")
    m2.metric("Missing Value Dihapus", f"{prep.get('baris_missing', 485)}")
    m3.metric("Data Duplikat", f"{prep.get('baris_duplikat', 0)}")
    m4.metric("Data Bersih (Kab/Kota)", f"{len(data)}")

    st.markdown(
        f"**Pembagian Dataset (70% / 15% / 15%):** "
        f"`{prep.get('n_train', 359)}` data *training* · "
        f"`{prep.get('n_val', 77)}` data *validation* · "
        f"`{prep.get('n_test', 78)}` data *testing* (`random_state=42`).  \n"
        f"**Standardisasi (`StandardScaler` pada data training):** "
        f"Mean = `{prep.get('scaler_mean', {})}`, Std = `{prep.get('scaler_std', {})}`."
    )

    prov = st.selectbox("Filter Provinsi", ["Semua"] + sorted(data["provinsi"].astype(str).unique()))
    df_tampil = data if prov == "Semua" else data[data["provinsi"] == prov]
    st.dataframe(df_tampil, width="stretch", hide_index=True)

    c_stat, c_out = st.columns(2)
    with c_stat:
        st.subheader("Statistik Deskriptif")
        st.dataframe(data[FITUR + ["miskin"]].describe().round(3), width="stretch")
    with c_out:
        st.subheader("Deteksi Outlier (Metode IQR)")
        if "outlier" in d:
            st.dataframe(
                d["outlier"][["variabel", "batas_bawah", "batas_atas", "jumlah_outlier", "persen_outlier"]],
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Keputusan preprocessing: Outlier dipertahankan karena merupakan observasi riil BPS "
                "dari daerah dengan karakteristik sosio-ekonomi ekstrem (misalnya kabupaten di Papua "
                "dengan P0 > 35% atau kota besar dengan RLS > 12 tahun), bukan kesalahan input."
            )

    g1, g2 = st.columns(2)
    if (BASE_DIR / "boxplot_fitur.png").exists():
        g1.image(str(BASE_DIR / "boxplot_fitur.png"), caption="Distribusi & Outlier Variabel (Boxplot)")
    if (BASE_DIR / "korelasi_fitur.png").exists():
        g2.image(str(BASE_DIR / "korelasi_fitur.png"), caption="Matriks Korelasi Pearson Fitur terhadap P0")

    st.subheader("10 Kabupaten/Kota dengan Persentase Penduduk Miskin (P0) Tertinggi")
    st.bar_chart(data.nlargest(10, "miskin").set_index("kabkota")["miskin"], color="#475569")

with t3:
    st.subheader("Hasil Eksperimen Konfigurasi BPNN (Data Validasi)")
    st.caption(
        "Dilakukan 3 eksperimen variasi jumlah hidden layer, jumlah neuron, learning rate, dan epoch. "
        "Model terbaik ditentukan berdasarkan nilai RMSE validasi terkecil."
    )
    st.dataframe(d["tabel"].round(4), width="stretch", hide_index=True)

    if "tabel_lengkap" in d:
        with st.expander("Lihat Tabel Lengkap Perbandingan Metrik Validasi & Testing Seluruh Model"):
            st.dataframe(d["tabel_lengkap"].round(4), width="stretch", hide_index=True)

    st.subheader(f"Evaluasi Model Terbaik ({d['nama']} · Arsitektur {arsitektur_aktif}) pada Data Testing")
    skor_utama = {k: v for k, v in d["skor"].items() if k != "MdAPE"}
    mdape = d["skor"].get("MdAPE")
    teks_mdape = f"MdAPE = {mdape:.2f}%" if pd.notna(mdape) else "MdAPE tidak tersedia"
    kol_skor = st.columns(len(skor_utama))
    satuan = {"MAE": "%", "MSE": "", "RMSE": "%", "MAPE": "%", "R2": ""}
    for kol, (k, v) in zip(kol_skor, skor_utama.items()):
        lbl = "R²" if k == "R2" else k
        kol.metric(lbl, f"{v:.3f}{satuan.get(k, '')}")

    if (BASE_DIR / "perbandingan_model.png").exists():
        st.image(
            str(BASE_DIR / "perbandingan_model.png"),
            caption="Perbandingan RMSE dan R² pada Data Validasi untuk Ketiga Skenario Eksperimen",
        )

    col_img1, col_img2 = st.columns(2)
    if (BASE_DIR / "loss.png").exists():
        col_img1.image(str(BASE_DIR / "loss.png"), caption="Kurva Konvergensi Training Loss Ketiga Model BPNN")
    if (BASE_DIR / "aktual_vs_prediksi.png").exists():
        col_img2.image(
            str(BASE_DIR / "aktual_vs_prediksi.png"),
            caption=f"Sebaran Nilai Aktual vs Prediksi Data Testing ({d['nama']})",
        )

    st.subheader("Analisis Perbandingan & Kesimpulan Model Terbaik")
    st.markdown(
        "<div class='kotak-monoton'>"
        "<b>Kesimpulan Eksperimen:</b><br>"
        "1. <b>Model 1 (4-8-1, 1 hidden layer, 8 neuron, 49 parameter, lr=0.01, epoch=300, batch=16)</b> terpilih sebagai "
        "model terbaik karena menghasilkan <b>RMSE validasi paling rendah (5.136%)</b>, <b>MAE validasi terendah (3.925%)</b>, "
        "dan <b>R² validasi tertinggi (0.469)</b>, serta konsisten unggul pada <b>data testing (RMSE = 5.155%, MAE = 4.034%, R² = 0.577)</b>.<br>"
        "2. <b>Model 2 (4-16-8-1, 2 hidden layer, 225 parameter)</b> menekan <i>training loss</i> lebih rendah (8.55 vs 11.45 pada Model 1), "
        "tetapi galat pada data validasi (RMSE = 5.203%) dan data testing (RMSE = 5.991%, R² = 0.429) justru meningkat.<br>"
        "3. <b>Model 3 (4-32-16-8-1, 3 hidden layer, 833 parameter, lr=0.001, epoch=500)</b> mencapai <i>training loss</i> paling kecil (6.57), "
        "namun menghasilkan performa generalisasi terburuk (RMSE validasi = 5.995%, R² validasi = 0.277, RMSE testing = 6.002%). "
        "Fenomena turunnya <i>training loss</i> yang diikuti naiknya <i>validation/testing error</i> membuktikan terjadinya <b>overfitting</b> "
        "pada jaringan yang terlalu dalam untuk ukuran data latih 359 kabupaten/kota.<br>"
        "4. <b>Karakteristik Metrik MAPE pada Data Kemiskinan Daerah:</b> Nilai <b>MAPE testing (51.774%)</b> tampak tinggi meskipun "
        f"galat absolutnya rendah (<b>MAE = 4.034%</b>; <b>{teks_mdape}</b>). Secara matematis, rumus MAPE membagi selisih absolut "
        "dengan nilai aktual (<i>|y − ŷ| / y</i>), sehingga sangat sensitif terhadap pembagi bernilai kecil pada daerah makmur dengan "
        "kemiskinan mendekati nol (misalnya <i>Kota Sawahlunto</i> dengan P0 aktual <b>2.38%</b> atau <i>Kab. Lamandau</i> dengan P0 <b>3.56%</b>, "
        "di mana selisih beberapa poin persentase menghasilkan galat relatif >260%). Pada kelompok daerah dengan P0 &lt; 6%, rata-rata MAPE "
        "mencapai <b>102.34%</b>, sedangkan pada daerah dengan P0 &ge; 10% MAPE turun tajam menjadi <b>21.24%</b>. Oleh karena itu, "
        "<b>RMSE</b>, <b>MAE</b>, dan <b>R²</b> menjadi metrik acuan utama yang lebih representatif untuk karakteristik data ini."
        "</div>",
        unsafe_allow_html=True,
    )

with t4:
    st.markdown("""
### 1. Identifikasi Masalah & Tujuan Aplikasi
Ketimpangan tingkat kemiskinan antardaerah di Indonesia masih cukup lebar (berkisar dari **2,38%** hingga **41,66%** pada tingkat kabupaten/kota). Pemerintah pusat, Bappeda, dan peneliti kebijakan publik membutuhkan instrumen berbasis data untuk mengestimasi kerentanan kemiskinan wilayah berdasarkan indikator modal manusia (*human capital*) dan pasar tenaga kerja. Aplikasi ini menerapkan **Backpropagation Neural Network (BPNN)** untuk menangkap hubungan non-linear antarindikator sosial-ekonomi dalam memprediksi **Persentase Penduduk Miskin ($P_0$)**.

---

### 2. Sumber & Deskripsi Dataset
* **Nama Dataset:** *Klasifikasi Tingkat Kemiskinan di Indonesia* (dikompilasi oleh Ermila di Kaggle dari publikasi resmi **Badan Pusat Statistik / BPS RI**).
* **Tautan Sumber:** https://www.kaggle.com/datasets/ermila/klasifikasi-tingkat-kemiskinan-di-indonesia
* **Cakupan & Periode:** Indikator sosial-ekonomi **514 Kabupaten/Kota di seluruh Indonesia** (data publikasi BPS tahun 2021; file mentah berisi 999 baris dengan 485 baris kosong di bagian akhir yang dibersihkan saat *preprocessing*).
* **Variabel Target (Output):** `Persentase Penduduk Miskin (P0)` dalam satuan persen (`%`), yaitu persentase penduduk yang berada di bawah Garis Kemiskinan.

---

### 3. Pemilihan Fitur Input & Referensi Pendukung Ilmiah
Empat fitur input dipilih untuk merepresentasikan dimensi **modal manusia** (pendidikan dan kesehatan) serta **dinamika pasar tenaga kerja**, disertai rujukan ilmiah:

1. **Rata-rata Lama Sekolah / RLS (`rls`, satuan: tahun)**
   * *Penjelasan:* Rata-rata jumlah tahun yang ditempuh penduduk usia 15 tahun ke atas dalam menempuh pendidikan formal.
   * *Alasan & Referensi:* Berdasarkan *Human Capital Theory* (Becker, 1993) serta penelitian empiris **Utami & Faizin (2025)** pada *Elastisitas: Jurnal Ekonomi Pembangunan* (Vol. 7, No. 1) dan **Samudra & Wahed (2023)** pada *Journal of Economics and Business UBS* (Vol. 12, No. 3), peningkatan RLS meningkatkan keterampilan dan produktivitas tenaga kerja sehingga berpengaruh negatif dan signifikan terhadap tingkat kemiskinan kabupaten/kota.
2. **Umur Harapan Hidup / UHH (`uhh`, satuan: tahun)**
   * *Penjelasan:* Rata-rata perkiraan lama hidup (dalam tahun) yang akan dicapai oleh bayi yang baru lahir pada suatu wilayah.
   * *Alasan & Referensi:* Berdasarkan penelitian **Utami & Faizin (2025)** dan **Samudra & Wahed (2023)** serta indikator komponen kesehatan BPS, derajat kesehatan masyarakat yang tercermin dari UHH menentukan ketahanan fisik dan kapasitas produktif penduduk usia kerja dalam keluar dari kemiskinan.
3. **Tingkat Pengangguran Terbuka / TPT (`tpt`, satuan: %)**
   * *Penjelasan:* Persentase jumlah pengangguran terhadap total jumlah angkatan kerja.
   * *Alasan & Referensi:* Berdasarkan penelitian **Utami & Faizin (2025)** terkait determinan penduduk miskin kabupaten/kota, ketiadaan pekerjaan memutus arus pendapatan rumah tangga sehingga TPT menjadi indikator ketenagakerjaan kunci dalam pemodelan kemiskinan daerah.
4. **Tingkat Partisipasi Angkatan Kerja / TPAK (`tpak`, satuan: %)**
   * *Penjelasan:* Persentase penduduk usia kerja (15 tahun ke atas) yang aktif secara ekonomi dalam angkatan kerja.
   * *Alasan & Referensi:* Berdasarkan penelitian **Fitria & Novita (2024)** pada *Journal Transformation of Mandalika* (Vol. 5, No. 12) dan **Amin & Marta (2026)** pada *Jurnal Kajian Ekonomi dan Pembangunan* (Vol. 8, No. 1), TPAK penting dimasukkan karena pada wilayah agraris/tertinggal sering terjadi fenomena *working poor*—partisipasi kerja tinggi di sektor informal berupah rendah, namun kemiskinan tetap tinggi (hubungan non-linear yang tepat dimodelkan oleh BPNN).

*Catatan Eksklusi Kolom Lain di CSV:* Kolom `Klasifikasi Kemiskinan` dikeluarkan untuk mencegah *target leakage* (karena merupakan label biner turunan langsung dari $P_0$); `IPM` dikeluarkan guna menghindari multikolinearitas struktural karena IPM dihitung langsung dari komponen `RLS` dan `UHH`; sedangkan `Pengeluaran per Kapita`, `PDRB`, `Sanitasi`, dan `Air Minum` tidak dimasukkan agar model berfokus murni pada daya prediksi indikator kualitas SDM dan pasar tenaga kerja proporsional.

---

### 4. Perancangan Arsitektur & Parameter BPNN
* **Algoritma:** Multi-Layer Perceptron Regressor (`MLPRegressor` dari `scikit-learn`) dengan pelatihan *Backpropagation* (rujukan penerapan BPNN pada kemiskinan Indonesia: **Mulyani, 2016**, *Jurnal Techno Nusa Mandiri*, Vol. 13 No. 1; **Wanto, 2018**, *KLIK*, Vol. 5 No. 1).
* **Input Layer:** `4` neuron (`rls`, `uhh`, `tpt`, `tpak`) yang telah distandardisasi dengan `StandardScaler` ($z = (x - \\mu)/\\sigma$).
* **Hidden Layer (3 Skenario Eksperimen):**
  * `Model 1`: 1 hidden layer (`8` neuron) → Arsitektur `4-8-1` (**Model Terbaik**)
  * `Model 2`: 2 hidden layer (`16` dan `8` neuron) → Arsitektur `4-16-8-1`
  * `Model 3`: 3 hidden layer (`32`, `16`, dan `8` neuron) → Arsitektur `4-32-16-8-1`
* **Fungsi Aktivasi Hidden Layer:** `ReLU` (*Rectified Linear Unit*), $f(x) = \\max(0, x)$.
* **Output Layer & Fungsi Aktivasi Output:** `1` neuron dengan fungsi aktivasi `Identity / Linear` ($f(x) = x$) untuk regresi kontinu nilai $P_0$.
* **Optimizer & Parameter Pelatihan:** Optimizer `Adam`, `batch_size = 16`, variasi `learning_rate_init` (`0.01` pada Model 1–2; `0.001` pada Model 3), variasi `epoch / max_iter` (`300` pada Model 1–2; `500` pada Model 3), dan `random_state = 42`.
""")
