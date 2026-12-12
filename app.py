import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kemiskinan", page_icon="📊", layout="wide")
d = joblib.load("model.joblib")
data, FITUR = d["data"], ["rls", "uhh", "tpt", "tpak"]
LABEL = {"rls": "Rata-rata Lama Sekolah (tahun)", "uhh": "Umur Harapan Hidup (tahun)",
         "tpt": "Tingkat Pengangguran Terbuka (%)", "tpak": "Tingkat Partisipasi Angkatan Kerja (%)"}

st.markdown("""<style>
:root{--card:rgba(255,255,255,.75);--teks:#1d1d1f;--bg:#f5f5f7;--ease:cubic-bezier(.22,1,.36,1)}
@media(prefers-color-scheme:dark){:root{--card:rgba(29,29,31,.75);--teks:#f5f5f7;--bg:#000}}
.stApp{background:var(--bg);color:var(--teks);font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display",Inter,sans-serif}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:980px;animation:naik .8s var(--ease) both}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label{color:var(--teks)}
.hero{text-align:center;padding:1rem 0 1.5rem}
.hero h1{font-size:clamp(2rem,5vw,3.4rem);font-weight:700;letter-spacing:-.03em;background:linear-gradient(90deg,#0071e3,#a855f7,#ff2d55,#0071e3);background-size:300%;-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:geser 8s linear infinite}
.hero p{opacity:.65}
[data-testid="stMetric"]{background:var(--card);backdrop-filter:blur(20px);border-radius:22px;padding:1.2rem;box-shadow:0 8px 30px rgba(0,0,0,.08);transition:transform .45s var(--ease),box-shadow .45s var(--ease);animation:muncul .6s var(--ease) both}
[data-testid="stMetric"]:hover{transform:translateY(-6px) scale(1.02);box-shadow:0 18px 45px rgba(0,0,0,.16)}
.stButton button{width:100%;border:0;border-radius:980px;padding:.75rem;background:#0071e3;transition:transform .3s var(--ease),filter .3s,box-shadow .3s}
.stButton button p{color:#fff!important;font-weight:600}
.stButton button:hover{transform:scale(1.02);filter:brightness(1.1);box-shadow:0 8px 24px rgba(0,113,227,.4)}
.stButton button:active{transform:scale(.97)}
.stTabs [role="tablist"]{justify-content:center;gap:1.5rem}
.stTabs [role="tab"]{transition:transform .3s var(--ease)}
.stTabs [role="tab"]:hover{transform:translateY(-2px)}
.stTabs [role="tabpanel"]{animation:naik .5s var(--ease) both}
[data-testid="stImage"] img{border-radius:20px;transition:transform .5s var(--ease)}
[data-testid="stImage"] img:hover{transform:scale(1.02)}
@keyframes naik{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:none}}
@keyframes muncul{from{opacity:0;transform:scale(.92)}to{opacity:1;transform:none}}
@keyframes geser{to{background-position:300%}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
<div class="hero"><h1>Prediksi Kemiskinan</h1><p>Backpropagation Neural Network · kabupaten/kota di Indonesia</p></div>
""", unsafe_allow_html=True)
t1, t2, t3, t4 = st.tabs(["Prediksi", "Data", "Evaluasi Model", "Tentang"])

with t1:
    nama = data["provinsi"].astype(str) + " - " + data["kabkota"].astype(str)
    pilih = st.selectbox("Isi otomatis dari daerah", ["(manual)"] + nama.tolist())
    baris = None if pilih == "(manual)" else data[nama == pilih].iloc[0]
    kolom = st.columns(2)
    nilai = {}
    for i, k in enumerate(FITUR):
        awal = float(d["median"][k] if baris is None else baris[k])
        nilai[k] = kolom[i % 2].number_input(LABEL[k], float(d["min"][k]), float(d["max"][k]),
                                             awal, key=f"{k}-{pilih}")
    if st.button("Prediksi", type="primary"):
        p = max(float(d["model"].predict(pd.DataFrame([nilai]))[0]), 0)
        rata = data["miskin"].mean()
        a, b, c = st.columns(3)
        a.metric("Prediksi", f"{p:.2f}%")
        b.metric("Rata-rata data", f"{rata:.2f}%")
        if baris is not None:
            c.metric("Nilai aktual", f"{baris['miskin']:.2f}%", f"selisih {p - baris['miskin']:+.2f}", delta_color="off")
        st.info("Di atas rata-rata kab/kota" if p > rata else "Di bawah atau sama dengan rata-rata kab/kota")

with t2:
    st.write(f"Jumlah data bersih: {len(data)} kabupaten/kota")
    prov = st.selectbox("Provinsi", ["Semua"] + sorted(data["provinsi"].astype(str).unique()))
    st.dataframe(data if prov == "Semua" else data[data["provinsi"] == prov], hide_index=True)
    st.subheader("Statistik deskriptif")
    st.dataframe(data[FITUR + ["miskin"]].describe())
    st.subheader("10 daerah dengan persentase miskin tertinggi")
    st.bar_chart(data.nlargest(10, "miskin").set_index("kabkota")["miskin"])

with t3:
    st.subheader("Hasil eksperimen (data validasi)")
    st.dataframe(d["tabel"], hide_index=True)
    st.subheader(f"Model terbaik: {d['nama']} (data testing)")
    for kol, (k, v) in zip(st.columns(4), d["skor"].items()):
        kol.metric(k, f"{v:.3f}")
    for f in ["loss.png", "aktual_vs_prediksi.png"]:
        if os.path.exists(f):
            st.image(f, caption=f)

with t4:
    st.markdown("""
**Metode:** BPNN (MLPRegressor), 4 input, aktivasi ReLU, output linear, optimizer Adam.

**Preprocessing:** hapus data kosong dan duplikat, standardisasi.

**Pembagian data:** 70% training, 15% validasi, 15% testing.

**Sumber data:** dataset Kaggle "Klasifikasi Tingkat Kemiskinan di Indonesia" (Ermila).
""")
