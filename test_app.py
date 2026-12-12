"""Pengujian otomatis aplikasi Streamlit & model BPNN (menghasilkan hasil_pengujian_aplikasi.csv)."""
from pathlib import Path
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

BASE_DIR = Path(__file__).resolve().parent
hasil_uji = []


def catat(kode, skenario, masukan, diharapkan, aktual, lulus):
    hasil_uji.append({
        "ID_Uji": kode,
        "Skenario_Pengujian": skenario,
        "Data_Uji_Masukan": masukan,
        "Hasil_Diharapkan": diharapkan,
        "Hasil_Aktual": aktual,
        "Status": "LULUS" if lulus else "GAGAL",
    })


# TC-01: Validasi artefak model.joblib & dataset bersih
d = joblib.load(BASE_DIR / "model.joblib")
kunci_wajib = {"data", "tabel", "tabel_lengkap", "outlier", "korelasi", "preprocessing", "model", "nama", "skor"}
lengkap = kunci_wajib.issubset(d.keys()) and len(d["data"]) == 514
catat(
    "TC-01",
    "Pemuatan artefak model.joblib dan kelengkapan metadata",
    "File model.joblib",
    "Seluruh kunci metadata tersedia & jumlah data bersih = 514 kab/kota",
    f"Kunci lengkap={lengkap}, jumlah baris={len(d['data'])}, model terbaik={d['nama']}",
    lengkap,
)

# TC-02: Render awal aplikasi Streamlit tanpa error
at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=30).run()
tanpa_error_awal = len(at.exception) == 0 and len(at.tabs) == 4
catat(
    "TC-02",
    "Inisialisasi antarmuka Streamlit dan pemuatan 4 tab utama",
    "Akses halaman utama app.py",
    "4 tab berhasil dirender tanpa exception",
    f"Jumlah tab={len(at.tabs)}, exception={len(at.exception)}",
    tanpa_error_awal,
)

# TC-03: Prediksi input manual (nilai default median nasional)
at.button[0].click().run()
metrik_tc03 = [m.value for m in at.tabs[0].metric]
lulus_tc03 = len(at.exception) == 0 and len(metrik_tc03) >= 2 and metrik_tc03[0].endswith("%")
catat(
    "TC-03",
    "Prediksi mode manual menggunakan nilai median nasional",
    f"RLS={d['median']['rls']:.2f}, UHH={d['median']['uhh']:.2f}, TPT={d['median']['tpt']:.2f}, TPAK={d['median']['tpak']:.2f}",
    "Menampilkan persentase prediksi P0 valid (0%-100%) dan rata-rata nasional",
    f"Prediksi={metrik_tc03[0] if metrik_tc03 else 'N/A'}, Rata-rata={metrik_tc03[1] if len(metrik_tc03) > 1 else 'N/A'}",
    lulus_tc03,
)

# TC-04: Auto-fill daerah dengan kemiskinan rendah (Kota Banda Aceh)
target_rendah = "ACEH - Kota Banda Aceh"
at.selectbox[0].select(target_rendah).run()
at.button[0].click().run()
metrik_tc04 = [m.value for m in at.tabs[0].metric]
md_tc04 = " ".join(m.value for m in at.tabs[0].markdown)
status_bawah = "Di Bawah / Setara Rata-rata Nasional" in md_tc04
lulus_tc04 = len(at.exception) == 0 and len(metrik_tc04) >= 3 and status_bawah
catat(
    "TC-04",
    "Prediksi fitur isi otomatis daerah kemiskinan rendah",
    target_rendah,
    "Menampilkan prediksi, rata-rata nasional, nilai aktual daerah, dan kategori di bawah rata-rata",
    f"Prediksi={metrik_tc04[0]}, Aktual={metrik_tc04[2]}, Kategori sesuai={status_bawah}",
    lulus_tc04,
)

# TC-05: Auto-fill daerah dengan kemiskinan tinggi (PAPUA - Intan Jaya)
target_tinggi = "PAPUA - Intan Jaya"
at.selectbox[0].select(target_tinggi).run()
at.button[0].click().run()
metrik_tc05 = [m.value for m in at.tabs[0].metric]
md_tc05 = " ".join(m.value for m in at.tabs[0].markdown)
status_atas = "Di Atas Rata-rata Nasional" in md_tc05
lulus_tc05 = len(at.exception) == 0 and len(metrik_tc05) >= 3 and status_atas
catat(
    "TC-05",
    "Prediksi fitur isi otomatis daerah kemiskinan tinggi",
    target_tinggi,
    "Menampilkan prediksi > rata-rata nasional serta kategori prioritas intervensi",
    f"Prediksi={metrik_tc05[0]}, Aktual={metrik_tc05[2]}, Kategori sesuai={status_atas}",
    lulus_tc05,
)

# TC-06: Input skenario simulasi ekstrapolasi di luar rentang historis dataset
at.selectbox[0].select("(manual)").run()
for inp in at.tabs[0].number_input:
    if "RLS" in inp.label:
        inp.set_value(15.0)
    elif "UHH" in inp.label:
        inp.set_value(82.0)
at.run()
at.button[0].click().run()
metrik_tc06 = [m.value for m in at.tabs[0].metric]
md_tc06 = " ".join(m.value for m in at.tabs[0].markdown)
ada_peringatan = "Catatan ekstrapolasi" in md_tc06
nilai_pred_06 = float(metrik_tc06[0].replace("%", ""))
lulus_tc06 = len(at.exception) == 0 and ada_peringatan and 0.0 <= nilai_pred_06 <= 100.0
catat(
    "TC-06",
    "Simulasi nilai input di luar rentang historis BPS (uji batas & ekstrapolasi)",
    "Manual: RLS=15.0 tahun, UHH=82.0 tahun",
    "Muncul catatan ekstrapolasi dan output tetap terjaga dalam rentang [0%, 100%]",
    f"Catatan muncul={ada_peringatan}, Prediksi={metrik_tc06[0]}",
    lulus_tc06,
)

# TC-07: Pengujian filter provinsi pada Tab Data & Preprocessing
at.tabs[1].selectbox[0].select("ACEH").run()
df_aceh = at.tabs[1].dataframe[0].value
lulus_tc07 = len(at.exception) == 0 and len(df_aceh) == 23
catat(
    "TC-07",
    "Filter tabel data berdasarkan Provinsi pada Tab Data & Preprocessing",
    "Provinsi = ACEH",
    "Menampilkan tepat 23 kabupaten/kota di Provinsi Aceh tanpa error",
    f"Jumlah baris terfilter={len(df_aceh)}",
    lulus_tc07,
)

# TC-08: Verifikasi kelengkapan tabel eksperimen & 5 metrik testing pada Tab Evaluasi
jml_metrik_eval = len(at.tabs[2].metric)
df_eksperimen = at.tabs[2].dataframe[0].value
lulus_tc08 = len(at.exception) == 0 and len(df_eksperimen) == 3 and jml_metrik_eval == 5
catat(
    "TC-08",
    "Verifikasi tabel 3 eksperimen BPNN dan 5 metrik testing pada Tab Evaluasi",
    "Buka Tab Evaluasi & Eksperimen",
    "Menampilkan 3 baris eksperimen dan 5 kartu metrik testing (MAE, MSE, RMSE, MAPE, R²)",
    f"Baris eksperimen={len(df_eksperimen)}, Kartu metrik testing={jml_metrik_eval}",
    lulus_tc08,
)

df_hasil = pd.DataFrame(hasil_uji)
df_hasil.to_csv(BASE_DIR / "hasil_pengujian_aplikasi.csv", index=False)
print(df_hasil.to_string(index=False))

gagal = df_hasil[df_hasil["Status"] != "LULUS"]
if not gagal.empty:
    raise SystemExit(f"Ada {len(gagal)} pengujian yang gagal!")
print("\nSeluruh 8 skenario pengujian aplikasi LULUS 100%.")
