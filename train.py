import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "Klasifikasi Tingkat Kemiskinan di Indonesia.csv"

FITUR = ["rls", "uhh", "tpt", "tpak"]
LABEL_LENGKAP = {
    "rls": "Rata-rata Lama Sekolah (Tahun)",
    "uhh": "Umur Harapan Hidup (Tahun)",
    "tpt": "Tingkat Pengangguran Terbuka (%)",
    "tpak": "Tingkat Partisipasi Angkatan Kerja (%)",
    "miskin": "Persentase Penduduk Miskin / P0 (%)",
}
KUNCI = {  # kata kunci nama kolom (huruf kecil)
    "rls": ["rls", "lama sekolah"],
    "uhh": ["uhh", "ahh", "harapan hidup"],
    "tpt": ["tpt", "pengangguran"],
    "tpak": ["tpak", "partisipasi angkatan"],
    "miskin": ["penduduk miskin", "(p0)", "persentase_miskin", "kemiskinan"],
}


def cari(kolom, kunci):
    for k in kunci:
        for c in kolom:
            n = c.lower()
            if k in n and "klasifikasi" not in n and "harapan lama" not in n:
                return c
    sys.exit(f"Kolom {kunci} tidak ditemukan. Kolom di file: {list(kolom)}")


def angka(s):
    return pd.to_numeric(
        s.astype(str).str.strip().str.replace(",", "."), errors="coerce"
    )


def analisis_iqr(df_num):
    baris = []
    for kol in df_num.columns:
        s = df_num[kol]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        bawah = q1 - 1.5 * iqr
        atas = q3 + 1.5 * iqr
        mask = (s < bawah) | (s > atas)
        jml = int(mask.sum())
        baris.append({
            "variabel": kol,
            "nama_variabel": LABEL_LENGKAP[kol],
            "Q1": round(q1, 4),
            "Q3": round(q3, 4),
            "IQR": round(iqr, 4),
            "batas_bawah": round(bawah, 4),
            "batas_atas": round(atas, 4),
            "jumlah_outlier": jml,
            "persen_outlier": round(jml / len(s) * 100, 2),
        })
    return pd.DataFrame(baris)


# 1. Muat data
csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
df = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
kolom_asli = {n: cari(df.columns, k) for n, k in KUNCI.items()}
data_mentah = pd.DataFrame({n: angka(df[c]) for n, c in kolom_asli.items()})

# 2. Preprocessing (Data Cleaning, Missing Value, Duplikat, Analisis Outlier)
baris_awal = len(data_mentah)
missing_per_kolom = data_mentah.isna().sum().to_dict()
baris_missing = int(data_mentah.isna().any(axis=1).sum())
tanpa_missing = data_mentah.dropna()
baris_duplikat = int(tanpa_missing.duplicated().sum())
data = tanpa_missing.drop_duplicates()
baris_bersih = len(data)

print("Baris awal:", baris_awal)
print("Missing value per kolom:\n", pd.Series(missing_per_kolom))
print("Baris mengandung missing value:", baris_missing)
print("Duplikat (setelah hapus missing):", baris_duplikat)
print("Baris bersih:", baris_bersih)

statistik_df = data.describe()
statistik_df.to_csv(BASE_DIR / "statistik_deskriptif.csv")

outlier_df = analisis_iqr(data)
outlier_df.to_csv(BASE_DIR / "analisis_outlier.csv", index=False)
print("\nANALISIS OUTLIER (IQR)\n", outlier_df.to_string(index=False))

korelasi_df = data.corr(numeric_only=True)
korelasi_df.to_csv(BASE_DIR / "korelasi_fitur.csv")

# 3. Split 70% training - 15% validation - 15% testing
X, y = data[FITUR], data["miskin"]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)
print(f"\nPembagian Data -> Train: {len(X_tr)} | Val: {len(X_val)} | Test: {len(X_te)}")


def evaluasi(mdl, X_eval, y_eval):
    p = mdl.predict(X_eval)
    mse = mean_squared_error(y_eval, p)
    # Galat persentase hanya terdefinisi untuk nilai aktual selain nol.
    aktual = np.asarray(y_eval)
    valid = aktual != 0
    mdape = (np.median(np.abs((aktual[valid] - p[valid]) / aktual[valid])) * 100
             if valid.any() else np.nan)
    return {
        "MAE": float(mean_absolute_error(y_eval, p)),
        "MSE": float(mse),
        "RMSE": float(mse ** 0.5),
        "MAPE": float(mean_absolute_percentage_error(y_eval, p) * 100),
        "MdAPE": float(mdape),
        "R2": float(r2_score(y_eval, p)),
    }


# 4. Eksperimen BPNN (minimal 3 konfigurasi sesuai ketentuan PDF)
EKSPERIMEN = [
    ("Model 1", (8,), 0.01, 300, 16),
    ("Model 2", (16, 8), 0.01, 300, 16),
    ("Model 3", (32, 16, 8), 0.001, 500, 16),
]
hasil_val, hasil_lengkap, model = [], [], {}
for nama, hidden, lr, epoch, batch in EKSPERIMEN:
    arsitektur_str = f"4-{'-'.join(map(str, hidden))}-1"
    m = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            learning_rate_init=lr,
            max_iter=epoch,
            batch_size=batch,
            n_iter_no_change=epoch,
            random_state=42,
        ),
    )
    m.fit(X_tr, y_tr)
    model[nama] = m
    metrik_val = evaluasi(m, X_val, y_val)
    metrik_test = evaluasi(m, X_te, y_te)
    info_dasar = {
        "model": nama,
        "arsitektur": arsitektur_str,
        "hidden_layer": len(hidden),
        "hidden": "-".join(map(str, hidden)),
        "lr": lr,
        "epoch": epoch,
        "batch": batch,
    }
    hasil_val.append({**info_dasar, **metrik_val})
    hasil_lengkap.append({
        **info_dasar,
        **{f"val_{k}": v for k, v in metrik_val.items()},
        **{f"test_{k}": v for k, v in metrik_test.items()},
        "final_loss": float(m[-1].loss_curve_[-1]),
    })

tabel = pd.DataFrame(hasil_val)
tabel_lengkap = pd.DataFrame(hasil_lengkap)
print("\nHASIL VALIDASI\n", tabel.round(4).to_string(index=False))
tabel.to_csv(BASE_DIR / "hasil_eksperimen.csv", index=False)
tabel_lengkap.to_csv(BASE_DIR / "hasil_eksperimen_lengkap.csv", index=False)

# 5. Model terbaik dipilih berdasarkan RMSE validasi terkecil, dinilai pada data testing
terbaik = tabel.loc[tabel["RMSE"].idxmin(), "model"]
skor = evaluasi(model[terbaik], X_te, y_te)
print("\nTerbaik:", terbaik, "| Test:", {k: round(v, 4) for k, v in skor.items()})

wilayah = df.loc[data.index, list(df.columns[:2])].copy()
wilayah.columns = ["provinsi", "kabkota"]
wilayah["provinsi"] = wilayah["provinsi"].astype(str).str.strip()
wilayah["kabkota"] = wilayah["kabkota"].astype(str).str.strip()

scaler_terbaik = model[terbaik][0]
preprocessing_info = {
    "baris_awal": baris_awal,
    "baris_missing": baris_missing,
    "missing_per_kolom": missing_per_kolom,
    "baris_duplikat": baris_duplikat,
    "baris_bersih": baris_bersih,
    "n_train": len(X_tr),
    "n_val": len(X_val),
    "n_test": len(X_te),
    "scaler_mean": dict(zip(FITUR, scaler_terbaik.mean_.round(4).tolist())),
    "scaler_std": dict(zip(FITUR, scaler_terbaik.scale_.round(4).tolist())),
    "kolom_asli": kolom_asli,
}

joblib.dump(
    {
        "data": wilayah.join(data),
        "tabel": tabel,
        "tabel_lengkap": tabel_lengkap,
        "outlier": outlier_df,
        "korelasi": korelasi_df,
        "preprocessing": preprocessing_info,
        "model": model[terbaik],
        "semua_model": model,
        "nama": terbaik,
        "skor": skor,
        "info": tabel[tabel.model == terbaik].iloc[0].to_dict(),
        "min": X.min().to_dict(),
        "max": X.max().to_dict(),
        "median": X.median().to_dict(),
    },
    BASE_DIR / "model.joblib",
)

# 6. Grafik untuk laporan dan aplikasi (palet monoton slate-gray yang lembut di mata)
plt.rcParams.update({
    "figure.facecolor": "#FAFBFB",
    "axes.facecolor": "#FAFBFB",
    "axes.edgecolor": "#CBD2D9",
    "axes.labelcolor": "#1F2933",
    "xtick.color": "#3E4C59",
    "ytick.color": "#3E4C59",
    "text.color": "#1F2933",
})

# 6a. Kurva loss seluruh eksperimen BPNN
plt.figure(figsize=(8, 5))
palet_garis = {"Model 1": "#1F2933", "Model 2": "#616E7C", "Model 3": "#9AA5B1"}
gaya_garis = {"Model 1": "-", "Model 2": "--", "Model 3": "-."}
for nama, hidden, lr, epoch, batch in EKSPERIMEN:
    kurva = model[nama][-1].loss_curve_
    lbl = f"{nama} ({'-'.join(map(str, hidden))}, lr={lr}, ep={epoch})"
    lw = 2.4 if nama == terbaik else 1.7
    plt.plot(
        range(1, len(kurva) + 1),
        kurva,
        label=lbl,
        linewidth=lw,
        color=palet_garis[nama],
        linestyle=gaya_garis[nama],
    )
plt.title("Kurva Loss Training Eksperimen BPNN")
plt.xlabel("Epoch")
plt.ylabel("Training Loss (Squared Error / 2)")
plt.grid(True, linestyle="--", alpha=0.35, color="#CBD2D9")
plt.legend(frameon=True, facecolor="#FAFBFB", edgecolor="#CBD2D9")
plt.tight_layout()
plt.savefig(BASE_DIR / "loss.png", dpi=150)
plt.close()

# 6b. Scatter Aktual vs Prediksi pada data testing (model terbaik)
p_te = model[terbaik].predict(X_te)
plt.figure(figsize=(6.8, 5.5))
plt.scatter(
    y_te,
    p_te,
    alpha=0.82,
    color="#475569",
    edgecolors="#FAFBFB",
    s=58,
    label="Data Testing (n=78)",
)
batas_min = min(float(y_te.min()), float(p_te.min()))
batas_max = max(float(y_te.max()), float(p_te.max()))
plt.plot(
    [batas_min, batas_max],
    [batas_min, batas_max],
    "--",
    color="#1F2933",
    linewidth=1.5,
    label="Garis Ideal (y = x)",
)
plt.title(f"Aktual vs Prediksi Data Testing — {terbaik} (RMSE={skor['RMSE']:.2f}%, R²={skor['R2']:.3f})")
plt.xlabel("Persentase Kemiskinan Aktual (%)")
plt.ylabel("Persentase Kemiskinan Prediksi (%)")
plt.grid(True, linestyle="--", alpha=0.35, color="#CBD2D9")
plt.legend(frameon=True, facecolor="#FAFBFB", edgecolor="#CBD2D9")
plt.tight_layout()
plt.savefig(BASE_DIR / "aktual_vs_prediksi.png", dpi=150)
plt.close()

# 6c. Grafik Perbandingan Metrik Validasi ke-3 Eksperimen
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
warna_bar = ["#334155", "#64748B", "#94A3B8"]
axes[0].bar(tabel["model"], tabel["RMSE"], color=warna_bar, width=0.5)
axes[0].set_title("Perbandingan RMSE Validasi (Lebih Kecil Lebih Baik)")
axes[0].set_ylabel("RMSE (%)")
axes[0].grid(axis="y", linestyle="--", alpha=0.35, color="#CBD2D9")
for idx, val in enumerate(tabel["RMSE"]):
    axes[0].text(idx, val + 0.08, f"{val:.3f}", ha="center", fontsize=9, fontweight="bold", color="#1F2933")

axes[1].bar(tabel["model"], tabel["R2"], color=warna_bar, width=0.5)
axes[1].set_title("Perbandingan R² Validasi (Lebih Besar Lebih Baik)")
axes[1].set_ylabel("Skor R²")
axes[1].set_ylim(0, max(0.65, float(tabel["R2"].max()) + 0.12))
axes[1].grid(axis="y", linestyle="--", alpha=0.35, color="#CBD2D9")
for idx, val in enumerate(tabel["R2"]):
    axes[1].text(idx, val + 0.015, f"{val:.3f}", ha="center", fontsize=9, fontweight="bold", color="#1F2933")

plt.tight_layout()
plt.savefig(BASE_DIR / "perbandingan_model.png", dpi=150)
plt.close()

# 6d. Boxplot Distribusi & Outlier Variabel
fig, axes = plt.subplots(1, 5, figsize=(12, 4.2))
judul_singkat = {
    "rls": "RLS (Tahun)",
    "uhh": "UHH (Tahun)",
    "tpt": "TPT (%)",
    "tpak": "TPAK (%)",
    "miskin": "Kemiskinan P0 (%)",
}
for ax, kol in zip(axes, FITUR + ["miskin"]):
    ax.boxplot(
        data[kol],
        patch_artist=True,
        boxprops=dict(facecolor="#E2E8F0", color="#475569"),
        whiskerprops=dict(color="#475569"),
        capprops=dict(color="#475569"),
        flierprops=dict(markeredgecolor="#64748B", markersize=4.5),
        medianprops=dict(color="#1E293B", linewidth=2),
    )
    ax.set_title(judul_singkat[kol], fontsize=10)
    ax.set_xticks([])
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD2D9")
fig.suptitle("Boxplot Distribusi Variabel & Deteksi Outlier (514 Kab/Kota)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(BASE_DIR / "boxplot_fitur.png", dpi=150, bbox_inches="tight")
plt.close()

# 6e. Heatmap Korelasi Antarvariabel (palet netral abu-slate lembut)
fig, ax = plt.subplots(figsize=(7.2, 5.6))
kols = FITUR + ["miskin"]
lbls = ["RLS", "UHH", "TPT", "TPAK", "Miskin (P0)"]
mat = korelasi_df.loc[kols, kols].values
im = ax.imshow(mat, cmap="Greys", vmin=-0.8, vmax=1.0)
ax.set_xticks(range(len(lbls)))
ax.set_yticks(range(len(lbls)))
ax.set_xticklabels(lbls)
ax.set_yticklabels(lbls)
for i in range(len(lbls)):
    for j in range(len(lbls)):
        warna_teks = "#FAFBFB" if mat[i, j] > 0.35 else "#1F2933"
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color=warna_teks, fontsize=10, fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Koefisien Korelasi Pearson (r)")
ax.set_title("Matriks Korelasi Fitur dan Target Kemiskinan (P0)")
plt.tight_layout()
plt.savefig(BASE_DIR / "korelasi_fitur.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSeluruh file model, CSV analisis, dan grafik berhasil diperbarui.")

