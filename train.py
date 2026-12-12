import sys, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FITUR = ["rls", "uhh", "tpt", "tpak"]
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
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", "."), errors="coerce")

# 1. Muat data
df = pd.read_csv(sys.argv[1], sep=None, engine="python", encoding="utf-8-sig")
data = pd.DataFrame({n: angka(df[cari(df.columns, k)]) for n, k in KUNCI.items()})

# 2. Preprocessing
print("Baris awal:", len(data))
print("Missing value:\n", data.isna().sum())
print("Duplikat:", data.duplicated().sum())
data = data.dropna().drop_duplicates()
print("Baris bersih:", len(data))
data.describe().to_csv("statistik_deskriptif.csv")

# 3. Split 70/15/15
X, y = data[FITUR], data["miskin"]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)
print(f"Train {len(X_tr)} | Val {len(X_val)} | Test {len(X_te)}")

def evaluasi(model, X, y):
    p = model.predict(X)
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse,
            "RMSE": mse ** 0.5, "R2": r2_score(y, p)}

# 4. Eksperimen BPNN (nama, hidden, learning rate, epoch, batch)
EKSPERIMEN = [
    ("Model 1", (8,), 0.01, 300, 16),
    ("Model 2", (16, 8), 0.01, 300, 16),
    ("Model 3", (32, 16, 8), 0.001, 500, 16),
]
hasil, model = [], {}
for nama, hidden, lr, epoch, batch in EKSPERIMEN:
    m = make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=hidden, activation="relu", solver="adam",
        learning_rate_init=lr, max_iter=epoch, batch_size=batch,
        n_iter_no_change=epoch, random_state=42))
    m.fit(X_tr, y_tr)
    model[nama] = m
    hasil.append({"model": nama, "hidden": "-".join(map(str, hidden)),
                  "lr": lr, "epoch": epoch, "batch": batch, **evaluasi(m, X_val, y_val)})

tabel = pd.DataFrame(hasil)
print("\nHASIL VALIDASI\n", tabel.round(4).to_string(index=False))
tabel.to_csv("hasil_eksperimen.csv", index=False)

# 5. Model terbaik dipilih dari validasi, dinilai sekali di test
terbaik = tabel.loc[tabel["RMSE"].idxmin(), "model"]
skor = evaluasi(model[terbaik], X_te, y_te)
print("\nTerbaik:", terbaik, "| Test:", {k: round(v, 4) for k, v in skor.items()})

wilayah = df.loc[data.index, list(df.columns[:2])]
wilayah.columns = ["provinsi", "kabkota"]

joblib.dump({"data": wilayah.join(data), "tabel": tabel,
             "model": model[terbaik], "nama": terbaik, "skor": skor,
             "info": tabel[tabel.model == terbaik].iloc[0].to_dict(),
             "min": X.min().to_dict(), "max": X.max().to_dict(),
             "median": X.median().to_dict()}, "model.joblib")

# 6. Grafik untuk laporan
import matplotlib.pyplot as plt
plt.plot(model[terbaik][-1].loss_curve_)
plt.title(f"Loss training {terbaik}"); plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.savefig("loss.png", dpi=150); plt.close()
p = model[terbaik].predict(X_te)
plt.scatter(y_te, p)
plt.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], "--")
plt.xlabel("Aktual (%)"); plt.ylabel("Prediksi (%)")
plt.savefig("aktual_vs_prediksi.png", dpi=150)
