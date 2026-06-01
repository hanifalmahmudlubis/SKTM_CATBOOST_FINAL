"""
interpretasi_shap.py
====================

Interpretasi SHAP untuk model final CatBoost — Rekomendasi Kelayakan SKTM.

Tujuan:
    Menjelaskan prediksi model final yang sudah disimpan dalam format .cbm
    menggunakan SHAP, baik secara global maupun lokal.

Cakupan:
    BAGIAN 1 — Konfigurasi & Import Library
    BAGIAN 2 — Load Model Final, Metadata, dan Data Test
    BAGIAN 3 — Hitung SHAP Values
    BAGIAN 4 — SHAP Global Explanation
               - Summary bar plot
               - Summary dot plot
               - Feature importance CSV
    BAGIAN 5 — SHAP Dependence Plot untuk 3 Fitur Terpenting
    BAGIAN 6 — SHAP Local Explanation
               - Waterfall plot contoh prediksi Layak
               - Waterfall plot contoh prediksi Tidak Layak
    BAGIAN 7 — Ringkasan Akhir

Catatan:
    File ini TIDAK melakukan training ulang.
    File ini memakai model final:
        models/catboost_final.cbm

Output:
    outputs/shap/

Jalankan:
    python interpretasi_shap.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — KONFIGURASI & IMPORT LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")

try:
    import shap
except ImportError as e:
    raise ImportError(
        "Library SHAP belum terinstall. Install dulu dengan: pip install shap"
    ) from e


# ─────────────────────────────────────────────────────────────────────────────
# Konfigurasi path
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR = os.path.join("outputs", "shap")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Path kandidat dibuat agar script fleksibel:
# - Bisa dijalankan di project lokal
# - Bisa juga dijalankan dari environment notebook / sandbox
MODEL_PATH_CANDIDATES = [
    os.path.join("models", "catboost_final.cbm"),
    "catboost_final.cbm",
    os.path.join("outputs", "training", "catboost_model.cbm"),
    os.path.join("/mnt", "data", "catboost_final.cbm"),
]

METADATA_PATH_CANDIDATES = [
    os.path.join("models", "model_metadata.pkl"),
    os.path.join("outputs", "training", "pipeline_meta.pkl"),
    "model_metadata.pkl",
    os.path.join("/mnt", "data", "model_metadata.pkl"),
]

DATASET_PATH_CANDIDATES = [
    "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    os.path.join("/mnt", "data", "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Konstanta dataset dan pipeline
# ─────────────────────────────────────────────────────────────────────────────

TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

KONSTAN_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

LEAKAGE_COLS = [
    "gaji",
    "atap",
    "mampu beli baju 2x setahun",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SAMPLE_SHAP = 100
MAX_DISPLAY = 15


# ─────────────────────────────────────────────────────────────────────────────
# Konfigurasi plot
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.dpi": 130,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ─────────────────────────────────────────────────────────────────────────────
# Fungsi utilitas
# ─────────────────────────────────────────────────────────────────────────────

def sep(teks, lebar=72):
    """Cetak separator bagian utama."""
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)


def sub(teks):
    """Cetak separator sub-bagian."""
    print(f"\n  {'─' * 62}")
    print(f"  {teks}")
    print(f"  {'─' * 62}")


def cari_file(candidates, nama):
    """
    Mengembalikan path pertama yang ditemukan dari daftar kandidat.
    """
    for path in candidates:
        if os.path.exists(path):
            return path

    daftar = "\n".join([f"    - {p}" for p in candidates])
    raise FileNotFoundError(
        f"{nama} tidak ditemukan. Lokasi yang dicari:\n{daftar}"
    )


def simpan_plot(nama_file):
    """
    Simpan plot aktif ke OUTPUT_DIR lalu tutup figure.
    """
    path = os.path.join(OUTPUT_DIR, nama_file)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=130)
    plt.close()
    print(f"  [PLOT] Disimpan -> {path}")
    return path


def load_metadata_aman(metadata_path):
    """
    Load metadata dengan joblib.
    Jika gagal, script tetap lanjut memakai dataset Excel untuk recreate split.
    """
    try:
        meta = joblib.load(metadata_path)
        print(f"  [OK] Metadata berhasil dibaca -> {metadata_path}")
        return meta
    except Exception as e:
        print(f"  [WARNING] Metadata gagal dibaca: {e}")
        print("  [INFO] Script akan recreate X_test dan y_test dari dataset Excel.")
        return None


def siapkan_data_dari_excel(dataset_path):
    """
    Membaca dataset Excel, menghapus kolom konstan dan leakage,
    lalu membuat ulang split train-test sesuai training.py.
    """
    df = pd.read_excel(dataset_path)

    drop_cols = [c for c in KONSTAN_COLS + LEAKAGE_COLS if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan di dataset.")

    y = df[TARGET_COL].map(LABEL_MAP)
    if y.isnull().any():
        nilai_aneh = df.loc[y.isnull(), TARGET_COL].unique().tolist()
        raise ValueError(f"Ada nilai target yang tidak sesuai LABEL_MAP: {nilai_aneh}")

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X = df[feature_cols].copy()

    cat_features = [
        c for c in feature_cols
        if str(X[c].dtype) in ("object", "string", "str")
    ]
    num_features = [c for c in feature_cols if c not in cat_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return {
        "X": X,
        "y": y,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "cat_features": cat_features,
        "num_features": num_features,
    }


def ambil_data_test(meta, dataset_path):
    """
    Mengambil X_test, y_test, dan daftar fitur.

    Prioritas:
        1. Metadata, jika lengkap dan berhasil dibaca.
        2. Recreate dari Excel, jika metadata tidak lengkap/gagal dibaca.
    """
    if meta is not None:
        required = ["X_test", "y_test", "feature_cols", "cat_features"]
        lengkap = all(k in meta for k in required)

        if lengkap:
            X_test = meta["X_test"].copy()
            y_test = meta["y_test"].copy()
            feature_cols = list(meta["feature_cols"])
            cat_features = list(meta["cat_features"])
            num_features = list(meta.get(
                "num_features",
                [c for c in feature_cols if c not in cat_features]
            ))

            # Pastikan urutan kolom sama dengan saat training.
            X_test = X_test[feature_cols].copy()

            return {
                "X_test": X_test,
                "y_test": y_test,
                "feature_cols": feature_cols,
                "cat_features": cat_features,
                "num_features": num_features,
                "source": "metadata",
            }

        print("  [WARNING] Metadata tidak lengkap. Recreate data dari Excel.")

    data = siapkan_data_dari_excel(dataset_path)
    data["source"] = "excel_recreate_split"
    return data


def pilih_sample_test(X_test, y_test, n_sample=N_SAMPLE_SHAP):
    """
    Ambil sample 50-100 baris dari test set.
    Jika test set <= 100, seluruh test set digunakan.
    """
    n = min(n_sample, len(X_test))

    if len(X_test) <= n:
        return X_test.copy(), y_test.copy()

    # Stratified sampling sederhana agar dua kelas tetap terwakili.
    tmp = X_test.copy()
    tmp["_target_"] = y_test.values if hasattr(y_test, "values") else y_test

    sample = (
        tmp.groupby("_target_", group_keys=False)
           .apply(lambda d: d.sample(
               n=max(1, int(round(n * len(d) / len(tmp)))),
               random_state=RANDOM_STATE
           ))
    )

    # Jika karena pembulatan jumlahnya kurang/lebih, rapikan.
    if len(sample) > n:
        sample = sample.sample(n=n, random_state=RANDOM_STATE)
    elif len(sample) < n:
        sisa = tmp.drop(index=sample.index)
        tambahan = sisa.sample(n=n-len(sample), random_state=RANDOM_STATE)
        sample = pd.concat([sample, tambahan], axis=0)

    sample = sample.sort_index()
    y_sample = sample["_target_"].copy()
    X_sample = sample.drop(columns=["_target_"]).copy()

    return X_sample, y_sample


def hitung_shap_native(model, X_data, y_data, cat_features):
    """
    Hitung SHAP values memakai fungsi native CatBoost.

    Output CatBoost ShapValues:
        shape = (n_sample, n_features + 1)
        Kolom terakhir = expected value / base value
    """
    pool = Pool(X_data, y_data, cat_features=cat_features)
    shap_raw = model.get_feature_importance(pool, type="ShapValues")
    shap_raw = np.asarray(shap_raw)

    shap_values = shap_raw[:, :-1]
    base_values = shap_raw[:, -1]

    return shap_values, base_values


def buat_feature_importance(shap_values, feature_cols):
    """
    Hitung mean absolute SHAP untuk ranking fitur global.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)

    df_imp = pd.DataFrame({
        "fitur": feature_cols,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)

    return df_imp.reset_index(drop=True)


def simpan_summary_bar(shap_values, X_sample):
    """
    SHAP summary bar plot.
    """
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False,
        max_display=MAX_DISPLAY,
    )
    plt.title("SHAP Summary Bar Plot — Fitur Global Terpenting", fontweight="bold")
    return simpan_plot("S1_summary_bar_global.png")


def simpan_summary_dot(shap_values, X_sample):
    """
    SHAP summary dot plot.
    """
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False,
        max_display=MAX_DISPLAY,
    )
    plt.title("SHAP Summary Dot Plot — Sebaran Dampak Fitur", fontweight="bold")
    return simpan_plot("S2_summary_dot_global.png")


def simpan_dependence_plot(shap_values, X_sample, feature_cols, feature_name, urutan):
    """
    Simpan dependence plot untuk satu fitur.

    Strategi:
        - Coba gunakan shap.dependence_plot.
        - Jika gagal karena fitur kategorikal/object, gunakan plot manual:
          kategori vs rata-rata SHAP.
    """
    nama_aman = (
        feature_name.replace(" ", "_")
                    .replace("/", "_")
                    .replace("\\", "_")
                    .replace(":", "_")
    )
    output_name = f"S{2 + urutan}_dependence_{urutan}_{nama_aman}.png"

    try:
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            feature_name,
            shap_values,
            X_sample,
            show=False,
            interaction_index=None,
        )
        plt.title(
            f"SHAP Dependence Plot — {feature_name}",
            fontweight="bold"
        )
        return simpan_plot(output_name)

    except Exception as e:
        print(f"  [INFO] shap.dependence_plot gagal untuk '{feature_name}': {e}")
        print("  [INFO] Menggunakan dependence plot manual.")

        idx = feature_cols.index(feature_name)
        x = X_sample[feature_name]
        y = shap_values[:, idx]

        fig, ax = plt.subplots(figsize=(10, 6))

        if pd.api.types.is_numeric_dtype(x):
            ax.scatter(x, y, alpha=0.75, edgecolor="white", linewidth=0.4)
            ax.set_xlabel(feature_name)
            ax.set_ylabel("SHAP value")
            ax.set_title(
                f"SHAP Dependence Plot — {feature_name}",
                fontweight="bold"
            )
        else:
            tmp = pd.DataFrame({
                "kategori": x.astype(str).values,
                "shap_value": y,
            })
            agg = (
                tmp.groupby("kategori", as_index=False)
                   .agg(mean_shap=("shap_value", "mean"),
                        count=("shap_value", "size"))
                   .sort_values("mean_shap", ascending=False)
            )

            bars = ax.bar(
                agg["kategori"],
                agg["mean_shap"],
                edgecolor="white"
            )

            ax.axhline(0, color="black", linewidth=1, linestyle="--")
            ax.set_xlabel(feature_name)
            ax.set_ylabel("Mean SHAP value")
            ax.set_title(
                f"SHAP Dependence Plot Manual — {feature_name}\n"
                "Kategori vs Rata-rata Dampak SHAP",
                fontweight="bold"
            )
            ax.tick_params(axis="x", rotation=20)

            for bar, count in zip(bars, agg["count"]):
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h,
                    f"n={count}",
                    ha="center",
                    va="bottom" if h >= 0 else "top",
                    fontsize=8,
                )

        fig.tight_layout()
        return simpan_plot(output_name)


def pilih_indeks_lokal(model, X_test, y_test, cat_features):
    """
    Pilih 1 contoh prediksi Layak dan 1 contoh prediksi Tidak Layak.

    Prioritas:
        - Berdasarkan hasil prediksi model.
        - Jika salah satu kelas tidak muncul pada prediksi,
          gunakan probabilitas tertinggi/rendah sebagai fallback.
    """
    pool_test = Pool(X_test, y_test, cat_features=cat_features)
    y_pred = np.asarray(model.predict(pool_test)).reshape(-1).astype(int)
    y_prob = model.predict_proba(pool_test)[:, 1]

    idx_layak_candidates = np.where(y_pred == 1)[0]
    idx_tidak_candidates = np.where(y_pred == 0)[0]

    if len(idx_layak_candidates) > 0:
        idx_layak = int(idx_layak_candidates[np.argmax(y_prob[idx_layak_candidates])])
    else:
        idx_layak = int(np.argmax(y_prob))

    if len(idx_tidak_candidates) > 0:
        idx_tidak = int(idx_tidak_candidates[np.argmin(y_prob[idx_tidak_candidates])])
    else:
        idx_tidak = int(np.argmin(y_prob))

    return idx_layak, idx_tidak, y_pred, y_prob


def simpan_waterfall(
    shap_values_full,
    base_values_full,
    X_test,
    y_test,
    y_pred,
    y_prob,
    feature_cols,
    idx,
    nama_file,
    judul,
):
    """
    Simpan SHAP waterfall plot untuk satu observasi.
    """
    expected = base_values_full[idx]
    values = shap_values_full[idx]
    data_row = X_test.iloc[idx]

    explanation = shap.Explanation(
        values=values,
        base_values=expected,
        data=data_row.values,
        feature_names=feature_cols,
    )

    try:
        plt.figure(figsize=(10, 7))
        shap.plots.waterfall(
            explanation,
            show=False,
            max_display=MAX_DISPLAY,
        )
        plt.title(judul, fontweight="bold")
        path = simpan_plot(nama_file)

    except Exception as e:
        print(f"  [INFO] Waterfall SHAP gagal untuk index {idx}: {e}")
        print("  [INFO] Menggunakan plot kontribusi manual.")

        tmp = pd.DataFrame({
            "fitur": feature_cols,
            "nilai": data_row.values,
            "shap_value": values,
            "abs_shap": np.abs(values),
        }).sort_values("abs_shap", ascending=False).head(MAX_DISPLAY)

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(tmp["fitur"], tmp["shap_value"], edgecolor="white")
        ax.axvline(0, color="black", linewidth=1)
        ax.invert_yaxis()
        ax.set_xlabel("SHAP value")
        ax.set_title(judul, fontweight="bold")

        for i, (_, row) in enumerate(tmp.iterrows()):
            ax.text(
                row["shap_value"],
                i,
                f"  {row['nilai']}",
                va="center",
                fontsize=8,
            )

        path = simpan_plot(nama_file)

    info = {
        "index_test": int(idx),
        "aktual": LABEL_INV.get(int(y_test.iloc[idx] if hasattr(y_test, "iloc") else y_test[idx]), "-"),
        "prediksi": LABEL_INV.get(int(y_pred[idx]), "-"),
        "prob_layak": float(y_prob[idx]),
        "prob_tidak_layak": float(1 - y_prob[idx]),
        "plot": path,
    }

    return info


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — LOAD MODEL FINAL, METADATA, DAN DATA TEST
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 2 — LOAD MODEL FINAL, METADATA, DAN DATA TEST")

model_path = cari_file(MODEL_PATH_CANDIDATES, "Model final .cbm")
metadata_path = None
dataset_path = cari_file(DATASET_PATH_CANDIDATES, "Dataset Excel")

for p in METADATA_PATH_CANDIDATES:
    if os.path.exists(p):
        metadata_path = p
        break

print(f"\n  Model final : {model_path}")
print(f"  Dataset     : {dataset_path}")
print(f"  Metadata    : {metadata_path if metadata_path else 'Tidak ditemukan, fallback ke Excel'}")

model = CatBoostClassifier()
model.load_model(model_path)
print("  [OK] Model final berhasil dimuat.")

meta = load_metadata_aman(metadata_path) if metadata_path else None
data_test = ambil_data_test(meta, dataset_path)

X_test = data_test["X_test"].copy()
y_test = data_test["y_test"].copy()
feature_cols = list(data_test["feature_cols"])
cat_features = list(data_test["cat_features"])
num_features = list(data_test.get("num_features", [c for c in feature_cols if c not in cat_features]))

# Pastikan tidak ada kolom leakage/konstan masuk lagi.
kolom_terlarang = [c for c in KONSTAN_COLS + LEAKAGE_COLS if c in feature_cols]
if kolom_terlarang:
    raise ValueError(
        "Masih ada kolom konstan/leakage di feature_cols: "
        f"{kolom_terlarang}. Periksa pipeline training."
    )

X_test = X_test[feature_cols].copy()

print(f"\n  Sumber data test : {data_test['source']}")
print(f"  Jumlah test set  : {len(X_test)} baris")
print(f"  Total fitur      : {len(feature_cols)}")
print(f"  Fitur kategorikal: {len(cat_features)}")
print(f"  Fitur numerik    : {len(num_features)}")
print(f"  Kolom fitur      : {feature_cols}")

X_sample, y_sample = pilih_sample_test(X_test, y_test, n_sample=N_SAMPLE_SHAP)

print(f"\n  Sample SHAP      : {len(X_sample)} baris")
print("  Distribusi sample:")
print(y_sample.value_counts().rename(index=LABEL_INV).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — HITUNG SHAP VALUES
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 3 — HITUNG SHAP VALUES")

print("""
  SHAP values dihitung menggunakan fungsi native CatBoost:
      model.get_feature_importance(Pool(...), type="ShapValues")

  Alasan:
    - Lebih aman untuk model CatBoost dengan fitur kategorikal.
    - Tidak perlu manual encoding fitur object/kategorikal.
    - Konsisten dengan model final .cbm yang disimpan.
""")

shap_values_sample, base_values_sample = hitung_shap_native(
    model=model,
    X_data=X_sample,
    y_data=y_sample,
    cat_features=cat_features,
)

print(f"  Shape SHAP sample : {shap_values_sample.shape}")
print(f"  Shape base values : {base_values_sample.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — SHAP GLOBAL EXPLANATION
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 4 — SHAP GLOBAL EXPLANATION")

# ── 4.1 Feature importance global ────────────────────────────────────────────
sub("4.1 — Feature Importance Global berdasarkan Mean Absolute SHAP")

df_importance = buat_feature_importance(shap_values_sample, feature_cols)
importance_path = os.path.join(OUTPUT_DIR, "S0_shap_feature_importance.csv")
df_importance.to_csv(importance_path, index=False)

print(f"\n  [CSV] Feature importance disimpan -> {importance_path}")
print("\n  Top 10 fitur paling berpengaruh:")
print(df_importance.head(10).to_string(index=False))

# ── 4.2 SHAP Summary Bar Plot ────────────────────────────────────────────────
sub("4.2 — SHAP Summary Bar Plot")
bar_path = simpan_summary_bar(shap_values_sample, X_sample)

# ── 4.3 SHAP Summary Dot Plot ────────────────────────────────────────────────
sub("4.3 — SHAP Summary Dot Plot")
dot_path = simpan_summary_dot(shap_values_sample, X_sample)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — SHAP DEPENDENCE PLOT UNTUK 3 FITUR TERPENTING
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 5 — SHAP DEPENDENCE PLOT UNTUK 3 FITUR TERPENTING")

top3_features = df_importance.head(3)["fitur"].tolist()
dependence_paths = []

print(f"\n  3 fitur terpenting berdasarkan mean |SHAP|: {top3_features}")

for i, fitur in enumerate(top3_features, start=1):
    sub(f"Dependence Plot {i}: {fitur}")
    path = simpan_dependence_plot(
        shap_values=shap_values_sample,
        X_sample=X_sample,
        feature_cols=feature_cols,
        feature_name=fitur,
        urutan=i,
    )
    dependence_paths.append(path)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — SHAP LOCAL EXPLANATION
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 6 — SHAP LOCAL EXPLANATION")

print("""
  Local explanation digunakan untuk menjelaskan prediksi individu.
  Dipilih:
    - 1 contoh yang diprediksi LAYAK
    - 1 contoh yang diprediksi TIDAK LAYAK
""")

# Hitung SHAP untuk seluruh test set agar pemilihan contoh lebih aman.
shap_values_full, base_values_full = hitung_shap_native(
    model=model,
    X_data=X_test,
    y_data=y_test,
    cat_features=cat_features,
)

idx_layak, idx_tidak, y_pred_test, y_prob_test = pilih_indeks_lokal(
    model=model,
    X_test=X_test,
    y_test=y_test,
    cat_features=cat_features,
)

sub("6.1 — Waterfall Plot: Contoh Prediksi LAYAK")
info_layak = simpan_waterfall(
    shap_values_full=shap_values_full,
    base_values_full=base_values_full,
    X_test=X_test,
    y_test=y_test,
    y_pred=y_pred_test,
    y_prob=y_prob_test,
    feature_cols=feature_cols,
    idx=idx_layak,
    nama_file="S6_waterfall_prediksi_layak.png",
    judul="SHAP Waterfall Plot — Contoh Prediksi LAYAK",
)

print(f"""
  Index test       : {info_layak['index_test']}
  Aktual           : {info_layak['aktual']}
  Prediksi         : {info_layak['prediksi']}
  Prob. Layak      : {info_layak['prob_layak']:.4f}
  Prob. Tdk Layak  : {info_layak['prob_tidak_layak']:.4f}
""")

sub("6.2 — Waterfall Plot: Contoh Prediksi TIDAK LAYAK")
info_tidak = simpan_waterfall(
    shap_values_full=shap_values_full,
    base_values_full=base_values_full,
    X_test=X_test,
    y_test=y_test,
    y_pred=y_pred_test,
    y_prob=y_prob_test,
    feature_cols=feature_cols,
    idx=idx_tidak,
    nama_file="S7_waterfall_prediksi_tidak_layak.png",
    judul="SHAP Waterfall Plot — Contoh Prediksi TIDAK LAYAK",
)

print(f"""
  Index test       : {info_tidak['index_test']}
  Aktual           : {info_tidak['aktual']}
  Prediksi         : {info_tidak['prediksi']}
  Prob. Layak      : {info_tidak['prob_layak']:.4f}
  Prob. Tdk Layak  : {info_tidak['prob_tidak_layak']:.4f}
""")

# Simpan detail local explanation
local_info = pd.DataFrame([info_layak, info_tidak])
local_path = os.path.join(OUTPUT_DIR, "S8_local_explanation_examples.csv")
local_info.to_csv(local_path, index=False)
print(f"  [CSV] Detail contoh lokal disimpan -> {local_path}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 7 — RINGKASAN AKHIR")

ringkasan_lines = []
ringkasan_lines.append("RINGKASAN INTERPRETASI SHAP — MODEL FINAL CATBOOST SKTM")
ringkasan_lines.append("=" * 72)
ringkasan_lines.append("")
ringkasan_lines.append("A. MODEL DAN DATA")
ringkasan_lines.append("-" * 72)
ringkasan_lines.append(f"Model final          : {model_path}")
ringkasan_lines.append(f"Dataset              : {dataset_path}")
ringkasan_lines.append(f"Metadata             : {metadata_path if metadata_path else '-'}")
ringkasan_lines.append(f"Sumber X_test        : {data_test['source']}")
ringkasan_lines.append(f"Jumlah test set      : {len(X_test)}")
ringkasan_lines.append(f"Jumlah sample SHAP   : {len(X_sample)}")
ringkasan_lines.append(f"Jumlah fitur         : {len(feature_cols)}")
ringkasan_lines.append(f"Fitur kategorikal    : {len(cat_features)}")
ringkasan_lines.append(f"Fitur numerik        : {len(num_features)}")
ringkasan_lines.append("")

ringkasan_lines.append("B. TOP 10 FITUR GLOBAL BERDASARKAN MEAN ABSOLUTE SHAP")
ringkasan_lines.append("-" * 72)
for i, row in df_importance.head(10).iterrows():
    ringkasan_lines.append(
        f"{i+1:>2}. {row['fitur']:<40} | mean |SHAP| = {row['mean_abs_shap']:.6f}"
    )
ringkasan_lines.append("")

ringkasan_lines.append("C. PLOT YANG DIHASILKAN")
ringkasan_lines.append("-" * 72)
ringkasan_lines.append(f"Summary bar plot     : {bar_path}")
ringkasan_lines.append(f"Summary dot plot     : {dot_path}")
for p in dependence_paths:
    ringkasan_lines.append(f"Dependence plot      : {p}")
ringkasan_lines.append(f"Waterfall Layak      : {info_layak['plot']}")
ringkasan_lines.append(f"Waterfall Tdk Layak  : {info_tidak['plot']}")
ringkasan_lines.append("")

ringkasan_lines.append("D. CONTOH PREDIKSI LOKAL")
ringkasan_lines.append("-" * 72)
ringkasan_lines.append(
    f"Contoh Layak         : index={info_layak['index_test']}, "
    f"aktual={info_layak['aktual']}, prediksi={info_layak['prediksi']}, "
    f"prob_layak={info_layak['prob_layak']:.4f}"
)
ringkasan_lines.append(
    f"Contoh Tidak Layak   : index={info_tidak['index_test']}, "
    f"aktual={info_tidak['aktual']}, prediksi={info_tidak['prediksi']}, "
    f"prob_layak={info_tidak['prob_layak']:.4f}"
)
ringkasan_lines.append("")

ringkasan_lines.append("E. CATATAN INTERPRETASI")
ringkasan_lines.append("-" * 72)
ringkasan_lines.append(
    "Nilai SHAP positif mendorong prediksi ke kelas Layak (label=1), "
    "sedangkan nilai SHAP negatif mendorong prediksi ke kelas Tidak Layak (label=0)."
)
ringkasan_lines.append(
    "Fitur leakage seperti 'gaji', 'atap', dan 'mampu beli baju 2x setahun' "
    "tidak digunakan dalam interpretasi karena sudah dihapus pada pipeline training."
)

ringkasan_text = "\n".join(ringkasan_lines)
print("\n" + ringkasan_text)

ringkasan_path = os.path.join(OUTPUT_DIR, "S9_ringkasan_interpretasi_shap.txt")
with open(ringkasan_path, "w", encoding="utf-8") as f:
    f.write(ringkasan_text)

print(f"\n  [TXT] Ringkasan SHAP disimpan -> {ringkasan_path}")
print("\n  SELESAI — interpretasi_shap.py")
