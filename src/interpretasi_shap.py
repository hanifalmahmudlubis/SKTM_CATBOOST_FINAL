"""
interpretasi_shap.py
====================

Interpretasi SHAP untuk model final CatBoost — Sistem Rekomendasi Kelayakan SKTM.

Versi final ini disesuaikan dengan pipeline terbaru:
    16 fitur asli bersih
    +
    4 skor komposit
    -
    tanpa skor_kerentanan_total
    -
    tanpa fitur leakage

Tujuan:
    Menjelaskan prediksi model final yang sudah disimpan dalam format .cbm
    menggunakan SHAP, baik secara global maupun lokal.

Cakupan:
    BAGIAN 1 — Konfigurasi & Import Library
    BAGIAN 2 — Load Model Final, Metadata, Dataset, dan Data Test
    BAGIAN 3 — Validasi Pipeline SHAP
    BAGIAN 4 — Hitung SHAP Values Native CatBoost
    BAGIAN 5 — SHAP Global Explanation
               - Feature importance CSV
               - Summary bar plot
               - Summary dot plot manual yang aman untuk fitur kategorikal
    BAGIAN 6 — SHAP Dependence Plot untuk 3 Fitur Terpenting
    BAGIAN 7 — SHAP Local Explanation
               - Waterfall/contribution plot prediksi Layak
               - Waterfall/contribution plot prediksi Tidak Layak
               - CSV kontribusi fitur per individu
    BAGIAN 8 — Ringkasan Akhir

Catatan:
    File ini TIDAK melakukan training ulang.
    File ini membaca:
        models/catboost_final.cbm
        models/model_metadata.pkl
        DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx

Output:
    outputs/shap/

Jalankan:
    python interpretasi_shap.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — KONFIGURASI & IMPORT LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")

try:
    import shap
except ImportError as e:
    raise ImportError(
        "Library SHAP belum terinstall. Install dulu dengan: pip install shap"
    ) from e


# ─────────────────────────────────────────────────────────────────────────────
# Path project
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name.lower() == "src":
    BASE_DIR = SCRIPT_DIR.parent
else:
    BASE_DIR = SCRIPT_DIR

OUTPUT_DIR = BASE_DIR / "outputs" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH_CANDIDATES = [
    BASE_DIR / "models" / "catboost_final.cbm",
    BASE_DIR / "catboost_final.cbm",
    BASE_DIR / "outputs" / "training" / "catboost_model.cbm",
    Path.cwd() / "models" / "catboost_final.cbm",
    Path.cwd() / "catboost_final.cbm",
]

METADATA_PATH_CANDIDATES = [
    BASE_DIR / "models" / "model_metadata.pkl",
    BASE_DIR / "outputs" / "training" / "pipeline_meta.pkl",
    BASE_DIR / "model_metadata.pkl",
    Path.cwd() / "models" / "model_metadata.pkl",
    Path.cwd() / "model_metadata.pkl",
]

DATASET_PATH_CANDIDATES = [
    BASE_DIR / "data" / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    BASE_DIR / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    Path.cwd() / "data" / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    Path.cwd() / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
]


# ─────────────────────────────────────────────────────────────────────────────
# Konstanta dataset dan pipeline final
# ─────────────────────────────────────────────────────────────────────────────

TARGET_COL = "status kelayakan"

LABEL_MAP = {
    "layak": 1,
    "tidak layak": 0,
}

LABEL_INV = {
    1: "Layak",
    0: "Tidak Layak",
}

KONSTAN_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

LEAKAGE_COLS = [
    "gaji",
    "atap",
    "mampu beli baju 2x setahun",
]

SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

FORBIDDEN_SCORE_FEATURES = [
    "skor_kerentanan_total",
    "skor_total",
    "skor_kerentanan",
]

TOP3_DOMAIN_FEATURES = [
    "dinding",
    "tempat tinggal",
    "kegunaan kenderaan",
]

SCORE_COMPONENTS = {
    "skor_kondisi_hunian": [
        "tempat tinggal",
        "dinding",
        "dinding keseluruhan",
        "lantai",
        "bahan bakar memasak sehari hari",
    ],
    "skor_kemampuan_dasar": [
        "mampu berobat",
        "mampu menyekolahkan anak",
        "mampu beli makan yang bergizi",
        "frekuensi makan per hari",
        "konsumsi listrik",
    ],
    "skor_aset_kendaraan": [
        "punya mobil",
        "punya motor",
        "jumlah kenderaan",
        "kegunaan kenderaan",
    ],
    "skor_pendidikan_pekerjaan": [
        "pendidikan tertinggi",
        "pekerjaan",
    ],
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SAMPLE_SHAP = 100
MAX_DISPLAY = 15
TARGET_METRIK = 0.85


# ─────────────────────────────────────────────────────────────────────────────
# Konfigurasi plot
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.dpi": 130,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ══════════════════════════════════════════════════════════════════════════════
# UTILITAS UMUM
# ══════════════════════════════════════════════════════════════════════════════

def sep(teks, lebar=86):
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)


def sub(teks):
    print(f"\n  {'─' * 74}")
    print(f"  {teks}")
    print(f"  {'─' * 74}")


def cari_file(candidates, nama):
    for path in candidates:
        path = Path(path)
        if path.exists():
            return path

    daftar = "\n".join([f"    - {p}" for p in candidates])
    raise FileNotFoundError(f"{nama} tidak ditemukan. Lokasi yang dicari:\n{daftar}")


def simpan_fig(fig, nama_file):
    path = OUTPUT_DIR / nama_file
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return str(path)


def simpan_df(df, nama_file):
    path = OUTPUT_DIR / nama_file
    df.to_csv(path, index=False)
    print(f"  [CSV]  {path}")
    return str(path)


def normalisasi_teks(x):
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def skor_nilai(value, mapping, default=0.0):
    if pd.isna(value):
        return default

    if value in mapping:
        return mapping[value]

    value_str = str(value).strip().lower()
    return mapping.get(value_str, default)


def normalisasi_skor(nilai, maksimum):
    if maksimum <= 0:
        return 0.0
    return round((nilai / maksimum) * 100, 4)


def skor_listrik(value):
    try:
        v = float(value)
    except Exception:
        return 0.0

    if v <= 450:
        return 2.0
    if v <= 900:
        return 1.0
    return 0.0


def skor_jumlah_kenderaan(value):
    try:
        v = int(value)
    except Exception:
        return 0.0

    if v <= 0:
        return 2.0
    if v == 1:
        return 1.0
    return 0.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def pastikan_tanpa_skor_total(dataframe, daftar_fitur=None):
    kandidat = list(dataframe.columns)
    if daftar_fitur is not None:
        kandidat += list(daftar_fitur)

    ditemukan = []
    for col in kandidat:
        col_str = str(col).lower()
        for forbidden in FORBIDDEN_SCORE_FEATURES:
            if forbidden in col_str:
                ditemukan.append(col)

    if ditemukan:
        raise RuntimeError(
            "Ditemukan fitur skor total yang tidak boleh dipakai: "
            + str(sorted(set(ditemukan)))
        )


def pastikan_tanpa_leakage(feature_cols):
    terlarang = [c for c in KONSTAN_COLS + LEAKAGE_COLS if c in feature_cols]
    if terlarang:
        raise RuntimeError(
            "Masih ada fitur konstan/leakage di feature_cols: "
            + str(terlarang)
        )


def tambah_4_skor_komposit(df_input):
    """
    Membuat 4 skor komposit final:
    1. skor_kondisi_hunian
    2. skor_kemampuan_dasar
    3. skor_aset_kendaraan
    4. skor_pendidikan_pekerjaan

    Tidak membuat skor_kerentanan_total.
    """
    df_skor = df_input.copy()

    # Mapping skor kondisi hunian
    map_tempat_tinggal = {
        "menumpang": 3.0,
        "menyewa": 2.0,
        "milik sendiri": 0.0,
    }
    map_dinding = {
        "kayu": 3.0,
        "tembok kualitas rendah": 2.0,
        "tembok kualitas baik": 0.0,
    }
    map_dinding_keseluruhan = {
        "plester": 1.0,
        "beton": 0.0,
    }
    map_lantai = {
        "semen": 2.0,
        "keramik": 0.0,
    }
    map_bahan_bakar = {
        "kayu bakar": 2.0,
        "gas 3 kg": 1.0,
    }

    # Mapping skor kemampuan dasar
    map_tidak_iya = {
        "tidak": 2.0,
        "iya": 0.0,
    }
    map_frekuensi_makan = {
        2: 2.0,
        3: 0.0,
        "2": 2.0,
        "3": 0.0,
    }

    # Mapping skor aset kendaraan
    map_punya_mobil = {
        "tidak": 2.0,
        "iya": 0.0,
    }
    map_punya_motor = {
        "tidak": 1.0,
        "iya": 0.0,
    }
    map_kegunaan_kenderaan = {
        "tidak punya kenderaan": 2.0,
        "untuk bekerja": 1.0,
        "untuk mobilitas": 0.0,
    }

    # Mapping skor pendidikan dan pekerjaan
    map_pendidikan = {
        "sd": 3.0,
        "smp": 2.0,
        "sma": 1.0,
        "smk": 1.0,
        "d3": 0.0,
        "s1": 0.0,
    }
    map_pekerjaan = {
        "pemulung": 3.0,
        "pekerja lepas": 3.0,
        "buruh": 2.0,
        "tukang": 2.0,
        "pengemudi": 2.0,
        "sektor agro": 2.0,
        "pekerja jasa": 1.0,
        "pedagang": 1.0,
        "keamanan": 1.0,
        "karyawan": 0.0,
        "mandor": 0.0,
    }

    skor_kondisi_hunian = []
    skor_kemampuan_dasar = []
    skor_aset_kendaraan = []
    skor_pendidikan_pekerjaan = []

    for _, row in df_skor.iterrows():
        # A. Skor kondisi hunian, maksimum 11
        raw_hunian = 0.0
        raw_hunian += skor_nilai(row.get("tempat tinggal"), map_tempat_tinggal)
        raw_hunian += skor_nilai(row.get("dinding"), map_dinding)
        raw_hunian += skor_nilai(row.get("dinding keseluruhan"), map_dinding_keseluruhan)
        raw_hunian += skor_nilai(row.get("lantai"), map_lantai)
        raw_hunian += skor_nilai(row.get("bahan bakar memasak sehari hari"), map_bahan_bakar)
        skor_kondisi_hunian.append(normalisasi_skor(raw_hunian, 11.0))

        # B. Skor kemampuan dasar, maksimum 10
        raw_dasar = 0.0
        raw_dasar += skor_nilai(row.get("mampu berobat"), map_tidak_iya)
        raw_dasar += skor_nilai(row.get("mampu menyekolahkan anak"), map_tidak_iya)
        raw_dasar += skor_nilai(row.get("mampu beli makan yang bergizi"), map_tidak_iya)
        raw_dasar += skor_nilai(row.get("frekuensi makan per hari"), map_frekuensi_makan)
        raw_dasar += skor_listrik(row.get("konsumsi listrik"))
        skor_kemampuan_dasar.append(normalisasi_skor(raw_dasar, 10.0))

        # C. Skor aset kendaraan, maksimum 7
        raw_kend = 0.0
        raw_kend += skor_nilai(row.get("punya mobil"), map_punya_mobil)
        raw_kend += skor_nilai(row.get("punya motor"), map_punya_motor)
        raw_kend += skor_jumlah_kenderaan(row.get("jumlah kenderaan"))
        raw_kend += skor_nilai(row.get("kegunaan kenderaan"), map_kegunaan_kenderaan)
        skor_aset_kendaraan.append(normalisasi_skor(raw_kend, 7.0))

        # D. Skor pendidikan dan pekerjaan, maksimum 6
        raw_pendidikan_pekerjaan = 0.0
        raw_pendidikan_pekerjaan += skor_nilai(row.get("pendidikan tertinggi"), map_pendidikan)
        raw_pendidikan_pekerjaan += skor_nilai(row.get("pekerjaan"), map_pekerjaan)
        skor_pendidikan_pekerjaan.append(normalisasi_skor(raw_pendidikan_pekerjaan, 6.0))

    df_skor["skor_kondisi_hunian"] = skor_kondisi_hunian
    df_skor["skor_kemampuan_dasar"] = skor_kemampuan_dasar
    df_skor["skor_aset_kendaraan"] = skor_aset_kendaraan
    df_skor["skor_pendidikan_pekerjaan"] = skor_pendidikan_pekerjaan

    pastikan_tanpa_skor_total(df_skor)
    return df_skor


# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL, METADATA, DAN DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_metadata_aman(metadata_path):
    if metadata_path is None:
        return None

    try:
        meta = joblib.load(metadata_path)
        print(f"  [OK] Metadata berhasil dibaca -> {metadata_path}")
        return meta
    except Exception as e:
        print(f"  [WARNING] Metadata gagal dibaca: {e}")
        return None


def get_model_feature_names(model):
    try:
        names = list(model.feature_names_)
        if names and all(str(n).strip() != "" for n in names):
            return names
    except Exception:
        pass

    try:
        names = list(model.get_feature_names())
        if names and all(str(n).strip() != "" for n in names):
            return names
    except Exception:
        pass

    return None


def siapkan_data_dari_excel(dataset_path, feature_cols_from_model=None):
    df = pd.read_excel(dataset_path)

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan di dataset.")

    y = df[TARGET_COL].map(LABEL_MAP)
    if y.isnull().any():
        nilai_aneh = df.loc[y.isnull(), TARGET_COL].unique().tolist()
        raise ValueError(f"Ada nilai target yang tidak sesuai LABEL_MAP: {nilai_aneh}")

    drop_cols = [c for c in KONSTAN_COLS + LEAKAGE_COLS if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    df = tambah_4_skor_komposit(df)

    semua_fitur = [c for c in df.columns if c != TARGET_COL]

    if feature_cols_from_model is not None:
        missing = [c for c in feature_cols_from_model if c not in df.columns]
        if missing:
            raise ValueError(
                "Fitur dari model tidak ditemukan setelah recreate dataset: "
                + str(missing)
            )
        feature_cols = list(feature_cols_from_model)
    else:
        feature_cols = semua_fitur

    pastikan_tanpa_leakage(feature_cols)
    pastikan_tanpa_skor_total(df, feature_cols)

    X = df[feature_cols].copy()

    cat_features = [
        c for c in feature_cols
        if str(X[c].dtype) in ("object", "category", "string", "str")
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
        "source": "excel_recreate_split_16_fitur_4_skor",
    }


def metadata_bisa_dipakai(meta, model_feature_names):
    if meta is None:
        return False

    required = ["X_test", "y_test", "feature_cols", "cat_features"]
    if not all(k in meta for k in required):
        return False

    feature_cols_meta = list(meta["feature_cols"])

    # Metadata lama 16 fitur jangan dipakai kalau model sekarang 20 fitur.
    if model_feature_names is not None and feature_cols_meta != list(model_feature_names):
        return False

    # Metadata final harus punya 4 skor.
    if not all(c in feature_cols_meta for c in SCORE_FEATURES):
        return False

    return True


def ambil_data_test(meta, dataset_path, model_feature_names):
    if metadata_bisa_dipakai(meta, model_feature_names):
        feature_cols = list(meta["feature_cols"])
        cat_features = list(meta["cat_features"])
        num_features = list(meta.get(
            "num_features",
            [c for c in feature_cols if c not in cat_features],
        ))

        X_test = meta["X_test"].copy()
        y_test = meta["y_test"].copy()

        missing = [c for c in feature_cols if c not in X_test.columns]
        if missing:
            print(f"  [WARNING] Metadata X_test kurang kolom {missing}. Recreate dari Excel.")
        else:
            X_test = X_test[feature_cols].copy()
            pastikan_tanpa_leakage(feature_cols)
            pastikan_tanpa_skor_total(X_test, feature_cols)

            return {
                "X_test": X_test,
                "y_test": y_test,
                "feature_cols": feature_cols,
                "cat_features": cat_features,
                "num_features": num_features,
                "source": "metadata_final_16_fitur_4_skor",
            }

    print("  [INFO] Metadata tidak cocok/lama. Recreate data test dari Excel.")
    data = siapkan_data_dari_excel(dataset_path, feature_cols_from_model=model_feature_names)
    return {
        "X_test": data["X_test"],
        "y_test": data["y_test"],
        "feature_cols": data["feature_cols"],
        "cat_features": data["cat_features"],
        "num_features": data["num_features"],
        "source": data["source"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# SHAP CALCULATION DAN PLOT
# ══════════════════════════════════════════════════════════════════════════════

def pilih_sample_test(X_test, y_test, n_sample=N_SAMPLE_SHAP):
    n = min(n_sample, len(X_test))

    if len(X_test) <= n:
        return X_test.copy(), y_test.copy()

    tmp = X_test.copy()
    tmp["_target_"] = y_test.values if hasattr(y_test, "values") else np.asarray(y_test)

    sample = (
        tmp.groupby("_target_", group_keys=False)
           .apply(lambda d: d.sample(
               n=max(1, int(round(n * len(d) / len(tmp)))),
               random_state=RANDOM_STATE,
           ))
    )

    if len(sample) > n:
        sample = sample.sample(n=n, random_state=RANDOM_STATE)
    elif len(sample) < n:
        sisa = tmp.drop(index=sample.index)
        tambahan = sisa.sample(n=n - len(sample), random_state=RANDOM_STATE)
        sample = pd.concat([sample, tambahan], axis=0)

    sample = sample.sort_index()
    y_sample = sample["_target_"].copy()
    X_sample = sample.drop(columns=["_target_"]).copy()

    return X_sample, y_sample


def hitung_shap_native(model, X_data, y_data, cat_features):
    pool = Pool(X_data, y_data, cat_features=cat_features)
    shap_raw = model.get_feature_importance(pool, type="ShapValues")
    shap_raw = np.asarray(shap_raw)

    if shap_raw.ndim == 2:
        shap_values = shap_raw[:, :-1]
        base_values = shap_raw[:, -1]
        return shap_values, base_values

    if shap_raw.ndim == 3:
        # CatBoost multiclass biasanya mengembalikan dimensi 3.
        # Untuk binary, kita fokus kelas 1 = Layak.
        if shap_raw.shape[0] == len(X_data):
            class_idx = 1 if shap_raw.shape[1] > 1 else 0
            arr = shap_raw[:, class_idx, :]
        else:
            class_idx = 1 if shap_raw.shape[0] > 1 else 0
            arr = shap_raw[class_idx, :, :]

        shap_values = arr[:, :-1]
        base_values = arr[:, -1]
        return shap_values, base_values

    raise ValueError(f"Format SHAP dari CatBoost tidak dikenali: shape={shap_raw.shape}")


def prediksi_model(model, X_data, y_data, cat_features):
    pool = Pool(X_data, y_data, cat_features=cat_features)
    y_pred = np.asarray(model.predict(pool)).reshape(-1).astype(int)
    y_prob = model.predict_proba(pool)[:, 1]
    return y_pred, y_prob


def buat_feature_importance(shap_values, feature_cols):
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_shap = shap_values.mean(axis=0)
    total = mean_abs.sum()

    df_imp = pd.DataFrame({
        "rank": np.arange(1, len(feature_cols) + 1),
        "fitur": feature_cols,
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_shap,
        "importance_pct": np.where(total > 0, mean_abs / total * 100, 0.0),
        "is_score_feature": [c in SCORE_FEATURES for c in feature_cols],
        "is_top3_domain_feature": [c in TOP3_DOMAIN_FEATURES for c in feature_cols],
        "komponen_skor": [
            ", ".join(SCORE_COMPONENTS.get(c, [])) if c in SCORE_FEATURES else "-"
            for c in feature_cols
        ],
    })

    df_imp = df_imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp["rank"] = np.arange(1, len(df_imp) + 1)
    df_imp["arah_rata_rata"] = np.where(
        df_imp["mean_shap"] > 0,
        "cenderung_mendorong_layak",
        np.where(
            df_imp["mean_shap"] < 0,
            "cenderung_mendorong_tidak_layak",
            "netral_rata_rata",
        )
    )

    return df_imp


def plot_summary_bar(df_importance):
    top = df_importance.head(MAX_DISPLAY).sort_values("mean_abs_shap")

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top["fitur"], top["mean_abs_shap"], edgecolor="white")

    ax.set_title(
        "SHAP Summary Bar Plot — Fitur Global Terpenting",
        fontweight="bold",
    )
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_ylabel("Fitur")

    max_val = max(top["mean_abs_shap"].max(), 1e-9)
    for bar, val, pct in zip(bars, top["mean_abs_shap"], top["importance_pct"]):
        ax.text(
            val + max_val * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({pct:.1f}%)",
            va="center",
            fontsize=8,
        )

    return simpan_fig(fig, "S1_summary_bar_global.png")


def encode_feature_for_color(series):
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce").astype(float).values
        return vals

    codes, _ = pd.factorize(series.astype(str), sort=True)
    return codes.astype(float)


def plot_summary_dot_manual(shap_values, X_sample, df_importance):
    top_features = df_importance.head(MAX_DISPLAY)["fitur"].tolist()

    fig, ax = plt.subplots(figsize=(10, 7))

    rng = np.random.default_rng(RANDOM_STATE)

    y_labels = []
    y_positions = []

    # Plot dari bawah ke atas mengikuti ranking.
    for pos, fitur in enumerate(reversed(top_features)):
        idx = list(X_sample.columns).index(fitur)
        vals = shap_values[:, idx]
        y = np.full(len(vals), pos, dtype=float)
        y = y + rng.normal(0, 0.08, size=len(vals))

        color_vals = encode_feature_for_color(X_sample[fitur])
        sc = ax.scatter(
            vals,
            y,
            c=color_vals,
            cmap="viridis",
            alpha=0.78,
            s=28,
            edgecolors="white",
            linewidths=0.25,
        )

        y_labels.append(fitur)
        y_positions.append(pos)

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("SHAP value: negatif → Tidak Layak, positif → Layak")
    ax.set_title(
        "SHAP Summary Dot Plot — Sebaran Dampak Fitur",
        fontweight="bold",
    )

    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("Nilai fitur / kode kategori")

    return simpan_fig(fig, "S2_summary_dot_global.png")


def plot_dependence(shap_values, X_sample, feature_cols, feature_name, urutan):
    nama_aman = (
        feature_name.replace(" ", "_")
                    .replace("/", "_")
                    .replace("\\", "_")
                    .replace(":", "_")
    )
    output_name = f"S{2 + urutan}_dependence_{urutan}_{nama_aman}.png"

    idx = feature_cols.index(feature_name)
    x = X_sample[feature_name]
    y = shap_values[:, idx]

    if pd.api.types.is_numeric_dtype(x):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(
            x,
            y,
            alpha=0.75,
            s=36,
            edgecolors="white",
            linewidths=0.35,
        )
        ax.axhline(0, color="black", linewidth=1, linestyle="--")
        ax.set_xlabel(feature_name)
        ax.set_ylabel("SHAP value")
        ax.set_title(
            f"SHAP Dependence Plot — {feature_name}",
            fontweight="bold",
        )

        df_dep = pd.DataFrame({
            "fitur": feature_name,
            "nilai_fitur": x.values,
            "shap_value": y,
        })
        simpan_df(df_dep, f"S{2 + urutan}_dependence_data_{urutan}_{nama_aman}.csv")
        return simpan_fig(fig, output_name)

    tmp = pd.DataFrame({
        "kategori": x.astype(str).values,
        "shap_value": y,
    })

    agg = (
        tmp.groupby("kategori", as_index=False)
           .agg(
               mean_shap=("shap_value", "mean"),
               median_shap=("shap_value", "median"),
               count=("shap_value", "size"),
           )
           .sort_values("mean_shap", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(agg["kategori"], agg["mean_shap"], edgecolor="white")
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel(feature_name)
    ax.set_ylabel("Mean SHAP value")
    ax.set_title(
        f"SHAP Dependence Plot Manual — {feature_name}\n"
        "Kategori vs Rata-rata Dampak SHAP",
        fontweight="bold",
    )
    ax.tick_params(axis="x", rotation=20)

    max_abs = max(np.abs(agg["mean_shap"]).max(), 1e-9)
    for bar, count, val in zip(bars, agg["count"], agg["mean_shap"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + np.sign(val) * max_abs * 0.04,
            f"n={count}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8,
        )

    simpan_df(agg, f"S{2 + urutan}_dependence_data_{urutan}_{nama_aman}.csv")
    return simpan_fig(fig, output_name)


def pilih_indeks_lokal(y_test, y_pred, y_prob):
    y_arr = y_test.values if hasattr(y_test, "values") else np.asarray(y_test)

    # Prioritas: pilih contoh yang benar diprediksi dan paling yakin.
    idx_layak_candidates = np.where((y_pred == 1) & (y_arr == 1))[0]
    idx_tidak_candidates = np.where((y_pred == 0) & (y_arr == 0))[0]

    if len(idx_layak_candidates) == 0:
        idx_layak_candidates = np.where(y_pred == 1)[0]

    if len(idx_tidak_candidates) == 0:
        idx_tidak_candidates = np.where(y_pred == 0)[0]

    if len(idx_layak_candidates) > 0:
        idx_layak = int(idx_layak_candidates[np.argmax(y_prob[idx_layak_candidates])])
    else:
        idx_layak = int(np.argmax(y_prob))

    if len(idx_tidak_candidates) > 0:
        idx_tidak = int(idx_tidak_candidates[np.argmin(y_prob[idx_tidak_candidates])])
    else:
        idx_tidak = int(np.argmin(y_prob))

    return idx_layak, idx_tidak


def plot_waterfall_manual(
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
    values = shap_values_full[idx]
    base = float(base_values_full[idx])
    raw_score = float(base + values.sum())
    prob_from_shap = float(sigmoid(raw_score))
    data_row = X_test.iloc[idx]
    y_true = int(y_test.iloc[idx] if hasattr(y_test, "iloc") else y_test[idx])
    pred = int(y_pred[idx])
    prob_layak = float(y_prob[idx])
    prob_tidak = float(1 - prob_layak)

    df_local = pd.DataFrame({
        "fitur": feature_cols,
        "nilai_fitur": data_row.values,
        "shap_value": values,
        "abs_shap": np.abs(values),
        "arah": np.where(values > 0, "mendorong_layak", "mendorong_tidak_layak"),
        "is_score_feature": [c in SCORE_FEATURES for c in feature_cols],
        "komponen_skor": [
            ", ".join(SCORE_COMPONENTS.get(c, [])) if c in SCORE_FEATURES else "-"
            for c in feature_cols
        ],
    }).sort_values("abs_shap", ascending=False)

    top = df_local.head(MAX_DISPLAY).sort_values("shap_value")

    fig, ax = plt.subplots(figsize=(11, 7))
    colors = ["#27ae60" if v > 0 else "#e74c3c" for v in top["shap_value"]]
    bars = ax.barh(top["fitur"], top["shap_value"], color=colors, edgecolor="white")

    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("SHAP value: negatif → Tidak Layak, positif → Layak")
    ax.set_ylabel("Fitur")
    ax.set_title(judul, fontweight="bold")

    max_abs = max(np.abs(top["shap_value"]).max(), 1e-9)
    for bar, (_, row) in zip(bars, top.iterrows()):
        val = row["shap_value"]
        ax.text(
            val + np.sign(val) * max_abs * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f} | {row['nilai_fitur']}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
        )

    info_text = (
        f"Aktual: {LABEL_INV.get(y_true)}\n"
        f"Prediksi: {LABEL_INV.get(pred)}\n"
        f"P(Layak): {prob_layak:.4f}\n"
        f"P(Tidak Layak): {prob_tidak:.4f}\n"
        f"Base value: {base:.4f}\n"
        f"Raw score: {raw_score:.4f}"
    )
    ax.text(
        0.98,
        0.03,
        info_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#7f8c8d"),
    )

    path = simpan_fig(fig, nama_file)

    info = {
        "index_test": int(idx),
        "aktual": LABEL_INV.get(y_true),
        "prediksi": LABEL_INV.get(pred),
        "benar": bool(y_true == pred),
        "prob_layak_model": prob_layak,
        "prob_tidak_layak_model": prob_tidak,
        "prob_layak_dari_shap": prob_from_shap,
        "base_value": base,
        "sum_shap": float(values.sum()),
        "raw_score_base_plus_shap": raw_score,
        "plot": path,
    }

    return info, df_local


def validasi_additivity(model, X_test, y_test, cat_features, shap_values, base_values):
    y_pred, y_prob = prediksi_model(model, X_test, y_test, cat_features)

    raw_from_shap = base_values + shap_values.sum(axis=1)
    prob_from_shap = sigmoid(raw_from_shap)

    df_val = pd.DataFrame({
        "prob_layak_model": y_prob,
        "prob_layak_dari_shap": prob_from_shap,
        "abs_diff": np.abs(y_prob - prob_from_shap),
    })

    return df_val


def hitung_metrik_ringkas(y_test, y_pred, y_prob):
    m = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_tidak_layak": f1_score(y_test, y_pred, pos_label=0, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    m.update({
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    })
    return m


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    sep("BAGIAN 1 — KONFIGURASI DAN LOAD FILE")

    print(f"  BASE_DIR   : {BASE_DIR}")
    print(f"  OUTPUT_DIR : {OUTPUT_DIR}")

    model_path = cari_file(MODEL_PATH_CANDIDATES, "Model final .cbm")
    dataset_path = cari_file(DATASET_PATH_CANDIDATES, "Dataset Excel")

    metadata_path = None
    for p in METADATA_PATH_CANDIDATES:
        if Path(p).exists():
            metadata_path = Path(p)
            break

    print(f"\n  Model final : {model_path}")
    print(f"  Dataset     : {dataset_path}")
    print(f"  Metadata    : {metadata_path if metadata_path else 'Tidak ditemukan'}")

    model = CatBoostClassifier()
    model.load_model(str(model_path))
    print("  [OK] Model final berhasil dimuat.")

    model_feature_names = get_model_feature_names(model)
    if model_feature_names:
        print(f"  Fitur dari model: {len(model_feature_names)}")
    else:
        print("  [INFO] Nama fitur tidak terbaca dari model. Fallback ke metadata/Excel.")

    meta = load_metadata_aman(metadata_path)
    data_test = ambil_data_test(meta, dataset_path, model_feature_names)

    X_test = data_test["X_test"].copy()
    y_test = data_test["y_test"].copy()
    feature_cols = list(data_test["feature_cols"])
    cat_features = list(data_test["cat_features"])
    num_features = list(data_test["num_features"])

    # Final validation
    X_test = X_test[feature_cols].copy()
    pastikan_tanpa_leakage(feature_cols)
    pastikan_tanpa_skor_total(X_test, feature_cols)

    missing_score = [c for c in SCORE_FEATURES if c not in feature_cols]
    if missing_score:
        raise RuntimeError(
            "Model final SHAP harus memakai 4 skor komposit, tetapi skor ini belum ada: "
            + str(missing_score)
        )

    sep("BAGIAN 2 — VALIDASI DATA TEST DAN PIPELINE")

    print(f"  Sumber data test : {data_test['source']}")
    print(f"  Jumlah test set  : {len(X_test)} baris")
    print(f"  Total fitur      : {len(feature_cols)}")
    print(f"  Fitur kategorikal: {len(cat_features)}")
    print(f"  Fitur numerik    : {len(num_features)}")
    print(f"  Skor komposit    : {SCORE_FEATURES}")
    print(f"  Leakage dibuang  : {LEAKAGE_COLS}")
    print(f"  Skor total       : tidak digunakan")

    df_fitur = pd.DataFrame({
        "urutan": range(1, len(feature_cols) + 1),
        "fitur": feature_cols,
        "jenis": ["kategorikal" if c in cat_features else "numerik/skor" for c in feature_cols],
        "is_score_feature": [c in SCORE_FEATURES for c in feature_cols],
        "is_top3_domain_feature": [c in TOP3_DOMAIN_FEATURES for c in feature_cols],
        "komponen_skor": [
            ", ".join(SCORE_COMPONENTS.get(c, [])) if c in SCORE_FEATURES else "-"
            for c in feature_cols
        ],
    })
    fitur_path = simpan_df(df_fitur, "S0_daftar_fitur_model_shap.csv")

    df_score_stats = X_test[SCORE_FEATURES].describe().round(4).T.reset_index()
    df_score_stats = df_score_stats.rename(columns={"index": "score_feature"})
    score_stats_path = simpan_df(df_score_stats, "S0_statistik_4_skor_di_test_set.csv")

    y_pred_test, y_prob_test = prediksi_model(model, X_test, y_test, cat_features)
    metrik = hitung_metrik_ringkas(y_test, y_pred_test, y_prob_test)

    print(f"\n  Metrik pada X_test yang diinterpretasi:")
    print(f"    Accuracy       : {metrik['accuracy']:.4f}")
    print(f"    F1 Tidak Layak : {metrik['f1_tidak_layak']:.4f}")
    print(f"    ROC-AUC        : {metrik['roc_auc']:.4f}")
    print(f"    CM             : TP={metrik['TP']} TN={metrik['TN']} FP={metrik['FP']} FN={metrik['FN']}")

    with open(OUTPUT_DIR / "S0_metrik_data_shap.json", "w", encoding="utf-8") as f:
        json.dump(metrik, f, ensure_ascii=False, indent=4)

    X_sample, y_sample = pilih_sample_test(X_test, y_test, n_sample=N_SAMPLE_SHAP)

    print(f"\n  Sample SHAP      : {len(X_sample)} baris")
    print("  Distribusi sample:")
    print(y_sample.value_counts().rename(index=LABEL_INV).to_string())

    sep("BAGIAN 3 — HITUNG SHAP VALUES NATIVE CATBOOST")

    print("""
  SHAP dihitung dengan CatBoost native:
      model.get_feature_importance(Pool(...), type="ShapValues")

  Arah interpretasi:
      SHAP positif  → mendorong prediksi ke kelas Layak (label=1)
      SHAP negatif  → mendorong prediksi ke kelas Tidak Layak (label=0)

  Catatan:
      Nilai SHAP berada pada skala raw/logit, bukan langsung persen probabilitas.
""")

    shap_values_sample, base_values_sample = hitung_shap_native(
        model=model,
        X_data=X_sample,
        y_data=y_sample,
        cat_features=cat_features,
    )

    print(f"  Shape SHAP sample : {shap_values_sample.shape}")
    print(f"  Shape base values : {base_values_sample.shape}")

    sep("BAGIAN 4 — SHAP GLOBAL EXPLANATION")

    df_importance = buat_feature_importance(shap_values_sample, feature_cols)
    importance_path = simpan_df(df_importance, "S1_shap_feature_importance_global.csv")

    print("\n  Top 10 fitur paling berpengaruh:")
    print(df_importance.head(10).to_string(index=False))

    bar_path = plot_summary_bar(df_importance)
    dot_path = plot_summary_dot_manual(shap_values_sample, X_sample, df_importance)

    sep("BAGIAN 5 — DEPENDENCE PLOT TOP 3 FITUR")

    top3_features = df_importance.head(3)["fitur"].tolist()
    dependence_paths = []

    print(f"\n  Top 3 fitur berdasarkan mean |SHAP|: {top3_features}")

    for i, fitur in enumerate(top3_features, start=1):
        sub(f"Dependence Plot {i}: {fitur}")
        p = plot_dependence(
            shap_values=shap_values_sample,
            X_sample=X_sample,
            feature_cols=feature_cols,
            feature_name=fitur,
            urutan=i,
        )
        dependence_paths.append(p)

    sep("BAGIAN 6 — VALIDASI ADDITIVITY SHAP")

    shap_values_full, base_values_full = hitung_shap_native(
        model=model,
        X_data=X_test,
        y_data=y_test,
        cat_features=cat_features,
    )

    df_add = validasi_additivity(
        model=model,
        X_test=X_test,
        y_test=y_test,
        cat_features=cat_features,
        shap_values=shap_values_full,
        base_values=base_values_full,
    )
    additivity_path = simpan_df(df_add.describe().T.reset_index(), "S5_additivity_check_summary.csv")

    print(f"  Rata-rata selisih probabilitas model vs SHAP: {df_add['abs_diff'].mean():.8f}")
    print(f"  Selisih maksimum: {df_add['abs_diff'].max():.8f}")

    sep("BAGIAN 7 — SHAP LOCAL EXPLANATION")

    idx_layak, idx_tidak = pilih_indeks_lokal(y_test, y_pred_test, y_prob_test)

    sub("7.1 — Contoh Prediksi LAYAK")
    info_layak, df_local_layak = plot_waterfall_manual(
        shap_values_full=shap_values_full,
        base_values_full=base_values_full,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred_test,
        y_prob=y_prob_test,
        feature_cols=feature_cols,
        idx=idx_layak,
        nama_file="S6_waterfall_prediksi_layak.png",
        judul="SHAP Local Explanation — Contoh Prediksi LAYAK",
    )
    local_layak_path = simpan_df(
        df_local_layak,
        "S6_detail_kontribusi_prediksi_layak.csv",
    )

    print(f"""
  Index test       : {info_layak['index_test']}
  Aktual           : {info_layak['aktual']}
  Prediksi         : {info_layak['prediksi']}
  Benar            : {info_layak['benar']}
  Prob. Layak      : {info_layak['prob_layak_model']:.4f}
  Prob. Tdk Layak  : {info_layak['prob_tidak_layak_model']:.4f}
""")

    sub("7.2 — Contoh Prediksi TIDAK LAYAK")
    info_tidak, df_local_tidak = plot_waterfall_manual(
        shap_values_full=shap_values_full,
        base_values_full=base_values_full,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred_test,
        y_prob=y_prob_test,
        feature_cols=feature_cols,
        idx=idx_tidak,
        nama_file="S7_waterfall_prediksi_tidak_layak.png",
        judul="SHAP Local Explanation — Contoh Prediksi TIDAK LAYAK",
    )
    local_tidak_path = simpan_df(
        df_local_tidak,
        "S7_detail_kontribusi_prediksi_tidak_layak.csv",
    )

    print(f"""
  Index test       : {info_tidak['index_test']}
  Aktual           : {info_tidak['aktual']}
  Prediksi         : {info_tidak['prediksi']}
  Benar            : {info_tidak['benar']}
  Prob. Layak      : {info_tidak['prob_layak_model']:.4f}
  Prob. Tdk Layak  : {info_tidak['prob_tidak_layak_model']:.4f}
""")

    local_info = pd.DataFrame([info_layak, info_tidak])
    local_info_path = simpan_df(local_info, "S8_local_explanation_examples.csv")

    sep("BAGIAN 8 — RINGKASAN AKHIR")

    # Rasio skor komposit terhadap total mean |SHAP|
    total_importance = df_importance["mean_abs_shap"].sum()
    score_importance = df_importance[df_importance["is_score_feature"]]["mean_abs_shap"].sum()
    top3_domain_importance = df_importance[df_importance["is_top3_domain_feature"]]["mean_abs_shap"].sum()

    ratio_score = score_importance / total_importance if total_importance > 0 else 0.0
    ratio_top3 = top3_domain_importance / total_importance if total_importance > 0 else 0.0

    ringkasan_lines = []
    ringkasan_lines.append("RINGKASAN INTERPRETASI SHAP — MODEL FINAL CATBOOST SKTM")
    ringkasan_lines.append("=" * 86)
    ringkasan_lines.append("")
    ringkasan_lines.append("A. MODEL DAN DATA")
    ringkasan_lines.append("-" * 86)
    ringkasan_lines.append(f"Model final             : {model_path}")
    ringkasan_lines.append(f"Dataset                 : {dataset_path}")
    ringkasan_lines.append(f"Metadata                : {metadata_path if metadata_path else '-'}")
    ringkasan_lines.append(f"Sumber X_test           : {data_test['source']}")
    ringkasan_lines.append(f"Jumlah test set         : {len(X_test)}")
    ringkasan_lines.append(f"Jumlah sample SHAP      : {len(X_sample)}")
    ringkasan_lines.append(f"Jumlah fitur            : {len(feature_cols)}")
    ringkasan_lines.append(f"Fitur kategorikal       : {len(cat_features)}")
    ringkasan_lines.append(f"Fitur numerik/skor      : {len(num_features)}")
    ringkasan_lines.append(f"Skor komposit           : {', '.join(SCORE_FEATURES)}")
    ringkasan_lines.append("Skor total              : tidak digunakan")
    ringkasan_lines.append(f"Fitur leakage dibuang   : {', '.join(LEAKAGE_COLS)}")
    ringkasan_lines.append("")
    ringkasan_lines.append("B. METRIK PADA DATA TEST YANG DIINTERPRETASI")
    ringkasan_lines.append("-" * 86)
    ringkasan_lines.append(f"Accuracy                : {metrik['accuracy']:.4f}")
    ringkasan_lines.append(f"F1 Tidak Layak          : {metrik['f1_tidak_layak']:.4f}")
    ringkasan_lines.append(f"ROC-AUC                 : {metrik['roc_auc']:.4f}")
    ringkasan_lines.append(
        f"Confusion Matrix        : TP={metrik['TP']} TN={metrik['TN']} FP={metrik['FP']} FN={metrik['FN']}"
    )
    ringkasan_lines.append("")
    ringkasan_lines.append("C. TOP 10 FITUR GLOBAL BERDASARKAN MEAN ABSOLUTE SHAP")
    ringkasan_lines.append("-" * 86)
    for i, row in df_importance.head(10).iterrows():
        tag = " [SKOR]" if row["is_score_feature"] else ""
        ringkasan_lines.append(
            f"{int(row['rank']):>2}. {row['fitur']:<38} | mean|SHAP|={row['mean_abs_shap']:.6f} | "
            f"{row['importance_pct']:.2f}%{tag}"
        )
    ringkasan_lines.append("")
    ringkasan_lines.append("D. RASIO KONTRIBUSI KELOMPOK FITUR")
    ringkasan_lines.append("-" * 86)
    ringkasan_lines.append(f"Kontribusi 4 skor komposit       : {ratio_score*100:.2f}% dari total mean|SHAP|")
    ringkasan_lines.append(f"Kontribusi top-3 fitur domain    : {ratio_top3*100:.2f}% dari total mean|SHAP|")
    ringkasan_lines.append("")
    ringkasan_lines.append("E. CONTOH PREDIKSI LOKAL")
    ringkasan_lines.append("-" * 86)
    ringkasan_lines.append(
        f"Contoh Layak        : index={info_layak['index_test']}, aktual={info_layak['aktual']}, "
        f"prediksi={info_layak['prediksi']}, prob_layak={info_layak['prob_layak_model']:.4f}, "
        f"benar={info_layak['benar']}"
    )
    ringkasan_lines.append(
        f"Contoh Tidak Layak  : index={info_tidak['index_test']}, aktual={info_tidak['aktual']}, "
        f"prediksi={info_tidak['prediksi']}, prob_layak={info_tidak['prob_layak_model']:.4f}, "
        f"benar={info_tidak['benar']}"
    )
    ringkasan_lines.append("")
    ringkasan_lines.append("F. FILE OUTPUT")
    ringkasan_lines.append("-" * 86)
    ringkasan_lines.append(f"Daftar fitur           : {fitur_path}")
    ringkasan_lines.append(f"Statistik skor         : {score_stats_path}")
    ringkasan_lines.append(f"Feature importance     : {importance_path}")
    ringkasan_lines.append(f"Summary bar plot       : {bar_path}")
    ringkasan_lines.append(f"Summary dot plot       : {dot_path}")
    for p in dependence_paths:
        ringkasan_lines.append(f"Dependence plot        : {p}")
    ringkasan_lines.append(f"Additivity check       : {additivity_path}")
    ringkasan_lines.append(f"Waterfall Layak        : {info_layak['plot']}")
    ringkasan_lines.append(f"Waterfall Tidak Layak  : {info_tidak['plot']}")
    ringkasan_lines.append(f"Local examples         : {local_info_path}")
    ringkasan_lines.append("")
    ringkasan_lines.append("G. CATATAN INTERPRETASI")
    ringkasan_lines.append("-" * 86)
    ringkasan_lines.append(
        "Nilai SHAP positif mendorong prediksi ke kelas Layak (label=1), "
        "sedangkan nilai SHAP negatif mendorong prediksi ke kelas Tidak Layak (label=0)."
    )
    ringkasan_lines.append(
        "Nilai SHAP berada pada skala raw/logit, sehingga tidak dibaca sebagai persen langsung."
    )
    ringkasan_lines.append(
        "Fitur leakage seperti gaji, atap, dan mampu beli baju 2x setahun tidak digunakan."
    )
    ringkasan_lines.append(
        "skor_kerentanan_total tidak digunakan agar interpretasi tidak bertingkat."
    )
    ringkasan_lines.append(
        "Jika fitur mentah dan skor komposit sama-sama penting, kontribusinya tidak boleh dijumlahkan mentah-mentah "
        "karena terdapat overlap informasi."
    )

    ringkasan_text = "\n".join(ringkasan_lines)
    print("\n" + ringkasan_text)

    ringkasan_path = OUTPUT_DIR / "S9_ringkasan_interpretasi_shap.txt"
    ringkasan_path.write_text(ringkasan_text, encoding="utf-8")

    print(f"\n  [TXT] Ringkasan SHAP disimpan -> {ringkasan_path}")
    print("\n  SELESAI — interpretasi_shap.py")


if __name__ == "__main__":
    main()
