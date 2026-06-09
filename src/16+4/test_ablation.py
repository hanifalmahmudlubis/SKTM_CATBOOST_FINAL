"""
test_ablation.py
================

Analisis kritis SHAP / Ablation / Permutation untuk model final CatBoost SKTM.

Versi ini disesuaikan dengan pipeline terbaru:
    16 fitur asli bersih
    +
    4 skor komposit
    -
    tanpa skor_kerentanan_total
    -
    tanpa fitur leakage

Tujuan:
1. Menguji apakah fitur penting berdasarkan SHAP benar-benar berpengaruh.
2. Melihat efek penghapusan fitur penting melalui ablation test.
3. Menguji sensitivitas model final melalui permutation importance.
4. Menjelaskan apakah model terlalu bergantung pada fitur tertentu.

Jalankan dari root project:
    python src/test_ablation.py

Output:
    outputs/ablation_shap_final/
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY & KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# PATH PROJECT
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name.lower() == "src":
    BASE_DIR = SCRIPT_DIR.parent
else:
    BASE_DIR = SCRIPT_DIR

OUTPUT_DIR = BASE_DIR / "outputs" / "ablation_shap_final"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_INFO = OUTPUT_DIR / "RUN_INFO.txt"
RUN_INFO.write_text(
    "test_ablation.py — versi final 16 fitur asli + 4 skor komposit\n"
    "Output folder: outputs/ablation_shap_final/\n"
    "Catatan: skor_kerentanan_total tidak digunakan.\n",
    encoding="utf-8",
)


# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI DATASET, MODEL, DAN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

DATA_FILENAME = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
MODEL_FILENAME = "catboost_final.cbm"
META_FILENAME = "model_metadata.pkl"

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

# Top fitur domain lama yang tetap dipantau karena dari awal sering dominan.
TOP3_DOMAIN_LAMA = [
    "dinding",
    "tempat tinggal",
    "kegunaan kenderaan",
]

# Fallback kalau file SHAP CSV belum ada.
FALLBACK_TOP_SHAP_FEATURES = [
    "dinding",
    "mampu menyekolahkan anak",
    "skor_kemampuan_dasar",
    "skor_kondisi_hunian",
    "punya motor",
    "konsumsi listrik",
    "kegunaan kenderaan",
    "skor_aset_kendaraan",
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
VAL_SIZE_FROM_TRAIN = 0.20
TARGET_METRIK = 0.85

# Parameter disamakan dengan training final.
CB_PARAMS = {
    "iterations": 700,
    "learning_rate": 0.05,
    "depth": 4,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 60,
    "l2_leaf_reg": 8,
    "random_strength": 2,
    "rsm": 0.8,
    "random_seed": RANDOM_STATE,
    "verbose": False,
}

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
# BAGIAN 2 — FUNGSI UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str) -> None:
    print("\n" + "═" * 90)
    print(f"  {title}")
    print("═" * 90)


def sub(title: str) -> None:
    print("\n" + "─" * 82)
    print(f"  {title}")
    print("─" * 82)


def find_existing_file(candidates: List[Path], label: str) -> Path:
    for path in candidates:
        path = Path(path)
        if path.exists():
            return path

    msg = f"[ERROR] {label} tidak ditemukan. Kandidat path:\n"
    msg += "\n".join([f"  - {p}" for p in candidates])
    raise FileNotFoundError(msg)


def save_fig(fig, filename: str) -> str:
    path = OUTPUT_DIR / filename
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return str(path)


def save_csv(df: pd.DataFrame, filename: str) -> str:
    path = OUTPUT_DIR / filename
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


def identify_features(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    feature_cols = [c for c in df.columns if c not in [TARGET_COL, "target"]]
    cat_features = [
        c for c in feature_cols
        if str(df[c].dtype) in ("object", "string", "str", "category")
    ]
    num_features = [c for c in feature_cols if c not in cat_features]
    return feature_cols, cat_features, num_features


def metric_dict(y_true, y_pred, y_prob) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_tidak_layak": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "recall_tidak_layak": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_tidak_layak": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_layak": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def status_drop(drop_value: float) -> str:
    if drop_value < 0.03:
        return "AMAN / pengaruh kecil"
    if drop_value < 0.08:
        return "CUKUP BERGANTUNG"
    return "SANGAT BERGANTUNG"


def status_model_f1(f1_value: float) -> str:
    return "LULUS" if f1_value >= TARGET_METRIK else "BELUM"


def safe_experiment_name(text: str) -> str:
    return (
        text.upper()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — LOAD DATA, METADATA, SHAP IMPORTANCE, MODEL FINAL
# ══════════════════════════════════════════════════════════════════════════════

def load_metadata_if_available() -> Optional[dict]:
    candidates = [
        BASE_DIR / "models" / META_FILENAME,
        BASE_DIR / META_FILENAME,
        BASE_DIR / "outputs" / "training" / "pipeline_meta.pkl",
        Path.cwd() / "models" / META_FILENAME,
        Path.cwd() / META_FILENAME,
    ]

    for path in candidates:
        if Path(path).exists():
            try:
                meta = joblib.load(path)
                print(f"  [META] Metadata berhasil dibaca -> {path}")
                return meta
            except Exception as e:
                print(f"  [INFO] Metadata ditemukan tapi gagal dibaca: {path}")
                print(f"         Detail: {e}")

    print("  [INFO] Metadata tidak ditemukan. Split akan dibuat ulang dari dataset.")
    return None


def load_final_model() -> Optional[CatBoostClassifier]:
    candidates = [
        BASE_DIR / "models" / MODEL_FILENAME,
        BASE_DIR / MODEL_FILENAME,
        BASE_DIR / "outputs" / "training" / "catboost_model.cbm",
        Path.cwd() / "models" / MODEL_FILENAME,
        Path.cwd() / MODEL_FILENAME,
    ]

    for path in candidates:
        if Path(path).exists():
            try:
                model = CatBoostClassifier()
                model.load_model(str(path))
                print(f"  [MODEL] Model final berhasil dibaca -> {path}")
                return model
            except Exception as e:
                print(f"  [INFO] Model ditemukan tapi gagal dibaca: {path}")
                print(f"         Detail: {e}")

    print("  [WARNING] Model final .cbm tidak ditemukan.")
    print("            Permutation importance akan memakai model full yang dilatih ulang.")
    return None


def get_model_feature_names(model: Optional[CatBoostClassifier]) -> Optional[List[str]]:
    if model is None:
        return None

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


def load_shap_importance(feature_cols: List[str]) -> pd.DataFrame:
    """
    Baca output SHAP jika ada.
    Jika tidak ada, pakai fallback berdasarkan hasil SHAP terbaru yang sudah diketahui.
    """
    candidates = [
        BASE_DIR / "outputs" / "shap" / "S1_shap_feature_importance_global.csv",
        Path.cwd() / "outputs" / "shap" / "S1_shap_feature_importance_global.csv",
    ]

    for path in candidates:
        if path.exists():
            try:
                df = pd.read_csv(path)
                if "fitur" in df.columns:
                    df = df[df["fitur"].isin(feature_cols)].copy()
                    if not df.empty:
                        print(f"  [SHAP] Feature importance SHAP dibaca -> {path}")
                        return df
            except Exception as e:
                print(f"  [INFO] Gagal membaca SHAP CSV {path}: {e}")

    print("  [INFO] SHAP CSV tidak ditemukan. Menggunakan fallback top SHAP features.")
    rows = []
    for i, fitur in enumerate(FALLBACK_TOP_SHAP_FEATURES, start=1):
        if fitur in feature_cols:
            rows.append({
                "rank": i,
                "fitur": fitur,
                "mean_abs_shap": np.nan,
                "importance_pct": np.nan,
                "is_score_feature": fitur in SCORE_FEATURES,
            })

    return pd.DataFrame(rows)


def get_top_shap_features(df_shap: pd.DataFrame, feature_cols: List[str]) -> List[str]:
    if df_shap is not None and not df_shap.empty and "fitur" in df_shap.columns:
        return [f for f in df_shap["fitur"].tolist() if f in feature_cols]

    return [f for f in FALLBACK_TOP_SHAP_FEATURES if f in feature_cols]


def load_clean_data() -> pd.DataFrame:
    sep("BAGIAN 1 — LOAD DATASET, CLEANING, DAN 4 SKOR KOMPOSIT")

    data_path = find_existing_file(
        candidates=[
            BASE_DIR / "data" / DATA_FILENAME,
            BASE_DIR / DATA_FILENAME,
            Path.cwd() / "data" / DATA_FILENAME,
            Path.cwd() / DATA_FILENAME,
        ],
        label="Dataset Excel",
    )

    print(f"  Dataset dibaca dari: {data_path}")

    df = pd.read_excel(data_path)
    print(f"  Dataset awal: {df.shape[0]} baris × {df.shape[1]} kolom")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan di dataset.")

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    # Target dibuat sebelum target col tetap dipertahankan untuk crosstab.
    df["target"] = df[TARGET_COL].map(LABEL_MAP)

    if df["target"].isna().any():
        bad_values = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Target mengandung nilai yang tidak sesuai LABEL_MAP: {bad_values}")

    # Hapus kolom konstan dan leakage, sama seperti training final.
    df = df.drop(columns=[c for c in KONSTAN_COLS if c in df.columns], errors="ignore")
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns], errors="ignore")

    # Tambahkan 4 skor komposit.
    df = tambah_4_skor_komposit(df)

    feature_cols, cat_features, num_features = identify_features(df)
    pastikan_tanpa_leakage(feature_cols)
    pastikan_tanpa_skor_total(df, feature_cols)

    print(f"  Dataset final: {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"  Fitur aktif model: {len(feature_cols)}")
    print(f"  Fitur kategorikal: {len(cat_features)}")
    print(f"  Fitur numerik/skor: {len(num_features)}")
    print(f"  Skor komposit: {SCORE_FEATURES}")
    print("  Skor total: tidak digunakan")

    df_feature = pd.DataFrame({
        "urutan": range(1, len(feature_cols) + 1),
        "feature": feature_cols,
        "jenis": ["kategorikal" if c in cat_features else "numerik/skor" for c in feature_cols],
        "is_score_feature": [c in SCORE_FEATURES for c in feature_cols],
        "is_top3_domain_lama": [c in TOP3_DOMAIN_LAMA for c in feature_cols],
        "n_unique": [df[c].nunique(dropna=False) for c in feature_cols],
    })
    save_csv(df_feature, "F0_daftar_fitur_final_ablation.csv")

    return df


def make_split(df: pd.DataFrame, drop_cols: Optional[List[str]] = None):
    if drop_cols is None:
        drop_cols = []

    missing_drop = [c for c in drop_cols if c not in df.columns]
    if missing_drop:
        print(f"  [WARNING] Fitur yang ingin dihapus tidak ada di dataset: {missing_drop}")

    feature_cols = [
        c for c in df.columns
        if c not in [TARGET_COL, "target"] + drop_cols
    ]

    pastikan_tanpa_leakage(feature_cols)
    pastikan_tanpa_skor_total(df, feature_cols)

    X = df[feature_cols].copy()
    y = df["target"].copy()

    cat_features = [
        c for c in feature_cols
        if str(X[c].dtype) in ("object", "string", "str", "category")
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    return X, y, X_train, X_test, y_train, y_test, X_tr, X_val, y_tr, y_val, feature_cols, cat_features


# ══════════════════════════════════════════════════════════════════════════════
# TES 1 — CROSSTAB / DISTRIBUSI FITUR SHAP TERHADAP TARGET
# ══════════════════════════════════════════════════════════════════════════════

def buat_kategori_crosstab(series: pd.Series, feature: str) -> pd.Series:
    """
    Untuk fitur numerik/skor, ubah ke bin agar crosstab tidak berantakan.
    Untuk fitur kategorikal, pakai nilai asli.
    """
    if pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")

        if feature in SCORE_FEATURES:
            bins = [-0.01, 25, 50, 75, 100.01]
            labels = ["0-25", "25-50", "50-75", "75-100"]
            return pd.cut(s, bins=bins, labels=labels, include_lowest=True).astype(str)

        if s.nunique(dropna=True) <= 10:
            return s.astype(str)

        try:
            return pd.qcut(s, q=4, duplicates="drop").astype(str)
        except Exception:
            return s.astype(str)

    return series.astype(str)


def run_crosstab_analysis(df: pd.DataFrame, shap_top_features: List[str]) -> pd.DataFrame:
    sep("TES 1 — CROSSTAB FITUR PENTING SHAP TERHADAP TARGET")

    fitur_diuji = []
    for f in shap_top_features[:8] + TOP3_DOMAIN_LAMA + SCORE_FEATURES:
        if f in df.columns and f not in fitur_diuji:
            fitur_diuji.append(f)

    records = []

    for feature in fitur_diuji:
        sub(f"Crosstab: {feature}")

        temp_feature = buat_kategori_crosstab(df[feature], feature)
        ct_count = pd.crosstab(temp_feature, df[TARGET_COL])
        ct_pct = pd.crosstab(temp_feature, df[TARGET_COL], normalize="index") * 100

        for col in ["layak", "tidak layak"]:
            if col not in ct_count.columns:
                ct_count[col] = 0
            if col not in ct_pct.columns:
                ct_pct[col] = 0.0

        ct_count = ct_count[["layak", "tidak layak"]]
        ct_pct = ct_pct[["layak", "tidak layak"]]

        print("\n  Jumlah data:")
        print(ct_count.to_string())

        print("\n  Persentase per kategori/bin:")
        print(ct_pct.round(2).to_string())

        safe_name = feature.replace(" ", "_")
        count_path = OUTPUT_DIR / f"C1_crosstab_count_{safe_name}.csv"
        pct_path = OUTPUT_DIR / f"C2_crosstab_pct_{safe_name}.csv"

        ct_count.to_csv(count_path)
        ct_pct.round(4).to_csv(pct_path)

        print(f"\n  [CSV] Count -> {count_path}")
        print(f"  [CSV] Pct   -> {pct_path}")

        for category in ct_pct.index:
            layak_pct = float(ct_pct.loc[category, "layak"])
            tidak_pct = float(ct_pct.loc[category, "tidak layak"])
            dominant_class = "layak" if layak_pct >= tidak_pct else "tidak layak"
            dominant_pct = max(layak_pct, tidak_pct)

            if dominant_pct >= 95:
                risk = "SANGAT DOMINAN"
            elif dominant_pct >= 85:
                risk = "DOMINAN"
            elif dominant_pct >= 75:
                risk = "CUKUP DOMINAN"
            else:
                risk = "TIDAK TERLALU DOMINAN"

            records.append({
                "feature": feature,
                "category_or_bin": category,
                "n_total_category": int(ct_count.loc[category].sum()),
                "pct_layak": round(layak_pct, 2),
                "pct_tidak_layak": round(tidak_pct, 2),
                "dominant_class": dominant_class,
                "dominant_pct": round(dominant_pct, 2),
                "dominance_status": risk,
                "is_score_feature": feature in SCORE_FEATURES,
                "is_top3_domain_lama": feature in TOP3_DOMAIN_LAMA,
            })

        fig, ax = plt.subplots(figsize=(11, 5))
        ct_pct[["layak", "tidak layak"]].plot(
            kind="bar",
            stacked=True,
            ax=ax,
            edgecolor="white",
        )
        ax.set_title(
            f"Crosstab Persentase {feature} terhadap Status Kelayakan",
            fontweight="bold",
        )
        ax.set_xlabel(feature)
        ax.set_ylabel("Persentase (%)")
        ax.legend(title="Status")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=20)
        save_fig(fig, f"C3_crosstab_pct_{safe_name}.png")

    df_summary = pd.DataFrame(records)
    save_csv(df_summary, "C4_crosstab_dominance_summary.csv")

    return df_summary


# ══════════════════════════════════════════════════════════════════════════════
# TES 2 — ABLATION TEST FITUR SHAP
# ══════════════════════════════════════════════════════════════════════════════

def train_eval_model(df: pd.DataFrame, experiment_name: str, drop_cols: Optional[List[str]] = None) -> Dict:
    if drop_cols is None:
        drop_cols = []

    (
        X, y,
        X_train, X_test, y_train, y_test,
        X_tr, X_val, y_tr, y_val,
        feature_cols, cat_features,
    ) = make_split(df, drop_cols=drop_cols)

    model = CatBoostClassifier(**CB_PARAMS)

    model.fit(
        Pool(X_tr, y_tr, cat_features=cat_features),
        eval_set=Pool(X_val, y_val, cat_features=cat_features),
        plot=False,
    )

    pool_train_eval = Pool(X_train, y_train, cat_features=cat_features)
    pool_test_eval = Pool(X_test, y_test, cat_features=cat_features)

    y_train_pred = model.predict(pool_train_eval)
    y_train_prob = model.predict_proba(pool_train_eval)[:, 1]

    y_test_pred = model.predict(pool_test_eval)
    y_test_prob = model.predict_proba(pool_test_eval)[:, 1]

    train_metrics = metric_dict(y_train, y_train_pred, y_train_prob)
    test_metrics = metric_dict(y_test, y_test_pred, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    TN, FP = int(cm[0, 0]), int(cm[0, 1])
    FN, TP = int(cm[1, 0]), int(cm[1, 1])

    return {
        "experiment": experiment_name,
        "drop_cols": ", ".join(drop_cols) if drop_cols else "-",
        "n_drop_cols": len(drop_cols),
        "n_features": len(feature_cols),
        "n_cat_features": len(cat_features),
        "best_iteration": model.get_best_iteration(),
        "train_accuracy": train_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "gap_accuracy": abs(train_metrics["accuracy"] - test_metrics["accuracy"]),
        "train_f1_tidak_layak": train_metrics["f1_tidak_layak"],
        "test_f1_tidak_layak": test_metrics["f1_tidak_layak"],
        "gap_f1_tidak_layak": abs(train_metrics["f1_tidak_layak"] - test_metrics["f1_tidak_layak"]),
        "train_roc_auc": train_metrics["roc_auc"],
        "test_roc_auc": test_metrics["roc_auc"],
        "gap_roc_auc": abs(train_metrics["roc_auc"] - test_metrics["roc_auc"]),
        "test_precision_tidak_layak": test_metrics["precision_tidak_layak"],
        "test_recall_tidak_layak": test_metrics["recall_tidak_layak"],
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
    }


def build_ablation_experiments(shap_top_features: List[str]) -> List[Tuple[str, List[str], str]]:
    """
    Susun eksperimen berdasarkan hasil SHAP terbaru.
    """
    experiments = [
        ("FULL_MODEL_16_FITUR_4_SKOR", [], "Model penuh final"),
    ]

    # Drop individual top SHAP features.
    for feature in shap_top_features[:8]:
        experiments.append((
            f"TANPA_{safe_experiment_name(feature)}",
            [feature],
            f"Hapus fitur SHAP penting: {feature}",
        ))

    # Drop top 3 SHAP saat ini.
    top3_shap = [f for f in shap_top_features[:3]]
    if top3_shap:
        experiments.append((
            "TANPA_TOP3_SHAP_SAAT_INI",
            top3_shap,
            "Hapus 3 fitur teratas berdasarkan SHAP terbaru",
        ))

    # Drop top 8 SHAP aktif.
    top8_shap = [f for f in shap_top_features[:8]]
    if top8_shap:
        experiments.append((
            "TANPA_TOP8_SHAP_AKTIF",
            top8_shap,
            "Hapus 8 fitur aktif teratas berdasarkan SHAP terbaru",
        ))

    # Drop score feature groups.
    experiments.append((
        "TANPA_4_SKOR_KOMPOSIT",
        SCORE_FEATURES.copy(),
        "Hapus seluruh 4 skor komposit",
    ))

    for score in SCORE_FEATURES:
        experiments.append((
            f"TANPA_{safe_experiment_name(score)}",
            [score],
            f"Hapus satu skor komposit: {score}",
        ))

    # Drop top-3 domain lama, untuk membandingkan dengan pembahasan awal.
    experiments.append((
        "TANPA_TOP3_DOMAIN_LAMA",
        TOP3_DOMAIN_LAMA.copy(),
        "Hapus top-3 fitur domain lama: dinding, tempat tinggal, kegunaan kenderaan",
    ))

    # Hilangkan duplikat eksperimen dengan drop_cols sama.
    unique = []
    seen = set()
    for name, cols, desc in experiments:
        key = tuple(sorted(cols))
        if key not in seen:
            unique.append((name, cols, desc))
            seen.add(key)

    return unique


def run_ablation_test(df: pd.DataFrame, shap_top_features: List[str]) -> pd.DataFrame:
    sep("TES 2 — ABLATION TEST BERDASARKAN SHAP FINAL")

    experiments = build_ablation_experiments(shap_top_features)

    records = []
    start = time.time()

    for name, drop_cols, desc in experiments:
        # Skip jika semua drop cols tidak ada.
        valid_drop_cols = [c for c in drop_cols if c in df.columns]
        if drop_cols and not valid_drop_cols:
            print(f"  [SKIP] {name}: fitur tidak ada -> {drop_cols}")
            continue

        sub(f"Training eksperimen: {name}")
        print(f"  Deskripsi     : {desc}")
        print(f"  Fitur dihapus : {valid_drop_cols if valid_drop_cols else 'Tidak ada'}")

        result = train_eval_model(df, name, drop_cols=valid_drop_cols)
        records.append(result)

        print(f"  Accuracy Test       : {result['test_accuracy']:.4f}")
        print(f"  F1 Tidak Layak Test : {result['test_f1_tidak_layak']:.4f}")
        print(f"  ROC-AUC Test        : {result['test_roc_auc']:.4f}")
        print(f"  Recall Tidak Layak  : {result['test_recall_tidak_layak']:.4f}")
        print(f"  Gap F1 Tidak Layak  : {result['gap_f1_tidak_layak']:.4f}")

    df_ablation = pd.DataFrame(records)

    full = df_ablation[df_ablation["experiment"] == "FULL_MODEL_16_FITUR_4_SKOR"].iloc[0]

    df_ablation["drop_accuracy_vs_full"] = full["test_accuracy"] - df_ablation["test_accuracy"]
    df_ablation["drop_f1_tidak_vs_full"] = full["test_f1_tidak_layak"] - df_ablation["test_f1_tidak_layak"]
    df_ablation["drop_roc_auc_vs_full"] = full["test_roc_auc"] - df_ablation["test_roc_auc"]
    df_ablation["drop_recall_tidak_vs_full"] = (
        full["test_recall_tidak_layak"] - df_ablation["test_recall_tidak_layak"]
    )

    df_ablation["dependency_status_by_f1_drop"] = (
        df_ablation["drop_f1_tidak_vs_full"].apply(status_drop)
    )
    df_ablation["status_f1_test"] = df_ablation["test_f1_tidak_layak"].apply(status_model_f1)

    save_csv(df_ablation, "A1_ablation_results_shap_final.csv")

    # Plot penurunan F1 tidak layak.
    plot_df = df_ablation[df_ablation["experiment"] != "FULL_MODEL_16_FITUR_4_SKOR"].copy()
    plot_df = plot_df.sort_values("drop_f1_tidak_vs_full", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(
        plot_df["experiment"],
        plot_df["drop_f1_tidak_vs_full"],
        edgecolor="white",
    )
    ax.axhline(0.03, linestyle="--", linewidth=1.5, label="Batas kecil 0.03")
    ax.axhline(0.08, linestyle="--", linewidth=1.5, label="Batas besar 0.08")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(
        "Ablation Test — Penurunan F1 Tidak Layak terhadap Full Model",
        fontweight="bold",
    )
    ax.set_xlabel("Eksperimen")
    ax.set_ylabel("Drop F1 Tidak Layak")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()

    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + (0.005 if h >= 0 else -0.005),
            f"{h:.4f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
            fontweight="bold",
        )

    save_fig(fig, "A2_ablation_drop_f1_tidak_layak.png")

    # Plot metrik test.
    fig, ax = plt.subplots(figsize=(14, 6))
    df_plot = df_ablation.copy()
    x = np.arange(len(df_plot))
    w = 0.25

    ax.bar(x - w, df_plot["test_accuracy"], width=w, label="Accuracy", edgecolor="white")
    ax.bar(x, df_plot["test_f1_tidak_layak"], width=w, label="F1 Tidak Layak", edgecolor="white")
    ax.bar(x + w, df_plot["test_roc_auc"], width=w, label="ROC-AUC", edgecolor="white")

    ax.axhline(0.85, linestyle="--", linewidth=1.5, label="Target 0.85")
    ax.set_title(
        "Perbandingan Performa Test Set pada Setiap Ablation",
        fontweight="bold",
    )
    ax.set_xlabel("Eksperimen")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["experiment"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()

    save_fig(fig, "A3_ablation_metric_comparison.png")

    print(f"  Durasi ablation test: {time.time() - start:.1f} detik")

    return df_ablation


# ══════════════════════════════════════════════════════════════════════════════
# TES 3 — PERMUTATION IMPORTANCE CUSTOM
# ══════════════════════════════════════════════════════════════════════════════

def train_full_model_for_permutation(df: pd.DataFrame):
    (
        X, y,
        X_train, X_test, y_train, y_test,
        X_tr, X_val, y_tr, y_val,
        feature_cols, cat_features,
    ) = make_split(df, drop_cols=[])

    model = CatBoostClassifier(**CB_PARAMS)
    model.fit(
        Pool(X_tr, y_tr, cat_features=cat_features),
        eval_set=Pool(X_val, y_val, cat_features=cat_features),
        plot=False,
    )

    return model, X_test, y_test, feature_cols, cat_features


def prepare_test_for_final_model(
    df: pd.DataFrame,
    model: Optional[CatBoostClassifier],
    meta: Optional[dict],
):
    """
    Siapkan X_test untuk permutation importance.
    Prioritas:
    - Jika model final punya feature_names, pakai urutan itu.
    - Jika metadata final punya feature_cols, pakai itu.
    - Jika tidak, pakai fitur dari df.
    """
    model_feature_names = get_model_feature_names(model)

    if model_feature_names is not None:
        feature_cols = [c for c in model_feature_names if c in df.columns]
        if len(feature_cols) != len(model_feature_names):
            missing = [c for c in model_feature_names if c not in df.columns]
            raise RuntimeError(f"Fitur model final tidak ada di dataframe: {missing}")
    elif meta is not None and "feature_cols" in meta:
        feature_cols = [c for c in meta["feature_cols"] if c in df.columns]
    else:
        feature_cols, _, _ = identify_features(df)

    pastikan_tanpa_leakage(feature_cols)
    pastikan_tanpa_skor_total(df, feature_cols)

    X = df[feature_cols].copy()
    y = df["target"].copy()

    cat_features = [
        c for c in feature_cols
        if str(X[c].dtype) in ("object", "string", "str", "category")
    ]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_test, y_test, feature_cols, cat_features


def custom_permutation_importance(
    model: CatBoostClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: List[str],
    cat_features: List[str],
    n_repeats: int = 10,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Permutation importance manual agar aman untuk CatBoost + fitur kategorikal.
    Fokus utama: penurunan F1 kelas Tidak Layak.
    """
    pool_base = Pool(X_test, y_test, cat_features=cat_features)
    y_pred_base = model.predict(pool_base)
    y_prob_base = model.predict_proba(pool_base)[:, 1]

    base_accuracy = accuracy_score(y_test, y_pred_base)
    base_f1_tidak = f1_score(y_test, y_pred_base, pos_label=0, zero_division=0)
    base_roc_auc = roc_auc_score(y_test, y_prob_base)
    base_recall_tidak = recall_score(y_test, y_pred_base, pos_label=0, zero_division=0)

    rng = np.random.default_rng(RANDOM_STATE)
    rows = []

    for feature in feature_cols:
        drops_f1 = []
        drops_acc = []
        drops_auc = []
        drops_recall = []

        for repeat in range(n_repeats):
            X_perm = X_test.copy()
            values = X_perm[feature].to_numpy(copy=True)
            rng.shuffle(values)
            X_perm[feature] = values

            pool_perm = Pool(X_perm, y_test, cat_features=cat_features)
            y_pred_perm = model.predict(pool_perm)
            y_prob_perm = model.predict_proba(pool_perm)[:, 1]

            perm_accuracy = accuracy_score(y_test, y_pred_perm)
            perm_f1_tidak = f1_score(y_test, y_pred_perm, pos_label=0, zero_division=0)
            perm_roc_auc = roc_auc_score(y_test, y_prob_perm)
            perm_recall_tidak = recall_score(y_test, y_pred_perm, pos_label=0, zero_division=0)

            drops_f1.append(base_f1_tidak - perm_f1_tidak)
            drops_acc.append(base_accuracy - perm_accuracy)
            drops_auc.append(base_roc_auc - perm_roc_auc)
            drops_recall.append(base_recall_tidak - perm_recall_tidak)

        rows.append({
            "feature": feature,
            "importance_mean_f1_tidak": float(np.mean(drops_f1)),
            "importance_std_f1_tidak": float(np.std(drops_f1, ddof=1)),
            "importance_mean_accuracy": float(np.mean(drops_acc)),
            "importance_std_accuracy": float(np.std(drops_acc, ddof=1)),
            "importance_mean_roc_auc": float(np.mean(drops_auc)),
            "importance_std_roc_auc": float(np.std(drops_auc, ddof=1)),
            "importance_mean_recall_tidak": float(np.mean(drops_recall)),
            "importance_std_recall_tidak": float(np.std(drops_recall, ddof=1)),
            "is_score_feature": feature in SCORE_FEATURES,
            "is_top3_domain_lama": feature in TOP3_DOMAIN_LAMA,
            "is_fallback_top_shap": feature in FALLBACK_TOP_SHAP_FEATURES,
        })

    df_perm = pd.DataFrame(rows)
    df_perm = df_perm.sort_values("importance_mean_f1_tidak", ascending=False).reset_index(drop=True)
    df_perm["rank"] = np.arange(1, len(df_perm) + 1)

    base_scores = {
        "base_accuracy": float(base_accuracy),
        "base_f1_tidak_layak": float(base_f1_tidak),
        "base_roc_auc": float(base_roc_auc),
        "base_recall_tidak_layak": float(base_recall_tidak),
        "n_test": int(len(y_test)),
        "n_repeats": int(n_repeats),
    }

    return df_perm, base_scores


def run_permutation_importance_test(df: pd.DataFrame, meta: Optional[dict]) -> pd.DataFrame:
    sep("TES 3 — PERMUTATION IMPORTANCE MODEL FINAL")

    model = load_final_model()

    if model is None:
        print("  [INFO] Model final tidak ditemukan. Melatih ulang full model untuk permutation.")
        model, X_test, y_test, feature_cols, cat_features = train_full_model_for_permutation(df)
    else:
        X_test, y_test, feature_cols, cat_features = prepare_test_for_final_model(df, model, meta)

    print(f"\n  Jumlah fitur untuk permutation: {len(feature_cols)}")
    print(f"  Fitur skor: {[c for c in SCORE_FEATURES if c in feature_cols]}")

    print("\n  Menghitung permutation importance manual...")
    print("  Catatan: n_repeats=10. Kalau agak lama, itu normal. Mesin juga punya batas sabar.")

    df_perm, base_scores = custom_permutation_importance(
        model=model,
        X_test=X_test,
        y_test=y_test,
        feature_cols=feature_cols,
        cat_features=cat_features,
        n_repeats=10,
    )

    save_csv(df_perm, "P1_permutation_importance_f1_tidak_layak.csv")

    with open(OUTPUT_DIR / "P0_permutation_base_scores.json", "w", encoding="utf-8") as f:
        json.dump(base_scores, f, ensure_ascii=False, indent=4)

    print(f"\n  Skor dasar model pada test set:")
    print(f"    Accuracy       : {base_scores['base_accuracy']:.4f}")
    print(f"    F1 Tidak Layak : {base_scores['base_f1_tidak_layak']:.4f}")
    print(f"    ROC-AUC        : {base_scores['base_roc_auc']:.4f}")
    print(f"    Recall Tidak   : {base_scores['base_recall_tidak_layak']:.4f}")

    print("\n  Top 10 permutation importance:")
    print(df_perm.head(10).to_string(index=False))

    # Plot top 15.
    top_plot = df_perm.head(15).sort_values("importance_mean_f1_tidak", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(
        top_plot["feature"],
        top_plot["importance_mean_f1_tidak"],
        xerr=top_plot["importance_std_f1_tidak"],
        edgecolor="white",
    )
    ax.axvline(0, linewidth=1, color="black")
    ax.set_title(
        "Permutation Importance — Dampak Pengacakan Fitur terhadap F1 Tidak Layak",
        fontweight="bold",
    )
    ax.set_xlabel("Drop F1 Tidak Layak saat fitur diacak")
    ax.set_ylabel("Fitur")
    save_fig(fig, "P2_permutation_importance_f1_tidak_layak.png")

    # Plot kontribusi kelompok.
    score_imp = df_perm[df_perm["is_score_feature"]]["importance_mean_f1_tidak"].sum()
    top3_imp = df_perm[df_perm["is_top3_domain_lama"]]["importance_mean_f1_tidak"].sum()
    other_imp = df_perm[
        (~df_perm["is_score_feature"]) & (~df_perm["is_top3_domain_lama"])
    ]["importance_mean_f1_tidak"].sum()

    group_df = pd.DataFrame({
        "group": ["4 skor komposit", "top-3 domain lama", "fitur lain"],
        "sum_importance_mean_f1_tidak": [score_imp, top3_imp, other_imp],
    })
    save_csv(group_df, "P3_permutation_group_importance.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(group_df["group"], group_df["sum_importance_mean_f1_tidak"], edgecolor="white")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Permutation Importance per Kelompok Fitur", fontweight="bold")
    ax.set_ylabel("Total drop F1 Tidak Layak")
    ax.tick_params(axis="x", rotation=15)
    save_fig(fig, "P4_permutation_group_importance.png")

    return df_perm


# ══════════════════════════════════════════════════════════════════════════════
# RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════

def write_final_summary(
    crosstab_summary: pd.DataFrame,
    ablation_results: pd.DataFrame,
    permutation_results: pd.DataFrame,
    shap_importance: pd.DataFrame,
    shap_top_features: List[str],
) -> str:
    sep("RINGKASAN AKHIR — SHAP ABLATION / FEATURE DEPENDENCY CHECK")

    lines = []
    lines.append("RINGKASAN AKHIR — SHAP ABLATION / FEATURE DEPENDENCY CHECK")
    lines.append("=" * 90)
    lines.append("")
    lines.append("Tujuan analisis:")
    lines.append("Menguji apakah fitur penting berdasarkan SHAP benar-benar memengaruhi model final,")
    lines.append("serta memastikan model 16 fitur asli + 4 skor komposit tidak hanya bergantung pada satu fitur.")
    lines.append("")
    lines.append("MODEL YANG DIUJI")
    lines.append("-" * 90)
    lines.append("Pipeline final     : 16 fitur asli bersih + 4 skor komposit")
    lines.append(f"Skor komposit      : {', '.join(SCORE_FEATURES)}")
    lines.append("Skor total         : tidak digunakan")
    lines.append(f"Fitur leakage      : {', '.join(LEAKAGE_COLS)} tidak digunakan")
    lines.append("")

    lines.append("A. TOP FITUR SHAP YANG DIUJI")
    lines.append("-" * 90)
    if shap_importance is not None and not shap_importance.empty:
        cols_print = [c for c in ["rank", "fitur", "mean_abs_shap", "importance_pct", "is_score_feature"] if c in shap_importance.columns]
        for _, row in shap_importance.head(10).iterrows():
            fitur = row["fitur"]
            pct = row["importance_pct"] if "importance_pct" in row and pd.notna(row["importance_pct"]) else np.nan
            mean_abs = row["mean_abs_shap"] if "mean_abs_shap" in row and pd.notna(row["mean_abs_shap"]) else np.nan
            tag = " [SKOR]" if fitur in SCORE_FEATURES else ""
            if pd.notna(pct) and pd.notna(mean_abs):
                lines.append(f"{int(row.get('rank', 0)):>2}. {fitur:<38} | mean|SHAP|={mean_abs:.6f} | {pct:.2f}%{tag}")
            else:
                lines.append(f"- {fitur}{tag}")
    else:
        lines.append(", ".join(shap_top_features[:10]))

    lines.append("")
    lines.append("B. CROSSTAB FITUR PENTING")
    lines.append("-" * 90)

    if crosstab_summary.empty:
        lines.append("Tidak ada hasil crosstab yang tersedia.")
    else:
        for feature in shap_top_features[:8]:
            dff = crosstab_summary[crosstab_summary["feature"] == feature]
            if dff.empty:
                continue

            max_row = dff.sort_values("dominant_pct", ascending=False).iloc[0]
            lines.append(
                f"{feature}: kategori/bin paling dominan = '{max_row['category_or_bin']}' "
                f"→ {max_row['dominant_class']} ({max_row['dominant_pct']:.2f}%) "
                f"[{max_row['dominance_status']}]"
            )

    lines.append("")
    lines.append("C. ABLATION TEST")
    lines.append("-" * 90)

    full = ablation_results[ablation_results["experiment"] == "FULL_MODEL_16_FITUR_4_SKOR"].iloc[0]
    lines.append(
        f"Full model: Accuracy={full['test_accuracy']:.4f}, "
        f"F1 Tidak Layak={full['test_f1_tidak_layak']:.4f}, "
        f"Recall Tidak Layak={full['test_recall_tidak_layak']:.4f}, "
        f"ROC-AUC={full['test_roc_auc']:.4f}"
    )

    top_ablation = (
        ablation_results[ablation_results["experiment"] != "FULL_MODEL_16_FITUR_4_SKOR"]
        .sort_values("drop_f1_tidak_vs_full", ascending=False)
        .head(10)
    )

    for _, row in top_ablation.iterrows():
        lines.append(
            f"{row['experiment']}: "
            f"F1={row['test_f1_tidak_layak']:.4f}, "
            f"drop F1={row['drop_f1_tidak_vs_full']:.4f}, "
            f"Recall={row['test_recall_tidak_layak']:.4f} "
            f"[{row['dependency_status_by_f1_drop']}]"
        )

    lines.append("")
    lines.append("D. PERMUTATION IMPORTANCE")
    lines.append("-" * 90)

    for _, row in permutation_results.head(10).iterrows():
        marker = []
        if row["is_score_feature"]:
            marker.append("SKOR")
        if row["is_top3_domain_lama"]:
            marker.append("TOP3_DOMAIN")
        marker_txt = ", ".join(marker) if marker else "-"
        lines.append(
            f"Rank {int(row['rank'])}: {row['feature']} "
            f"importance={row['importance_mean_f1_tidak']:.4f} ± "
            f"{row['importance_std_f1_tidak']:.4f} [{marker_txt}]"
        )

    lines.append("")
    lines.append("E. INTERPRETASI KRITIS")
    lines.append("-" * 90)

    # Interpretasi individual dinding dan skor.
    row_dinding = ablation_results[ablation_results["experiment"] == "TANPA_DINDING"]
    row_top3_shap = ablation_results[ablation_results["experiment"] == "TANPA_TOP3_SHAP_SAAT_INI"]
    row_scores = ablation_results[ablation_results["experiment"] == "TANPA_4_SKOR_KOMPOSIT"]

    if not row_dinding.empty:
        drop_dinding = float(row_dinding.iloc[0]["drop_f1_tidak_vs_full"])
        if drop_dinding < 0.03:
            lines.append(
                "Penghapusan fitur dinding hanya menurunkan F1 Tidak Layak secara kecil. "
                "Model tidak sepenuhnya bergantung pada dinding saja."
            )
        elif drop_dinding < 0.08:
            lines.append(
                "Penghapusan fitur dinding menurunkan F1 Tidak Layak secara sedang. "
                "Dinding cukup penting dan perlu dijelaskan sebagai indikator kondisi hunian."
            )
        else:
            lines.append(
                "Penghapusan fitur dinding menurunkan F1 Tidak Layak secara besar. "
                "Model sangat bergantung pada dinding sehingga perlu dibahas sebagai dominasi fitur."
            )

    if not row_scores.empty:
        drop_scores = float(row_scores.iloc[0]["drop_f1_tidak_vs_full"])
        if drop_scores < 0.03:
            lines.append(
                "Penghapusan 4 skor komposit hanya memberi pengaruh kecil. "
                "Skor komposit lebih berperan sebagai pendukung interpretasi."
            )
        elif drop_scores < 0.08:
            lines.append(
                "Penghapusan 4 skor komposit memberi pengaruh sedang. "
                "Skor komposit membantu model tetapi bukan satu-satunya sumber keputusan."
            )
        else:
            lines.append(
                "Penghapusan 4 skor komposit memberi pengaruh besar. "
                "Skor komposit terbukti penting dalam keputusan model."
            )

    if not row_top3_shap.empty:
        drop_top3 = float(row_top3_shap.iloc[0]["drop_f1_tidak_vs_full"])
        if drop_top3 < 0.08:
            lines.append(
                "Penghapusan tiga fitur SHAP teratas tidak menghancurkan performa model. "
                "Artinya fitur lain masih memberi informasi tambahan."
            )
        else:
            lines.append(
                "Penghapusan tiga fitur SHAP teratas menurunkan performa secara besar. "
                "Model masih sangat mengandalkan fitur utama tersebut."
            )

    lines.append("")
    lines.append("F. OUTPUT FILE")
    lines.append("-" * 90)
    lines.append("C1/C2/C3/C4 = hasil crosstab fitur SHAP terhadap target.")
    lines.append("A1/A2/A3    = hasil ablation test.")
    lines.append("P1/P2/P3/P4 = permutation importance dan ringkasan kelompok fitur.")
    lines.append("")
    lines.append("Catatan:")
    lines.append("Hasil ini bukan untuk mengganti model final .cbm.")
    lines.append("Hasil ini digunakan untuk mendukung pembahasan SHAP, ablation, dan audit dominasi fitur.")

    summary_text = "\n".join(lines)
    print("\n" + summary_text)

    path = OUTPUT_DIR / "Z_ringkasan_shap_ablation_feature_dependency.txt"
    path.write_text(summary_text, encoding="utf-8")

    print(f"\n  [TXT] Ringkasan akhir disimpan -> {path}")

    return str(path)


def main():
    start_all = time.time()

    sep("START — TEST ABLATION SHAP FINAL")
    print(f"  BASE_DIR   : {BASE_DIR}")
    print(f"  OUTPUT_DIR : {OUTPUT_DIR}")

    df = load_clean_data()

    meta = load_metadata_if_available()

    feature_cols, cat_features, num_features = identify_features(df)
    shap_importance = load_shap_importance(feature_cols)
    shap_top_features = get_top_shap_features(shap_importance, feature_cols)

    print("\n  Fitur SHAP yang diuji:")
    for i, f in enumerate(shap_top_features[:10], start=1):
        print(f"    {i:>2}. {f}")

    save_csv(
        pd.DataFrame({
            "rank": range(1, len(shap_top_features) + 1),
            "feature": shap_top_features,
            "is_score_feature": [f in SCORE_FEATURES for f in shap_top_features],
            "is_top3_domain_lama": [f in TOP3_DOMAIN_LAMA for f in shap_top_features],
        }),
        "F1_top_shap_features_used_for_tests.csv",
    )

    crosstab_summary = run_crosstab_analysis(df, shap_top_features)
    ablation_results = run_ablation_test(df, shap_top_features)
    permutation_results = run_permutation_importance_test(df, meta)

    write_final_summary(
        crosstab_summary=crosstab_summary,
        ablation_results=ablation_results,
        permutation_results=permutation_results,
        shap_importance=shap_importance,
        shap_top_features=shap_top_features,
    )

    print("\n" + "═" * 90)
    print("  SELESAI — test_ablation.py")
    print(f"  Semua output disimpan di: {OUTPUT_DIR}")
    print(f"  Total durasi: {time.time() - start_all:.1f} detik")
    print("═" * 90)


if __name__ == "__main__":
    main()
