"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        eksperimen_16variabel_jadi_4skor.py                                  ║
║  Eksperimen: 16 Variabel Model Lama Langsung Dibagi Menjadi 4 Skor          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Tujuan:                                                                     ║
║  1. Menguji solusi "tanpa double reading": 16 variabel mentah tidak dipakai  ║
║     sebagai fitur model, tetapi hanya dijadikan komponen 4 skor.             ║
║  2. Membandingkan model lama 16+4 dengan model 4 skor dari 16 variabel lama. ║
║  3. Menguji dua skema skor:                                                   ║
║       A. 4 skor bobot lama                                                   ║
║       B. 4 skor bobot rata/setara                                            ║
║  4. Langsung evaluasi: hold-out, train-test gap, K-Fold, multi-random-state, ║
║     feature importance, permutation importance, dan audit leakage skor.      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Variabel yang TIDAK digunakan:                                              ║
║  - gaji                             : leakage kuat                           ║
║  - atap                             : sudah diuji, tidak memberi peningkatan ║
║  - mampu beli baju 2x setahun       : target-proxy / tidak memberi manfaat   ║
║  - gaji untuk makan                 : konstan                                ║
║  - anggota keluarga penerima beasiswa: konstan                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan dari root project:                                                 ║
║      python src/eksperimen_16variabel_jadi_4skor.py                          ║
║                                                                            ║
║  Output:                                                                     ║
║      outputs/eksperimen_16variabel_jadi_4skor/                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT DAN KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import time
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


# ── Direktori ────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

if os.path.basename(SCRIPT_DIR).lower() == "src":
    BASE_DIR = os.path.dirname(SCRIPT_DIR)
else:
    BASE_DIR = SCRIPT_DIR

DATA_FILENAME = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"

DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "data", DATA_FILENAME),
    os.path.join(BASE_DIR, DATA_FILENAME),
    os.path.join(os.getcwd(), "data", DATA_FILENAME),
    os.path.join(os.getcwd(), DATA_FILENAME),
]

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "eksperimen_16variabel_jadi_4skor")
MODEL_DIR = os.path.join(OUTPUT_DIR, "candidate_models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Konfigurasi umum ─────────────────────────────────────────────────────────
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
N_SPLITS_KFOLD = 5
MULTI_RS = list(range(1, 31))   # ubah ke range(1, 101) kalau butuh 100 RS

# Default False agar hasil lebih dekat dengan eksperimen/model lama 500 data.
# Kalau mau metodologi lebih bersih, ubah True.
DROP_DUPLICATES = False

# Script eksperimen, bukan final.
SAVE_AS_FINAL_MODEL = False


# ── Variabel administrasi ────────────────────────────────────────────────────
ADMIN_FEATURES = [
    "pekerjaan",
    "gaji",
    "gaji untuk makan",
    "tempat tinggal",
    "atap",
    "dinding",
    "dinding keseluruhan",
    "lantai",
    "konsumsi listrik",
    "mampu berobat",
    "pendidikan tertinggi",
    "mampu menyekolahkan anak",
    "anggota keluarga penerima beasiswa",
    "frekuensi makan per hari",
    "mampu beli makan yang bergizi",
    "punya mobil",
    "punya motor",
    "kegunaan kenderaan",
    "jumlah kenderaan",
    "mampu beli baju 2x setahun",
    "bahan bakar memasak sehari hari",
]

REMOVED_FEATURES = [
    "gaji",
    "atap",
    "mampu beli baju 2x setahun",
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]


# ── 16 variabel lama yang dijadikan bahan 4 skor ─────────────────────────────
OLD_16_FEATURES = [
    "pekerjaan",
    "tempat tinggal",
    "dinding",
    "dinding keseluruhan",
    "lantai",
    "konsumsi listrik",
    "mampu berobat",
    "pendidikan tertinggi",
    "mampu menyekolahkan anak",
    "frekuensi makan per hari",
    "mampu beli makan yang bergizi",
    "punya mobil",
    "punya motor",
    "kegunaan kenderaan",
    "jumlah kenderaan",
    "bahan bakar memasak sehari hari",
]


# ── Nama skor bobot lama ─────────────────────────────────────────────────────
OLD_SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]


# ── Nama skor bobot rata ─────────────────────────────────────────────────────
EQUAL_SCORE_FEATURES = [
    "skor_kondisi_hunian_rata",
    "skor_kemampuan_dasar_rata",
    "skor_aset_kendaraan_rata",
    "skor_pendidikan_pekerjaan_rata",
]


SCORE_DISPLAY_NAME = {
    "skor_kondisi_hunian": "Kondisi Hunian - Bobot Lama",
    "skor_kemampuan_dasar": "Kemampuan Dasar - Bobot Lama",
    "skor_aset_kendaraan": "Aset Kendaraan - Bobot Lama",
    "skor_pendidikan_pekerjaan": "Pendidikan & Pekerjaan - Bobot Lama",
    "skor_kondisi_hunian_rata": "Kondisi Hunian - Bobot Rata",
    "skor_kemampuan_dasar_rata": "Kemampuan Dasar - Bobot Rata",
    "skor_aset_kendaraan_rata": "Aset Kendaraan - Bobot Rata",
    "skor_pendidikan_pekerjaan_rata": "Pendidikan & Pekerjaan - Bobot Rata",
}


# ── Model yang dibandingkan ──────────────────────────────────────────────────
MODEL_VARIANTS = {
    # Pembanding model lama. Ini masih punya double reading.
    "BASE_16_PLUS_4_BOBOT_LAMA": OLD_16_FEATURES + OLD_SCORE_FEATURES,

    # Kandidat utama: 16 variabel hanya menjadi skor, model hanya membaca 4 skor.
    "ONLY_4SKOR_DARI_16_BOBOT_LAMA": OLD_SCORE_FEATURES,

    # Kandidat alternatif: sama-sama 4 skor, tetapi bobot komponen dibuat rata.
    "ONLY_4SKOR_DARI_16_BOBOT_RATA": EQUAL_SCORE_FEATURES,
}


# ── Parameter CatBoost ───────────────────────────────────────────────────────
CB_PARAMS = {
    "iterations": 700,
    "learning_rate": 0.05,
    "depth": 4,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 60,
    "random_seed": RANDOM_STATE,
    "l2_leaf_reg": 8,
    "random_strength": 2,
    "rsm": 0.8,
    "verbose": False,
}


WARNA = {
    "layak": "#27ae60",
    "tidak": "#e74c3c",
    "primer": "#2980b9",
    "sekunder": "#8e44ad",
    "oranye": "#e67e22",
    "abu": "#7f8c8d",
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
# BAGIAN 2 — UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str, width: int = 90) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 82) -> None:
    print("\n" + "─" * width)
    print(f"  {title}")
    print("─" * width)


def find_dataset_path() -> str:
    for path in DATA_CANDIDATES:
        if os.path.exists(path):
            return path

    msg = "Dataset tidak ditemukan. Kandidat path:\n"
    msg += "\n".join([f"  - {p}" for p in DATA_CANDIDATES])
    raise FileNotFoundError(msg)


def save_fig(fig, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return path


def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def skor_nilai(value: Any, mapping: Dict[Any, float], default: float = 0.0) -> float:
    if pd.isna(value):
        return default

    if value in mapping:
        return float(mapping[value])

    return float(mapping.get(str(value).strip().lower(), default))


def normalisasi_skor(raw_score: float, max_score: float) -> float:
    if max_score <= 0:
        return 0.0
    return round((raw_score / max_score) * 100, 4)


def safe_roc_auc(y_true, y_prob) -> float:
    try:
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


def compute_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_tidak": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "recall_tidak": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_tidak": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "precision_layak": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_layak": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_layak": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc": safe_roc_auc(y_true, y_prob),
    }


def encode_series_for_audit(s: pd.Series) -> pd.Series:
    if str(s.dtype) in ("object", "string", "category"):
        return s.astype(str).fillna("__missing__").astype("category").cat.codes
    return pd.to_numeric(s, errors="coerce").fillna(-999)


def encode_model_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    """
    Agar aman dari error CatBoost kategori, semua object diubah ke kode kategori.
    Ini untuk eksperimen perbandingan, bukan mengubah dataset asli.
    """
    X_enc = X.copy()

    for col in X_enc.columns:
        if str(X_enc[col].dtype) in ("object", "string", "category"):
            X_enc[col] = X_enc[col].astype(str).fillna("__missing__").astype("category").cat.codes
        else:
            X_enc[col] = pd.to_numeric(X_enc[col], errors="coerce").fillna(-999)

    return X_enc


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — PEMBENTUKAN SKOR
# ══════════════════════════════════════════════════════════════════════════════

def skor_listrik_lama(value: Any) -> float:
    try:
        v = float(value)
    except Exception:
        return 0.0
    if v <= 450:
        return 2.0
    if v <= 900:
        return 1.0
    return 0.0


def skor_jumlah_kendaraan_lama(value: Any) -> float:
    try:
        v = int(value)
    except Exception:
        return 0.0
    if v <= 0:
        return 2.0
    if v == 1:
        return 1.0
    return 0.0


def skor_listrik_rata(value: Any) -> float:
    try:
        v = float(value)
    except Exception:
        return 0.0
    if v <= 450:
        return 1.0
    if v <= 900:
        return 0.5
    return 0.0


def skor_jumlah_kendaraan_rata(value: Any) -> float:
    try:
        v = int(value)
    except Exception:
        return 0.0
    if v <= 0:
        return 1.0
    if v == 1:
        return 0.5
    return 0.0


OLD_SCORE_RULES = {
    "skor_kondisi_hunian": {
        "max": 11.0,
        "components": {
            "tempat tinggal": {
                "max": 3.0,
                "mapping": {"menumpang": 3.0, "menyewa": 2.0, "milik sendiri": 0.0},
            },
            "dinding": {
                "max": 3.0,
                "mapping": {"kayu": 3.0, "tembok kualitas rendah": 2.0, "tembok kualitas baik": 0.0},
            },
            "dinding keseluruhan": {
                "max": 1.0,
                "mapping": {"plester": 1.0, "beton": 0.0},
            },
            "lantai": {
                "max": 2.0,
                "mapping": {"semen": 2.0, "keramik": 0.0},
            },
            "bahan bakar memasak sehari hari": {
                "max": 2.0,
                "mapping": {"kayu bakar": 2.0, "gas 3 kg": 1.0},
            },
        },
    },
    "skor_kemampuan_dasar": {
        "max": 10.0,
        "components": {
            "konsumsi listrik": {"max": 2.0, "special": "listrik_lama"},
            "mampu berobat": {"max": 2.0, "mapping": {"tidak": 2.0, "iya": 0.0}},
            "mampu menyekolahkan anak": {"max": 2.0, "mapping": {"tidak": 2.0, "iya": 0.0}},
            "frekuensi makan per hari": {"max": 2.0, "mapping": {2: 2.0, 3: 0.0, "2": 2.0, "3": 0.0}},
            "mampu beli makan yang bergizi": {"max": 2.0, "mapping": {"tidak": 2.0, "iya": 0.0}},
        },
    },
    "skor_aset_kendaraan": {
        "max": 7.0,
        "components": {
            "punya mobil": {"max": 2.0, "mapping": {"tidak": 2.0, "iya": 0.0}},
            "punya motor": {"max": 1.0, "mapping": {"tidak": 1.0, "iya": 0.0}},
            "kegunaan kenderaan": {
                "max": 2.0,
                "mapping": {"tidak punya kenderaan": 2.0, "untuk bekerja": 1.0, "untuk mobilitas": 0.0},
            },
            "jumlah kenderaan": {"max": 2.0, "special": "jumlah_lama"},
        },
    },
    "skor_pendidikan_pekerjaan": {
        "max": 6.0,
        "components": {
            "pendidikan tertinggi": {
                "max": 3.0,
                "mapping": {"sd": 3.0, "smp": 2.0, "sma": 1.0, "smk": 1.0, "d3": 0.0, "s1": 0.0},
            },
            "pekerjaan": {
                "max": 3.0,
                "mapping": {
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
                },
            },
        },
    },
}


EQUAL_SCORE_RULES = {
    "skor_kondisi_hunian_rata": {
        "max": 5.0,
        "components": {
            "tempat tinggal": {"max": 1.0, "mapping": {"menumpang": 1.0, "menyewa": 0.5, "milik sendiri": 0.0}},
            "dinding": {"max": 1.0, "mapping": {"kayu": 1.0, "tembok kualitas rendah": 0.5, "tembok kualitas baik": 0.0}},
            "dinding keseluruhan": {"max": 1.0, "mapping": {"plester": 1.0, "beton": 0.0}},
            "lantai": {"max": 1.0, "mapping": {"semen": 1.0, "keramik": 0.0}},
            "bahan bakar memasak sehari hari": {"max": 1.0, "mapping": {"kayu bakar": 1.0, "gas 3 kg": 0.5}},
        },
    },
    "skor_kemampuan_dasar_rata": {
        "max": 5.0,
        "components": {
            "konsumsi listrik": {"max": 1.0, "special": "listrik_rata"},
            "mampu berobat": {"max": 1.0, "mapping": {"tidak": 1.0, "iya": 0.0}},
            "mampu menyekolahkan anak": {"max": 1.0, "mapping": {"tidak": 1.0, "iya": 0.0}},
            "frekuensi makan per hari": {"max": 1.0, "mapping": {2: 1.0, 3: 0.0, "2": 1.0, "3": 0.0}},
            "mampu beli makan yang bergizi": {"max": 1.0, "mapping": {"tidak": 1.0, "iya": 0.0}},
        },
    },
    "skor_aset_kendaraan_rata": {
        "max": 4.0,
        "components": {
            "punya mobil": {"max": 1.0, "mapping": {"tidak": 1.0, "iya": 0.0}},
            "punya motor": {"max": 1.0, "mapping": {"tidak": 1.0, "iya": 0.0}},
            "kegunaan kenderaan": {
                "max": 1.0,
                "mapping": {"tidak punya kenderaan": 1.0, "untuk bekerja": 0.5, "untuk mobilitas": 0.0},
            },
            "jumlah kenderaan": {"max": 1.0, "special": "jumlah_rata"},
        },
    },
    "skor_pendidikan_pekerjaan_rata": {
        "max": 2.0,
        "components": {
            "pendidikan tertinggi": {
                "max": 1.0,
                "mapping": {"sd": 1.0, "smp": 0.667, "sma": 0.333, "smk": 0.333, "d3": 0.0, "s1": 0.0},
            },
            "pekerjaan": {
                "max": 1.0,
                "mapping": {
                    "pemulung": 1.0,
                    "pekerja lepas": 1.0,
                    "buruh": 0.667,
                    "tukang": 0.667,
                    "pengemudi": 0.667,
                    "sektor agro": 0.667,
                    "pekerja jasa": 0.333,
                    "pedagang": 0.333,
                    "keamanan": 0.333,
                    "karyawan": 0.0,
                    "mandor": 0.0,
                },
            },
        },
    },
}


def component_score(rule: Dict[str, Any], value: Any) -> float:
    special = rule.get("special")
    if special == "listrik_lama":
        return skor_listrik_lama(value)
    if special == "jumlah_lama":
        return skor_jumlah_kendaraan_lama(value)
    if special == "listrik_rata":
        return skor_listrik_rata(value)
    if special == "jumlah_rata":
        return skor_jumlah_kendaraan_rata(value)
    return skor_nilai(value, rule.get("mapping", {}), default=0.0)


def add_scores_from_rules(df_input: pd.DataFrame, rules: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df_input.copy()
    detail_rows = []

    for score_name, cfg in rules.items():
        raw_scores = []

        for row_pos, (idx, row) in enumerate(df.iterrows()):
            raw = 0.0

            for comp, rule in cfg["components"].items():
                value = row.get(comp)
                val_score = component_score(rule, value)
                raw += val_score

                detail_rows.append({
                    "row_index": idx,
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "score_display": SCORE_DISPLAY_NAME.get(score_name, score_name),
                    "component": comp,
                    "input_value": value,
                    "component_score": val_score,
                    "component_max": rule["max"],
                    "score_max_total": cfg["max"],
                })

            raw_scores.append(raw)

        df[f"{score_name}_raw"] = raw_scores
        df[f"{score_name}_max"] = cfg["max"]
        df[score_name] = [normalisasi_skor(v, cfg["max"]) for v in raw_scores]

    return df, pd.DataFrame(detail_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LOAD, CLEANING, SKOR
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_score() -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — LOAD, CLEANING, DAN PEMBENTUKAN SKOR")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    n_awal = len(df)

    missing_cols = [c for c in ADMIN_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing_cols))

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    mv = df.isna().sum()
    mv_df = mv[mv > 0].reset_index()
    if not mv_df.empty:
        mv_df.columns = ["kolom", "jumlah_missing"]
    else:
        mv_df = pd.DataFrame(columns=["kolom", "jumlah_missing"])
    mv_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

    duplicate_count = int(df.duplicated().sum())
    if DROP_DUPLICATES:
        df = df.drop_duplicates().reset_index(drop=True)

    constant_rows = []
    for col in ADMIN_FEATURES:
        if df[col].nunique(dropna=False) <= 1:
            vals = df[col].dropna().unique().tolist()
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, vals)),
                "status": "konstan",
            })
    pd.DataFrame(constant_rows).to_csv(os.path.join(OUTPUT_DIR, "02_kolom_konstan.csv"), index=False)

    df["target"] = df[TARGET_COL].map(LABEL_MAP)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad))

    # Validasi 16 fitur
    missing_16 = [c for c in OLD_16_FEATURES if c not in df.columns]
    if missing_16:
        raise ValueError("OLD_16_FEATURES tidak ditemukan: " + str(missing_16))

    # Tambah skor bobot lama
    df_score, detail_old = add_scores_from_rules(df, OLD_SCORE_RULES)

    # Tambah skor bobot rata
    df_score, detail_equal = add_scores_from_rules(df_score, EQUAL_SCORE_RULES)

    detail_df = pd.concat([detail_old, detail_equal], ignore_index=True)

    # Simpan dataset
    extra_score_cols = []
    for score in OLD_SCORE_FEATURES + EQUAL_SCORE_FEATURES:
        extra_score_cols.extend([score, f"{score}_raw", f"{score}_max"])

    keep_cols = [c for c in ADMIN_FEATURES + [TARGET_COL, "target"] + extra_score_cols if c in df_score.columns]
    df_score[keep_cols].to_csv(os.path.join(OUTPUT_DIR, "03_dataset_dengan_skor.csv"), index=False)
    detail_df.to_csv(os.path.join(OUTPUT_DIR, "04_detail_komponen_skor.csv"), index=False)

    # Formula mapping
    formula_rows = []
    for scheme_name, rules in [("bobot_lama", OLD_SCORE_RULES), ("bobot_rata", EQUAL_SCORE_RULES)]:
        for score, cfg in rules.items():
            for comp, rule in cfg["components"].items():
                formula_rows.append({
                    "scheme": scheme_name,
                    "score_feature": score,
                    "component": comp,
                    "component_max": rule["max"],
                    "score_max_total": cfg["max"],
                    "mapping_or_rule": json.dumps(rule.get("mapping", rule.get("special", "")), ensure_ascii=False),
                    "formula": f"{score} = raw_{score} / {cfg['max']:g} × 100",
                })
    pd.DataFrame(formula_rows).to_csv(os.path.join(OUTPUT_DIR, "05_formula_mapping_skor.csv"), index=False)

    cleaning_summary = pd.DataFrame([{
        "n_awal": n_awal,
        "missing_total": int(mv.sum()),
        "duplicate_count": duplicate_count,
        "drop_duplicates": DROP_DUPLICATES,
        "n_setelah_cleaning": len(df_score),
        "removed_features": ", ".join(REMOVED_FEATURES),
        "old_16_features": ", ".join(OLD_16_FEATURES),
    }])
    cleaning_summary.to_csv(os.path.join(OUTPUT_DIR, "00_cleaning_summary.csv"), index=False)

    print(f"  Data awal             : {n_awal}")
    print(f"  Missing total         : {int(mv.sum())}")
    print(f"  Duplikasi             : {duplicate_count}")
    print(f"  DROP_DUPLICATES       : {DROP_DUPLICATES}")
    print(f"  Data setelah cleaning : {len(df_score)}")
    print(f"  Variabel dibuang      : {REMOVED_FEATURES}")
    print(f"  Eksperimen varian     : {list(MODEL_VARIANTS.keys())}")

    return df_score, detail_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — TRAINING DAN EVALUASI
# ══════════════════════════════════════════════════════════════════════════════

def train_variant(df: pd.DataFrame, variant: str, features: List[str], random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    feature_cols = [c for c in features if c in df.columns]

    X = df[feature_cols].copy()
    X = encode_model_dataframe(X)
    y = df["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=y,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=random_state,
        stratify=y_train,
    )

    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = False
    if len(feature_cols) <= 4:
        params["depth"] = 3
        params["rsm"] = 1.0
        params["l2_leaf_reg"] = 10

    model = CatBoostClassifier(**params)
    model.fit(
        Pool(X_tr, y_tr),
        eval_set=Pool(X_val, y_val),
        plot=False,
    )

    train_pool = Pool(X_train, y_train)
    test_pool = Pool(X_test, y_test)

    y_train_pred = model.predict(train_pool)
    y_train_prob = model.predict_proba(train_pool)[:, 1]

    y_test_pred = model.predict(test_pool)
    y_test_prob = model.predict_proba(test_pool)[:, 1]

    train_m = compute_metrics(y_train, y_train_pred, y_train_prob)
    test_m = compute_metrics(y_test, y_test_pred, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fi = model.get_feature_importance(test_pool, type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "variant": variant,
        "feature": feature_cols,
        "feature_display": [SCORE_DISPLAY_NAME.get(c, c) for c in feature_cols],
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)

    # Simpan model kandidat
    model_path = os.path.join(MODEL_DIR, f"{variant}.cbm")
    model.save_model(model_path)

    return {
        "variant": variant,
        "features": feature_cols,
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "train_metrics": train_m,
        "test_metrics": test_m,
        "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "feature_importance": fi_df,
        "best_iteration": model.get_best_iteration(),
    }


def holdout_comparison(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    sep("BAGIAN 2 — HOLD-OUT COMPARISON")

    rows = []
    all_fi = []
    result_map = {}

    for variant, features in MODEL_VARIANTS.items():
        res = train_variant(df, variant, features, RANDOM_STATE)
        result_map[variant] = res

        train_m = res["train_metrics"]
        test_m = res["test_metrics"]
        cm = res["confusion"]
        top_fi = res["feature_importance"].iloc[0]

        row = {
            "variant": variant,
            "n_features": len(res["features"]),
            "features": ", ".join(res["features"]),
            **{f"test_{k}": v for k, v in test_m.items()},
            **{f"train_{k}": v for k, v in train_m.items()},
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            **cm,
            "best_iteration": res["best_iteration"],
            "top_feature": top_fi["feature"],
            "top_feature_importance_pct": top_fi["importance_pct"],
        }

        rows.append(row)
        all_fi.append(res["feature_importance"])

        print(
            f"  {variant:<34} Acc={test_m['accuracy']:.4f} | "
            f"F1 Tidak={test_m['f1_tidak']:.4f} | AUC={test_m['roc_auc']:.4f} | "
            f"Top={top_fi['feature']} ({top_fi['importance_pct']:.2f}%)"
        )

        # Classification report
        pred = res["model"].predict(Pool(res["X_test"], res["y_test"]))
        report = classification_report(
            res["y_test"],
            pred,
            target_names=["Tidak Layak", "Layak"],
            digits=4,
            zero_division=0,
        )
        with open(os.path.join(OUTPUT_DIR, f"report_{variant}.txt"), "w", encoding="utf-8") as f:
            f.write(report)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "06_holdout_comparison.csv"), index=False)

    fi_df = pd.concat(all_fi, ignore_index=True)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "07_feature_importance_all_variants.csv"), index=False)

    # Delta vs base
    base = out[out["variant"] == "BASE_16_PLUS_4_BOBOT_LAMA"].iloc[0]
    delta_rows = []

    for _, row in out.iterrows():
        delta_rows.append({
            "variant": row["variant"],
            "delta_accuracy_vs_base": row["test_accuracy"] - base["test_accuracy"],
            "delta_f1_tidak_vs_base": row["test_f1_tidak"] - base["test_f1_tidak"],
            "delta_roc_auc_vs_base": row["test_roc_auc"] - base["test_roc_auc"],
            "delta_recall_tidak_vs_base": row["test_recall_tidak"] - base["test_recall_tidak"],
            "delta_precision_tidak_vs_base": row["test_precision_tidak"] - base["test_precision_tidak"],
            "gap_f1_tidak": row["gap_f1_tidak"],
            "top_feature": row["top_feature"],
            "top_feature_importance_pct": row["top_feature_importance_pct"],
        })

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(os.path.join(OUTPUT_DIR, "08_delta_vs_base.csv"), index=False)

    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(out))
    w = 0.25
    ax.bar(x - w, out["test_accuracy"], width=w, label="Accuracy", edgecolor="white")
    ax.bar(x, out["test_f1_tidak"], width=w, label="F1 Tidak Layak", edgecolor="white")
    ax.bar(x + w, out["test_roc_auc"], width=w, label="ROC-AUC", edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(out["variant"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Hold-out Comparison: 16+4 vs 4 Skor dari 16 Variabel", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "06_holdout_comparison.png")

    # Plot FI tiap varian
    for variant in MODEL_VARIANTS:
        temp = fi_df[fi_df["variant"] == variant].head(20).sort_values("importance")
        fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(temp))))
        ax.barh(temp["feature_display"], temp["importance"], edgecolor="white")
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Feature Importance — {variant}", fontweight="bold")
        max_v = max(temp["importance"].max(), 1e-6)
        for y, v in enumerate(temp["importance"]):
            ax.text(v + max_v * 0.01, y, f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
        fig.tight_layout()
        save_fig(fig, f"FI_{variant}.png")

    return out, fi_df, result_map


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — K-FOLD, MULTI-RS, AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def kfold_variant(df: pd.DataFrame, variant: str, features: List[str]) -> Dict[str, Any]:
    feature_cols = [c for c in features if c in df.columns]
    X = encode_model_dataframe(df[feature_cols].copy())
    y = df["target"].copy()

    skf = StratifiedKFold(n_splits=N_SPLITS_KFOLD, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train,
            y_train,
            test_size=VAL_SIZE_FROM_TRAIN,
            random_state=RANDOM_STATE + fold,
            stratify=y_train,
        )

        params = CB_PARAMS.copy()
        params["random_seed"] = RANDOM_STATE + fold
        params["verbose"] = False
        if len(feature_cols) <= 4:
            params["depth"] = 3
            params["rsm"] = 1.0
            params["l2_leaf_reg"] = 10

        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr, y_tr),
            eval_set=Pool(X_val, y_val),
            plot=False,
        )

        pred = model.predict(Pool(X_test, y_test))
        prob = model.predict_proba(Pool(X_test, y_test))[:, 1]
        m = compute_metrics(y_test, pred, prob)

        rows.append({
            "variant": variant,
            "fold": fold,
            **m,
            "best_iteration": model.get_best_iteration(),
        })

    detail = pd.DataFrame(rows)
    agg = {"variant": variant}

    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        agg[f"{metric}_mean"] = detail[metric].mean()
        agg[f"{metric}_std"] = detail[metric].std()
        agg[f"{metric}_min"] = detail[metric].min()
        agg[f"{metric}_max"] = detail[metric].max()

    return {"detail": detail, "agg": agg}


def kfold_all(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 3 — K-FOLD VALIDATION")

    details = []
    aggs = []

    for variant, features in MODEL_VARIANTS.items():
        res = kfold_variant(df, variant, features)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<34} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "09_kfold_detail.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "10_kfold_summary.csv"), index=False)

    return detail_df, agg_df


def multi_rs_variant(df: pd.DataFrame, variant: str, features: List[str]) -> Dict[str, Any]:
    rows = []

    for rs in MULTI_RS:
        res = train_variant(df, variant, features, random_state=rs)
        train_m = res["train_metrics"]
        test_m = res["test_metrics"]
        top_fi = res["feature_importance"].iloc[0]

        rows.append({
            "variant": variant,
            "random_state": rs,
            **test_m,
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            **res["confusion"],
            "top_feature": top_fi["feature"],
            "top_feature_importance_pct": top_fi["importance_pct"],
        })

    detail = pd.DataFrame(rows)
    agg = {"variant": variant}

    for metric in [
        "accuracy",
        "f1_tidak",
        "roc_auc",
        "precision_tidak",
        "recall_tidak",
        "gap_accuracy",
        "gap_f1_tidak",
        "gap_roc_auc",
    ]:
        agg[f"{metric}_mean"] = detail[metric].mean()
        agg[f"{metric}_std"] = detail[metric].std()
        agg[f"{metric}_min"] = detail[metric].min()
        agg[f"{metric}_max"] = detail[metric].max()

    return {"detail": detail, "agg": agg}


def multi_rs_all(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 4 — MULTI-RANDOM-STATE")

    details = []
    aggs = []

    for variant, features in MODEL_VARIANTS.items():
        res = multi_rs_variant(df, variant, features)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<34} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f} | "
            f"Gap F1={res['agg']['gap_f1_tidak_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "11_multi_rs_detail.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "12_multi_rs_summary.csv"), index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(agg_df["variant"], agg_df["f1_tidak_mean"], yerr=agg_df["f1_tidak_std"], edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean F1 Tidak Layak")
    ax.set_title("Multi-RS Mean F1 Tidak Layak", fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "12_multi_rs_f1_mean.png")

    return detail_df, agg_df


def leakage_audit_scores(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 5 — AUDIT LEAKAGE PADA SKOR")

    audit_features = OLD_SCORE_FEATURES + EQUAL_SCORE_FEATURES
    y = df["target"].copy()

    one_rows = []
    corr_rows = []

    X_enc_all = pd.DataFrame({col: encode_series_for_audit(df[col]) for col in audit_features})
    try:
        mi = mutual_info_classif(X_enc_all, y, discrete_features="auto", random_state=RANDOM_STATE)
        mi_map = dict(zip(X_enc_all.columns, mi))
    except Exception:
        mi_map = {c: np.nan for c in X_enc_all.columns}

    for col in audit_features:
        X_col = encode_series_for_audit(df[col]).to_frame(name=col)

        tree = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
        tree.fit(X_col, y)
        pred = tree.predict(X_col)

        try:
            prob = tree.predict_proba(X_col)[:, 1]
            auc = roc_auc_score(y, prob)
        except Exception:
            auc = np.nan

        one_rows.append({
            "feature": col,
            "scheme": "bobot_lama" if col in OLD_SCORE_FEATURES else "bobot_rata",
            "one_node_accuracy": accuracy_score(y, pred),
            "one_node_f1_tidak": f1_score(y, pred, pos_label=0, zero_division=0),
            "one_node_roc_auc": auc,
            "risk_level": (
                "SANGAT TINGGI" if accuracy_score(y, pred) >= 0.95 else
                "TINGGI" if accuracy_score(y, pred) >= 0.90 else
                "SEDANG" if accuracy_score(y, pred) >= 0.85 else
                "RENDAH"
            ),
        })

        corr = X_col[col].corr(y, method="spearman")
        corr_rows.append({
            "feature": col,
            "scheme": "bobot_lama" if col in OLD_SCORE_FEATURES else "bobot_rata",
            "spearman_signed": corr,
            "spearman_abs": abs(corr) if pd.notna(corr) else np.nan,
            "mutual_info": mi_map.get(col, np.nan),
        })

    one_df = pd.DataFrame(one_rows).sort_values("one_node_accuracy", ascending=False)
    corr_df = pd.DataFrame(corr_rows).sort_values("spearman_abs", ascending=False)

    one_df.to_csv(os.path.join(OUTPUT_DIR, "13_leakage_one_node_skor.csv"), index=False)
    corr_df.to_csv(os.path.join(OUTPUT_DIR, "14_leakage_corr_mi_skor.csv"), index=False)

    print("\n  One-node skor:")
    print(one_df.round(4).to_string(index=False))

    print("\n  Korelasi/MI skor:")
    print(corr_df.round(4).to_string(index=False))

    return one_df, corr_df


def permutation_importance_selected(result_map: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 6 — PERMUTATION IMPORTANCE")

    rows = []

    for variant, res in result_map.items():
        model = res["model"]
        X_test = res["X_test"]
        y_test = res["y_test"]

        class Wrapper:
            def __init__(self, cb_model):
                self.cb_model = cb_model

            def predict(self, X):
                return self.cb_model.predict(Pool(X))

            def score(self, X, y):
                pred = self.predict(X)
                return f1_score(y, pred, pos_label=0, zero_division=0)

        try:
            pi = permutation_importance(
                Wrapper(model),
                X_test,
                y_test,
                n_repeats=20,
                random_state=RANDOM_STATE,
            )

            for feature, mean_drop, std_drop in zip(res["features"], pi.importances_mean, pi.importances_std):
                rows.append({
                    "variant": variant,
                    "feature": feature,
                    "importance_mean_f1_tidak_drop": mean_drop,
                    "importance_std": std_drop,
                })
        except Exception as e:
            print(f"  [SKIP] {variant}: {e}")

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["variant", "importance_mean_f1_tidak_drop"], ascending=[True, False])
    out.to_csv(os.path.join(OUTPUT_DIR, "15_permutation_importance.csv"), index=False)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — KEPUTUSAN DAN RINGKASAN
# ══════════════════════════════════════════════════════════════════════════════

def make_decision_table(
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    one_df: pd.DataFrame,
    fi_df: pd.DataFrame,
) -> pd.DataFrame:
    base = holdout_df[holdout_df["variant"] == "BASE_16_PLUS_4_BOBOT_LAMA"].iloc[0]
    base_k = kfold_df[kfold_df["variant"] == "BASE_16_PLUS_4_BOBOT_LAMA"].iloc[0]
    base_r = rs_df[rs_df["variant"] == "BASE_16_PLUS_4_BOBOT_LAMA"].iloc[0]

    rows = []

    for variant in MODEL_VARIANTS.keys():
        h = holdout_df[holdout_df["variant"] == variant].iloc[0]
        k = kfold_df[kfold_df["variant"] == variant].iloc[0]
        r = rs_df[rs_df["variant"] == variant].iloc[0]

        fi_v = fi_df[fi_df["variant"] == variant]
        top_fi = fi_v.iloc[0]
        top_pct = top_fi["importance_pct"]

        is_4score = "ONLY_4SKOR" in variant

        if not is_4score:
            recommendation = "BASELINE PEMBANDING"
            reason = "Model lama, tetapi masih memiliki double reading karena fitur mentah juga masuk skor."
        else:
            red_flags = []
            positives = []

            if h["test_f1_tidak"] >= 0.85:
                positives.append("F1 holdout memenuhi target")
            if k["f1_tidak_mean"] >= 0.80:
                positives.append("K-Fold cukup baik")
            if r["f1_tidak_mean"] >= 0.80:
                positives.append("Multi-RS cukup baik")
            if top_pct >= 85:
                red_flags.append("importance terlalu dominan di satu skor")
            elif top_pct >= 70:
                red_flags.append("importance cukup dominan di satu skor")

            if h["test_f1_tidak"] < base["test_f1_tidak"] - 0.05:
                red_flags.append("F1 holdout turun cukup jauh dari baseline")
            if r["f1_tidak_mean"] < base_r["f1_tidak_mean"] - 0.05:
                red_flags.append("F1 Multi-RS turun cukup jauh dari baseline")

            if h["gap_f1_tidak"] > 0.10:
                red_flags.append("gap F1 besar")

            if not red_flags and positives:
                recommendation = "LAYAK DIPERTIMBANGKAN"
                reason = "; ".join(positives)
            elif positives:
                recommendation = "KANDIDAT PEMBANDING, BELUM FINAL"
                reason = "Positif: " + "; ".join(positives) + " | Catatan: " + "; ".join(red_flags)
            else:
                recommendation = "TIDAK DIREKOMENDASIKAN FINAL"
                reason = "; ".join(red_flags) if red_flags else "Tidak menunjukkan keunggulan yang jelas."

        rows.append({
            "variant": variant,
            "n_features": h["n_features"],
            "holdout_accuracy": h["test_accuracy"],
            "holdout_f1_tidak": h["test_f1_tidak"],
            "holdout_roc_auc": h["test_roc_auc"],
            "delta_f1_holdout_vs_base": h["test_f1_tidak"] - base["test_f1_tidak"],
            "kfold_f1_tidak_mean": k["f1_tidak_mean"],
            "kfold_f1_tidak_std": k["f1_tidak_std"],
            "delta_kfold_f1_vs_base": k["f1_tidak_mean"] - base_k["f1_tidak_mean"],
            "multi_rs_f1_tidak_mean": r["f1_tidak_mean"],
            "multi_rs_f1_tidak_std": r["f1_tidak_std"],
            "delta_multi_rs_f1_vs_base": r["f1_tidak_mean"] - base_r["f1_tidak_mean"],
            "gap_f1_tidak": h["gap_f1_tidak"],
            "top_feature": top_fi["feature"],
            "top_feature_importance_pct": top_pct,
            "recommendation": recommendation,
            "reason": reason,
        })

    decision_df = pd.DataFrame(rows)
    decision_df.to_csv(os.path.join(OUTPUT_DIR, "16_keputusan_model_16jadi4skor.csv"), index=False)
    return decision_df


def write_summary(
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    decision_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 7 — RINGKASAN AKHIR")

    lines = []
    lines.append("RINGKASAN EKSPERIMEN — 16 VARIABEL MODEL LAMA LANGSUNG JADI 4 SKOR")
    lines.append("=" * 90)
    lines.append("")
    lines.append("A. KONSEP")
    lines.append("-" * 90)
    lines.append("Eksperimen ini menguji solusi untuk masalah double reading.")
    lines.append("Pada model 4 skor, 16 variabel mentah tidak lagi menjadi fitur model.")
    lines.append("Enam belas variabel hanya dipakai sebagai komponen pembentuk 4 skor.")
    lines.append("")
    lines.append("Variabel yang dibuang:")
    for col in REMOVED_FEATURES:
        lines.append(f"- {col}")
    lines.append("")
    lines.append("B. MODEL YANG DIBANDINGKAN")
    lines.append("-" * 90)
    lines.append("1. BASE_16_PLUS_4_BOBOT_LAMA: model lama pembanding, masih double reading.")
    lines.append("2. ONLY_4SKOR_DARI_16_BOBOT_LAMA: 4 skor dari 16 variabel, bobot lama.")
    lines.append("3. ONLY_4SKOR_DARI_16_BOBOT_RATA: 4 skor dari 16 variabel, bobot rata.")
    lines.append("")
    lines.append("C. HASIL HOLD-OUT")
    lines.append("-" * 90)
    for _, r in holdout_df.iterrows():
        lines.append(
            f"{r['variant']}: Acc={r['test_accuracy']:.4f}, "
            f"F1 Tidak={r['test_f1_tidak']:.4f}, AUC={r['test_roc_auc']:.4f}, "
            f"Top={r['top_feature']} ({r['top_feature_importance_pct']:.2f}%)"
        )
    lines.append("")
    lines.append("D. HASIL K-FOLD")
    lines.append("-" * 90)
    for _, r in kfold_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}"
        )
    lines.append("")
    lines.append("E. HASIL MULTI-RANDOM-STATE")
    lines.append("-" * 90)
    for _, r in rs_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}, Gap F1={r['gap_f1_tidak_mean']:.4f}"
        )
    lines.append("")
    lines.append("F. KEPUTUSAN")
    lines.append("-" * 90)
    for _, r in decision_df.iterrows():
        lines.append(f"{r['variant']}:")
        lines.append(f"  Rekomendasi : {r['recommendation']}")
        lines.append(f"  Alasan      : {r['reason']}")
        lines.append(f"  Delta F1 holdout vs base : {r['delta_f1_holdout_vs_base']:.4f}")
        lines.append(f"  Delta F1 Multi-RS vs base: {r['delta_multi_rs_f1_vs_base']:.4f}")
        lines.append(f"  Top feature              : {r['top_feature']} ({r['top_feature_importance_pct']:.2f}%)")
        lines.append("")
    lines.append("G. FILE PENTING")
    lines.append("-" * 90)
    lines.append("- 06_holdout_comparison.csv")
    lines.append("- 07_feature_importance_all_variants.csv")
    lines.append("- 10_kfold_summary.csv")
    lines.append("- 12_multi_rs_summary.csv")
    lines.append("- 13_leakage_one_node_skor.csv")
    lines.append("- 14_leakage_corr_mi_skor.csv")
    lines.append("- 15_permutation_importance.csv")
    lines.append("- 16_keputusan_model_16jadi4skor.csv")
    lines.append("")

    summary = "\n".join(lines)
    print(summary)

    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_EKSPERIMEN_16JADI4SKOR.txt"), "w", encoding="utf-8") as f:
        f.write(summary)


def save_metadata(decision_df: pd.DataFrame) -> None:
    meta = {
        "script": "eksperimen_16variabel_jadi_4skor.py",
        "drop_duplicates": DROP_DUPLICATES,
        "removed_features": REMOVED_FEATURES,
        "old_16_features": OLD_16_FEATURES,
        "model_variants": MODEL_VARIANTS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "multi_rs": MULTI_RS,
        "cb_params": CB_PARAMS,
        "decision": decision_df.to_dict(orient="records"),
        "note": "Script eksperimen. Tidak menimpa model final.",
    }

    with open(os.path.join(OUTPUT_DIR, "metadata_eksperimen_16jadi4skor.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4, default=str)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI EKSPERIMEN — 16 VARIABEL JADI 4 SKOR")

    df_score, detail_df = load_clean_score()

    holdout_df, fi_df, result_map = holdout_comparison(df_score)
    kfold_detail_df, kfold_summary_df = kfold_all(df_score)
    multi_detail_df, multi_summary_df = multi_rs_all(df_score)
    one_df, corr_df = leakage_audit_scores(df_score)
    perm_df = permutation_importance_selected(result_map)

    decision_df = make_decision_table(
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
        one_df=one_df,
        fi_df=fi_df,
    )

    write_summary(
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
        decision_df=decision_df,
    )

    save_metadata(decision_df)

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Model kandidat: {MODEL_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File pertama yang harus dibaca:")
    print("  - Z_RINGKASAN_EKSPERIMEN_16JADI4SKOR.txt")
    print("  - 16_keputusan_model_16jadi4skor.csv")
    print("  - 06_holdout_comparison.csv")
    print("  - 10_kfold_summary.csv")
    print("  - 12_multi_rs_summary.csv")
    print("  - 07_feature_importance_all_variants.csv")


if __name__ == "__main__":
    main()
