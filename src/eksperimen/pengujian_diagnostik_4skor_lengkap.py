"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              pengujian_diagnostik_4skor_lengkap.py                          ║
║  Audit Lengkap Model Baru 4 Skor: Overfitting, Leakage, Dominasi Skor,       ║
║  K-Fold, Multi-Random-State, Learning Curve, dan Interpretasi                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Digunakan setelah menjalankan:                                              ║
║      python src/training_4skor_detail_v2_cleaning.py                         ║
║                                                                            ║
║  Tujuan script:                                                              ║
║  1. Mengecek apakah model 4 skor mengalami overfitting.                      ║
║  2. Mengecek apakah ada data leakage pada skor atau komponen skor.           ║
║  3. Mengecek mengapa skor_kemampuan_dasar terlalu dominan.                   ║
║  4. Menguji kestabilan model dengan K-Fold dan multi-random-state.           ║
║  5. Membuat output CSV, TXT, dan grafik untuk bahan bimbingan/skripsi.       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Output: outputs/diagnostik_4skor_lengkap/                                   ║
║                                                                            ║
║  Jalankan dari root project:                                                 ║
║      python src/pengujian_diagnostik_4skor_lengkap.py                        ║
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

MODEL_PATH_CANDIDATES = [
    os.path.join(BASE_DIR, "models", "catboost_final.cbm"),
    os.path.join(os.getcwd(), "models", "catboost_final.cbm"),
]

META_PATH_CANDIDATES = [
    os.path.join(BASE_DIR, "models", "model_metadata.pkl"),
    os.path.join(os.getcwd(), "models", "model_metadata.pkl"),
]

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "diagnostik_4skor_lengkap")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Konfigurasi dataset dan model ────────────────────────────────────────────
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20

SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

SCORE_DISPLAY_NAME = {
    "skor_kondisi_hunian": "Indikator Kondisi Hunian",
    "skor_kemampuan_dasar": "Indikator Kemampuan Dasar",
    "skor_aset_kendaraan": "Indikator Aset Kendaraan",
    "skor_pendidikan_pekerjaan": "Indikator Pendidikan dan Pekerjaan",
}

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

CONSTANT_COLS_EXPECTED = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

EXCLUDED_FROM_SCORE_AND_MODEL = ["gaji"] + CONSTANT_COLS_EXPECTED

SCORE_GROUPS = {
    "skor_kondisi_hunian": [
        "tempat tinggal",
        "atap",
        "dinding",
        "dinding keseluruhan",
        "lantai",
        "bahan bakar memasak sehari hari",
    ],
    "skor_kemampuan_dasar": [
        "konsumsi listrik",
        "mampu berobat",
        "mampu menyekolahkan anak",
        "frekuensi makan per hari",
        "mampu beli makan yang bergizi",
        "mampu beli baju 2x setahun",
    ],
    "skor_aset_kendaraan": [
        "punya mobil",
        "punya motor",
        "kegunaan kenderaan",
        "jumlah kenderaan",
    ],
    "skor_pendidikan_pekerjaan": [
        "pendidikan tertinggi",
        "pekerjaan",
    ],
}

CB_PARAMS = {
    "iterations": 700,
    "learning_rate": 0.05,
    "depth": 3,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 60,
    "random_seed": RANDOM_STATE,
    "l2_leaf_reg": 10,
    "random_strength": 2,
    "rsm": 1.0,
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

def sep(title: str, width: int = 82) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 76) -> None:
    print("\n" + "─" * width)
    print(f"  {title}")
    print("─" * width)


def find_existing_path(candidates: List[str], label: str, required: bool = True) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path

    if required:
        msg = f"{label} tidak ditemukan. Kandidat path:\n"
        msg += "\n".join([f"  - {p}" for p in candidates])
        raise FileNotFoundError(msg)

    return ""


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

    value_str = str(value).strip().lower()
    return float(mapping.get(value_str, default))


def normalisasi_skor(raw_score: float, max_score: float) -> float:
    if max_score <= 0:
        return 0.0
    return round((raw_score / max_score) * 100, 4)


def format4(v: Any) -> str:
    try:
        if pd.isna(v):
            return "-"
        return f"{float(v):.4f}"
    except Exception:
        return "-"


def status_pass(condition: bool) -> str:
    return "PASS" if condition else "PERLU DICEK"


def safe_roc_auc(y_true, y_prob) -> float:
    try:
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — ATURAN SKOR SAMA DENGAN TRAINING 4 SKOR
# ══════════════════════════════════════════════════════════════════════════════

SCORE_COMPONENT_RULES = {
    # A. Kondisi hunian
    "tempat tinggal": {
        "score_group": "skor_kondisi_hunian",
        "max": 3.0,
        "mapping": {
            "menumpang": 3.0,
            "menyewa": 2.0,
            "milik sendiri": 0.0,
        },
    },
    "atap": {
        "score_group": "skor_kondisi_hunian",
        "max": 2.0,
        "mapping": {
            "seng kualitas rendah": 2.0,
            "seng kualitas baik": 0.0,
        },
    },
    "dinding": {
        "score_group": "skor_kondisi_hunian",
        "max": 3.0,
        "mapping": {
            "kayu": 3.0,
            "tembok kualitas rendah": 2.0,
            "tembok kualitas baik": 0.0,
        },
    },
    "dinding keseluruhan": {
        "score_group": "skor_kondisi_hunian",
        "max": 1.0,
        "mapping": {
            "plester": 1.0,
            "beton": 0.0,
        },
    },
    "lantai": {
        "score_group": "skor_kondisi_hunian",
        "max": 2.0,
        "mapping": {
            "semen": 2.0,
            "keramik": 0.0,
        },
    },
    "bahan bakar memasak sehari hari": {
        "score_group": "skor_kondisi_hunian",
        "max": 2.0,
        "mapping": {
            "kayu bakar": 2.0,
            "gas 3 kg": 1.0,
        },
    },

    # B. Kemampuan dasar
    "konsumsi listrik": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "type": "numeric_listrik",
    },
    "mampu berobat": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {"tidak": 2.0, "iya": 0.0},
    },
    "mampu menyekolahkan anak": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {"tidak": 2.0, "iya": 0.0},
    },
    "frekuensi makan per hari": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {2: 2.0, 3: 0.0, "2": 2.0, "3": 0.0},
    },
    "mampu beli makan yang bergizi": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {"tidak": 2.0, "iya": 0.0},
    },
    "mampu beli baju 2x setahun": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {"tidak": 2.0, "iya": 0.0},
    },

    # C. Aset kendaraan
    "punya mobil": {
        "score_group": "skor_aset_kendaraan",
        "max": 2.0,
        "mapping": {"tidak": 2.0, "iya": 0.0},
    },
    "punya motor": {
        "score_group": "skor_aset_kendaraan",
        "max": 1.0,
        "mapping": {"tidak": 1.0, "iya": 0.0},
    },
    "kegunaan kenderaan": {
        "score_group": "skor_aset_kendaraan",
        "max": 2.0,
        "mapping": {
            "tidak punya kenderaan": 2.0,
            "untuk bekerja": 1.0,
            "untuk mobilitas": 0.0,
        },
    },
    "jumlah kenderaan": {
        "score_group": "skor_aset_kendaraan",
        "max": 2.0,
        "type": "numeric_jumlah_kendaraan",
    },

    # D. Pendidikan pekerjaan
    "pendidikan tertinggi": {
        "score_group": "skor_pendidikan_pekerjaan",
        "max": 3.0,
        "mapping": {
            "sd": 3.0,
            "smp": 2.0,
            "sma": 1.0,
            "smk": 1.0,
            "d3": 0.0,
            "s1": 0.0,
        },
    },
    "pekerjaan": {
        "score_group": "skor_pendidikan_pekerjaan",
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
}


def skor_listrik(value: Any) -> float:
    try:
        v = float(value)
    except Exception:
        return 0.0

    if v <= 450:
        return 2.0
    if v <= 900:
        return 1.0
    return 0.0


def skor_jumlah_kendaraan(value: Any) -> float:
    try:
        v = int(value)
    except Exception:
        return 0.0

    if v <= 0:
        return 2.0
    if v == 1:
        return 1.0
    return 0.0


def component_score(feature: str, value: Any) -> float:
    rule = SCORE_COMPONENT_RULES[feature]

    if rule.get("type") == "numeric_listrik":
        return skor_listrik(value)

    if rule.get("type") == "numeric_jumlah_kendaraan":
        return skor_jumlah_kendaraan(value)

    return skor_nilai(value, rule.get("mapping", {}), default=0.0)


def get_score_maxima() -> Dict[str, float]:
    maxima = {score: 0.0 for score in SCORE_FEATURES}
    for feature, rule in SCORE_COMPONENT_RULES.items():
        maxima[rule["score_group"]] += float(rule["max"])
    return maxima


SCORE_MAXIMA = get_score_maxima()


def detect_constant_columns(df: pd.DataFrame) -> List[str]:
    constants = []
    for col in ADMIN_FEATURES:
        if col not in df.columns or col == "gaji":
            continue
        if df[col].nunique(dropna=False) <= 1:
            constants.append(col)
    return constants


def add_4_scores_with_details(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_score = df_input.copy()
    raw_by_score = {score: np.zeros(len(df_score), dtype=float) for score in SCORE_FEATURES}
    detail_rows = []

    for pos, (idx, row) in enumerate(df_score.iterrows()):
        for feature, rule in SCORE_COMPONENT_RULES.items():
            group = rule["score_group"]
            value = row.get(feature)
            comp_score = component_score(feature, value)
            raw_by_score[group][pos] += comp_score

            detail_rows.append({
                "row_index": idx,
                "row_position": pos,
                "score_feature": group,
                "score_display": SCORE_DISPLAY_NAME.get(group, group),
                "component": feature,
                "input_value": value,
                "component_score": comp_score,
                "component_max": float(rule["max"]),
            })

    for score in SCORE_FEATURES:
        max_score = SCORE_MAXIMA[score]
        df_score[score] = [normalisasi_skor(v, max_score) for v in raw_by_score[score]]
        df_score[f"{score}_raw"] = raw_by_score[score]
        df_score[f"{score}_max"] = max_score

    return df_score, pd.DataFrame(detail_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LOAD DATA, CLEANING, DAN SKOR
# ══════════════════════════════════════════════════════════════════════════════

def load_and_prepare_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — LOAD DATA, CLEANING, DAN PEMBENTUKAN 4 SKOR")

    data_path = find_existing_path(DATA_CANDIDATES, "Dataset", required=True)
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    print(f"  Ukuran awal: {df.shape[0]} baris × {df.shape[1]} kolom")

    missing_required = [c for c in ADMIN_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing_required:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing_required))

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    # Cleaning konstan
    constant_cols = detect_constant_columns(df)
    constant_rows = []
    if constant_cols:
        print("\n  Kolom konstan terdeteksi:")
        for col in constant_cols:
            val = df[col].dropna().unique().tolist()
            print(f"    - {col}: {val}")
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, val)),
                "status": "dihapus sebelum skor/model",
            })
        df_clean = df.drop(columns=constant_cols, errors="ignore")
    else:
        print("  Tidak ada kolom konstan.")
        df_clean = df.copy()

    pd.DataFrame(constant_rows).to_csv(
        os.path.join(OUTPUT_DIR, "D0_kolom_konstan_dihapus.csv"),
        index=False,
    )

    # Validasi target
    df_clean["target"] = df_clean[TARGET_COL].map(LABEL_MAP)
    if df_clean["target"].isna().any():
        bad = df_clean.loc[df_clean["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Target tidak sesuai LABEL_MAP: {bad}")

    df_score, detail_df = add_4_scores_with_details(df_clean)

    # Simpan dataset audit
    score_cols_extra = []
    for score in SCORE_FEATURES:
        score_cols_extra.extend([score, f"{score}_raw", f"{score}_max"])

    keep_cols = [c for c in ADMIN_FEATURES + [TARGET_COL, "target"] + score_cols_extra if c in df_score.columns]
    df_score[keep_cols].to_csv(os.path.join(OUTPUT_DIR, "D1_dataset_dengan_4_skor.csv"), index=False)
    detail_df.to_csv(os.path.join(OUTPUT_DIR, "D2_detail_komponen_skor.csv"), index=False)

    print(f"\n  Dataset setelah cleaning dan skor: {df_score.shape[0]} baris × {df_score.shape[1]} kolom")
    print("  [CSV] D1_dataset_dengan_4_skor.csv")
    print("  [CSV] D2_detail_komponen_skor.csv")

    return df, df_score, detail_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — METRIK DAN TRAINING HELPER
# ══════════════════════════════════════════════════════════════════════════════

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


def fit_catboost_once(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: Dict[str, Any],
) -> CatBoostClassifier:
    pool_train = Pool(X_train, y_train)
    pool_val = Pool(X_val, y_val)

    model = CatBoostClassifier(**params)
    model.fit(pool_train, eval_set=pool_val, plot=False)
    return model


def train_split_model(
    df_score: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=y,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=random_state,
        stratify=y_train,
    )

    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = False

    model = fit_catboost_once(X_tr, y_tr, X_val, y_val, params)

    pool_train_full = Pool(X_train, y_train)
    pool_test = Pool(X_test, y_test)

    y_train_pred = model.predict(pool_train_full)
    y_train_prob = model.predict_proba(pool_train_full)[:, 1]
    y_test_pred = model.predict(pool_test)
    y_test_prob = model.predict_proba(pool_test)[:, 1]

    train_metrics = compute_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_metrics(y_test, y_test_pred, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "best_iteration": model.get_best_iteration(),
        "tree_count": getattr(model, "tree_count_", None),
    }


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — AUDIT OVERFITTING
# ══════════════════════════════════════════════════════════════════════════════

def audit_overfitting(df_score: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 2 — AUDIT OVERFITTING TRAIN VS TEST")

    result = train_split_model(df_score, RANDOM_STATE)

    rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        train_val = result["train_metrics"][metric]
        test_val = result["test_metrics"][metric]
        gap = abs(train_val - test_val)

        rows.append({
            "metric": metric,
            "train": train_val,
            "test": test_val,
            "gap_abs": gap,
            "status": (
                "AMAN" if gap <= 0.05 else
                "WASPADA" if gap <= 0.10 else
                "INDIKASI OVERFITTING"
            ),
        })

    df_gap = pd.DataFrame(rows)
    df_gap.to_csv(os.path.join(OUTPUT_DIR, "O1_train_test_gap.csv"), index=False)

    print(df_gap.round(4).to_string(index=False))
    print("\n  Interpretasi cepat:")
    print("  - Gap <= 0.05 : relatif aman.")
    print("  - Gap 0.05–0.10 : waspada, perlu lihat K-Fold/robustness.")
    print("  - Gap > 0.10 : indikasi overfitting lebih kuat.")

    # Plot gap
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df_gap))
    w = 0.35
    ax.bar(x - w/2, df_gap["train"], width=w, label="Train", edgecolor="white")
    ax.bar(x + w/2, df_gap["test"], width=w, label="Test", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(df_gap["metric"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Train vs Test Gap — Model 4 Skor", fontweight="bold")
    ax.legend()

    for i, row in df_gap.iterrows():
        ax.text(i, max(row["train"], row["test"]) + 0.02, f"gap={row['gap_abs']:.3f}",
                ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "O1_train_test_gap.png")

    return df_gap


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — AUDIT DATA LEAKAGE
# ══════════════════════════════════════════════════════════════════════════════

def encode_series_for_tree(s: pd.Series) -> pd.Series:
    if str(s.dtype) in ("object", "string", "category"):
        return s.astype(str).fillna("__missing__").astype("category").cat.codes
    return pd.to_numeric(s, errors="coerce").fillna(-999)


def one_node_tree_audit(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    X_all = pd.DataFrame({
        c: encode_series_for_tree(df[c]) for c in features if c in df.columns
    })
    y = df["target"].copy()

    rows = []
    for col in X_all.columns:
        x = X_all[[col]]
        tree = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
        tree.fit(x, y)
        pred = tree.predict(x)

        acc = accuracy_score(y, pred)
        f1_tidak = f1_score(y, pred, pos_label=0, zero_division=0)

        try:
            prob = tree.predict_proba(x)[:, 1]
            auc = roc_auc_score(y, prob)
        except Exception:
            auc = np.nan

        rows.append({
            "feature": col,
            "one_node_accuracy": acc,
            "one_node_f1_tidak": f1_tidak,
            "one_node_roc_auc": auc,
            "n_unique": df[col].nunique(dropna=False),
        })

    out = pd.DataFrame(rows).sort_values(
        ["one_node_accuracy", "one_node_f1_tidak", "one_node_roc_auc"],
        ascending=False,
    ).reset_index(drop=True)

    return out


def correlation_mutual_info_audit(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    y = df["target"].copy()

    X_enc = pd.DataFrame({
        c: encode_series_for_tree(df[c]) for c in features if c in df.columns
    })

    # Spearman pakai pandas, tidak perlu scipy manual.
    rows = []
    try:
        mi = mutual_info_classif(X_enc, y, discrete_features="auto", random_state=RANDOM_STATE)
        mi_map = dict(zip(X_enc.columns, mi))
    except Exception:
        mi_map = {c: np.nan for c in X_enc.columns}

    for col in X_enc.columns:
        corr = X_enc[col].corr(y, method="spearman")
        rows.append({
            "feature": col,
            "spearman_abs": abs(corr) if pd.notna(corr) else np.nan,
            "spearman_signed": corr,
            "mutual_info": mi_map.get(col, np.nan),
            "n_unique": df[col].nunique(dropna=False),
        })

    return pd.DataFrame(rows).sort_values(
        ["spearman_abs", "mutual_info"],
        ascending=False,
    ).reset_index(drop=True)


def audit_leakage(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 3 — AUDIT DATA LEAKAGE 4 SKOR DAN KOMPONEN")

    raw_active_features = []
    for comps in SCORE_GROUPS.values():
        raw_active_features.extend(comps)

    raw_active_features = [c for c in raw_active_features if c in df_score.columns]
    audit_features = raw_active_features + SCORE_FEATURES

    sub("3.1 One-node Decision Tree Leakage Audit")
    df_tree = one_node_tree_audit(df_score, audit_features)
    df_tree["risk_level"] = np.select(
        [
            df_tree["one_node_accuracy"] >= 0.95,
            df_tree["one_node_accuracy"] >= 0.90,
            df_tree["one_node_accuracy"] >= 0.85,
        ],
        [
            "SANGAT TINGGI",
            "TINGGI",
            "SEDANG",
        ],
        default="RENDAH",
    )
    df_tree.to_csv(os.path.join(OUTPUT_DIR, "L1_one_node_tree_leakage_audit.csv"), index=False)
    print(df_tree.head(15).round(4).to_string(index=False))

    sub("3.2 Correlation dan Mutual Information Audit")
    df_corr = correlation_mutual_info_audit(df_score, audit_features)
    df_corr["risk_level"] = np.select(
        [
            df_corr["spearman_abs"] >= 0.90,
            df_corr["spearman_abs"] >= 0.75,
            df_corr["spearman_abs"] >= 0.60,
        ],
        [
            "SANGAT TINGGI",
            "TINGGI",
            "SEDANG",
        ],
        default="RENDAH",
    )
    df_corr.to_csv(os.path.join(OUTPUT_DIR, "L2_correlation_mutual_info_audit.csv"), index=False)
    print(df_corr.head(15).round(4).to_string(index=False))

    # Plot leakage score
    top_plot = df_tree.head(15).sort_values("one_node_accuracy")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top_plot["feature"], top_plot["one_node_accuracy"], edgecolor="white")
    ax.axvline(0.95, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Sangat tinggi >=0.95")
    ax.axvline(0.90, linestyle="--", linewidth=1.5, color=WARNA["oranye"], label="Tinggi >=0.90")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Accuracy Decision Tree 1 Node")
    ax.set_title("Audit Leakage — One-node Decision Tree", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "L1_one_node_tree_leakage_audit.png")

    return df_tree, df_corr


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — AUDIT DOMINASI SKOR DAN KOMPONEN
# ══════════════════════════════════════════════════════════════════════════════

def score_distribution_by_target(df_score: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for score in SCORE_FEATURES:
        for target_value, label in [(1, "layak"), (0, "tidak layak")]:
            s = df_score.loc[df_score["target"] == target_value, score]
            rows.append({
                "score_feature": score,
                "target": label,
                "n": len(s),
                "mean": s.mean(),
                "median": s.median(),
                "std": s.std(),
                "min": s.min(),
                "max": s.max(),
            })
    return pd.DataFrame(rows)


def component_dominance_audit(df_score: pd.DataFrame, detail_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for component, g in detail_df.groupby("component"):
        rule = SCORE_COMPONENT_RULES[component]
        group = rule["score_group"]

        comp_scores = g["component_score"].astype(float)
        max_score = float(rule["max"])

        # Merge target by row_position
        temp = g[["row_position", "component_score"]].copy()
        temp["target"] = df_score.iloc[temp["row_position"].values]["target"].values

        layak_mean = temp.loc[temp["target"] == 1, "component_score"].mean()
        tidak_mean = temp.loc[temp["target"] == 0, "component_score"].mean()

        rows.append({
            "score_group": group,
            "component": component,
            "component_max": max_score,
            "mean_component_score": comp_scores.mean(),
            "std_component_score": comp_scores.std(),
            "min_component_score": comp_scores.min(),
            "max_component_score": comp_scores.max(),
            "used_range_pct": (comp_scores.max() - comp_scores.min()) / max_score * 100 if max_score > 0 else 0,
            "mean_layak": layak_mean,
            "mean_tidak_layak": tidak_mean,
            "difference_tidak_minus_layak": tidak_mean - layak_mean,
            "n_unique_input": df_score[component].nunique(dropna=False) if component in df_score.columns else np.nan,
        })

    out = pd.DataFrame(rows).sort_values(
        ["score_group", "difference_tidak_minus_layak"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return out


def audit_dominasi_skor(df_score: pd.DataFrame, detail_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 4 — AUDIT DOMINASI SKOR KEMAMPUAN DASAR DAN KOMPONEN")

    # Feature importance model ulang pada split RS42
    split_result = train_split_model(df_score, RANDOM_STATE)
    model = split_result["model"]
    pool_test = Pool(split_result["X_test"], split_result["y_test"])

    fi = model.get_feature_importance(pool_test, type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "score_feature": SCORE_FEATURES,
        "score_display": [SCORE_DISPLAY_NAME[s] for s in SCORE_FEATURES],
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    total = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total * 100 if total > 0 else 0
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "D3_feature_importance_4_skor_diagnostik.csv"), index=False)

    print("\n  Feature importance 4 skor:")
    print(fi_df.round(4).to_string(index=False))

    # Distribusi skor per kelas
    dist_df = score_distribution_by_target(df_score)
    dist_df.to_csv(os.path.join(OUTPUT_DIR, "D4_distribusi_skor_per_target.csv"), index=False)

    print("\n  Distribusi skor per kelas:")
    print(dist_df.round(4).to_string(index=False))

    # Dominasi komponen
    comp_df = component_dominance_audit(df_score, detail_df)
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "D5_audit_dominasi_komponen_skor.csv"), index=False)

    print("\n  Top komponen berdasarkan selisih mean Tidak Layak - Layak:")
    print(comp_df.sort_values("difference_tidak_minus_layak", ascending=False).head(20).round(4).to_string(index=False))

    # Plot FI
    fig, ax = plt.subplots(figsize=(10, 5))
    plot = fi_df.sort_values("importance")
    ax.barh(plot["score_display"], plot["importance"], edgecolor="white")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance 4 Skor — Diagnostik", fontweight="bold")
    for y, v in enumerate(plot["importance"]):
        ax.text(v + max(plot["importance"].max(), 1e-6) * 0.01, y, f"{v:.4f}",
                va="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "D3_feature_importance_4_skor_diagnostik.png")

    # Plot box/distribusi skor per kelas
    for score in SCORE_FEATURES:
        fig, ax = plt.subplots(figsize=(8, 5))
        layak = df_score.loc[df_score["target"] == 1, score]
        tidak = df_score.loc[df_score["target"] == 0, score]
        ax.boxplot([layak, tidak], labels=["Layak", "Tidak Layak"])
        ax.set_ylabel("Skor 0–100")
        ax.set_title(f"Distribusi {SCORE_DISPLAY_NAME[score]} per Kelas", fontweight="bold")
        fig.tight_layout()
        save_fig(fig, f"D4_boxplot_{score}.png")

    return fi_df, dist_df, comp_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — K-FOLD DAN MULTI-RANDOM-STATE
# ══════════════════════════════════════════════════════════════════════════════

def audit_kfold(df_score: pd.DataFrame, n_splits: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 5 — K-FOLD VALIDATION")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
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

        model = fit_catboost_once(X_tr, y_tr, X_val, y_val, params)
        y_pred = model.predict(Pool(X_test, y_test))
        y_prob = model.predict_proba(Pool(X_test, y_test))[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_prob)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        rows.append({
            "fold": fold,
            **metrics,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "best_iteration": model.get_best_iteration(),
        })

        print(
            f"  Fold {fold}: "
            f"Acc={metrics['accuracy']:.4f} | "
            f"F1 Tidak={metrics['f1_tidak']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(OUTPUT_DIR, "K1_kfold_detail.csv"), index=False)

    agg_rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        agg_rows.append({
            "metric": metric,
            "mean": detail[metric].mean(),
            "std": detail[metric].std(),
            "min": detail[metric].min(),
            "max": detail[metric].max(),
        })

    agg = pd.DataFrame(agg_rows)
    agg.to_csv(os.path.join(OUTPUT_DIR, "K2_kfold_agregat.csv"), index=False)

    print("\n  Agregat K-Fold:")
    print(agg.round(4).to_string(index=False))

    return detail, agg


def audit_multi_random_state(df_score: pd.DataFrame, random_states: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 6 — ROBUSTNESS MULTI-RANDOM-STATE")

    rows = []
    for i, rs in enumerate(random_states, start=1):
        result = train_split_model(df_score, rs)
        test_m = result["test_metrics"]
        train_m = result["train_metrics"]
        cm = result["confusion"]

        row = {
            "random_state": rs,
            "accuracy": test_m["accuracy"],
            "f1_tidak": test_m["f1_tidak"],
            "roc_auc": test_m["roc_auc"],
            "precision_tidak": test_m["precision_tidak"],
            "recall_tidak": test_m["recall_tidak"],
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            **cm,
            "best_iteration": result["best_iteration"],
        }
        rows.append(row)

        print(
            f"  [{i:>3}/{len(random_states)}] RS={rs:<3} "
            f"Acc={row['accuracy']:.4f} | F1 Tidak={row['f1_tidak']:.4f} | "
            f"AUC={row['roc_auc']:.4f} | Gap F1={row['gap_f1_tidak']:.4f}"
        )

    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(OUTPUT_DIR, "R1_multi_random_state_detail.csv"), index=False)

    agg_rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak", "gap_accuracy", "gap_f1_tidak", "gap_roc_auc"]:
        agg_rows.append({
            "metric": metric,
            "mean": detail[metric].mean(),
            "std": detail[metric].std(),
            "min": detail[metric].min(),
            "max": detail[metric].max(),
        })

    agg = pd.DataFrame(agg_rows)
    agg.to_csv(os.path.join(OUTPUT_DIR, "R2_multi_random_state_agregat.csv"), index=False)

    print("\n  Agregat Multi-Random-State:")
    print(agg.round(4).to_string(index=False))

    # Plot trend
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(detail["random_state"], detail["accuracy"], marker="o", label="Accuracy")
    ax.plot(detail["random_state"], detail["f1_tidak"], marker="o", label="F1 Tidak Layak")
    ax.plot(detail["random_state"], detail["roc_auc"], marker="o", label="ROC-AUC")
    ax.axhline(0.85, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Target 0.85")
    ax.set_xlabel("Random State")
    ax.set_ylabel("Score")
    ax.set_title("Trend Metrik Multi-Random-State", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "R1_trend_multi_random_state.png")

    return detail, agg


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — LEARNING CURVE BERDASARKAN UKURAN DATA
# ══════════════════════════════════════════════════════════════════════════════

def audit_learning_curve_manual(df_score: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 7 — LEARNING CURVE MANUAL")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    train_fracs = [0.30, 0.45, 0.60, 0.75, 1.00]
    rows = []

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    for frac in train_fracs:
        if frac < 1.0:
            X_sub, _, y_sub, _ = train_test_split(
                X_train_full,
                y_train_full,
                train_size=frac,
                random_state=RANDOM_STATE,
                stratify=y_train_full,
            )
        else:
            X_sub, y_sub = X_train_full.copy(), y_train_full.copy()

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_sub,
            y_sub,
            test_size=VAL_SIZE_FROM_TRAIN,
            random_state=RANDOM_STATE,
            stratify=y_sub,
        )

        params = CB_PARAMS.copy()
        params["verbose"] = False
        model = fit_catboost_once(X_tr, y_tr, X_val, y_val, params)

        train_pred = model.predict(Pool(X_sub, y_sub))
        train_prob = model.predict_proba(Pool(X_sub, y_sub))[:, 1]
        test_pred = model.predict(Pool(X_test, y_test))
        test_prob = model.predict_proba(Pool(X_test, y_test))[:, 1]

        train_m = compute_metrics(y_sub, train_pred, train_prob)
        test_m = compute_metrics(y_test, test_pred, test_prob)

        rows.append({
            "train_fraction": frac,
            "n_train_used": len(X_sub),
            "train_accuracy": train_m["accuracy"],
            "train_f1_tidak": train_m["f1_tidak"],
            "train_roc_auc": train_m["roc_auc"],
            "test_accuracy": test_m["accuracy"],
            "test_f1_tidak": test_m["f1_tidak"],
            "test_roc_auc": test_m["roc_auc"],
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "best_iteration": model.get_best_iteration(),
        })

        print(
            f"  frac={frac:.2f} | n={len(X_sub):>3} | "
            f"Train F1 Tidak={train_m['f1_tidak']:.4f} | "
            f"Test F1 Tidak={test_m['f1_tidak']:.4f}"
        )

    df_curve = pd.DataFrame(rows)
    df_curve.to_csv(os.path.join(OUTPUT_DIR, "LC1_learning_curve_manual.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df_curve["n_train_used"], df_curve["train_f1_tidak"], marker="o", label="Train F1 Tidak")
    ax.plot(df_curve["n_train_used"], df_curve["test_f1_tidak"], marker="o", label="Test F1 Tidak")
    ax.axhline(0.85, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Target 0.85")
    ax.set_xlabel("Jumlah Data Training Digunakan")
    ax.set_ylabel("F1 Tidak Layak")
    ax.set_title("Learning Curve Manual — F1 Tidak Layak", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "LC1_learning_curve_f1_tidak.png")

    return df_curve


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 11 — PERMUTATION IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def audit_permutation_importance(df_score: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 8 — PERMUTATION IMPORTANCE")

    split = train_split_model(df_score, RANDOM_STATE)
    model = split["model"]
    X_test = split["X_test"]
    y_test = split["y_test"]

    # Wrapper sederhana agar sklearn permutation_importance bisa memanggil score.
    class CatBoostWrapper:
        def __init__(self, cb_model):
            self.cb_model = cb_model

        def predict(self, X):
            return self.cb_model.predict(Pool(X))

        def score(self, X, y):
            pred = self.predict(X)
            return f1_score(y, pred, pos_label=0, zero_division=0)

    wrapper = CatBoostWrapper(model)

    result = permutation_importance(
        wrapper,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring=None,
    )

    pi_df = pd.DataFrame({
        "score_feature": SCORE_FEATURES,
        "score_display": [SCORE_DISPLAY_NAME[s] for s in SCORE_FEATURES],
        "importance_mean_f1_tidak_drop": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean_f1_tidak_drop", ascending=False)

    pi_df.to_csv(os.path.join(OUTPUT_DIR, "P1_permutation_importance_f1_tidak.csv"), index=False)

    print(pi_df.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 5))
    plot = pi_df.sort_values("importance_mean_f1_tidak_drop")
    ax.barh(
        plot["score_display"],
        plot["importance_mean_f1_tidak_drop"],
        xerr=plot["importance_std"],
        edgecolor="white",
    )
    ax.set_xlabel("Rata-rata penurunan F1 Tidak Layak")
    ax.set_title("Permutation Importance — F1 Tidak Layak", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "P1_permutation_importance_f1_tidak.png")

    return pi_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 12 — RINGKASAN DIAGNOSTIK
# ══════════════════════════════════════════════════════════════════════════════

def write_summary(
    overfit_df: pd.DataFrame,
    leakage_tree_df: pd.DataFrame,
    leakage_corr_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    kfold_agg: pd.DataFrame,
    rs_agg: pd.DataFrame,
    learning_df: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 9 — RINGKASAN AKHIR DIAGNOSTIK")

    # Ambil angka penting
    test_f1_gap_row = overfit_df[overfit_df["metric"] == "f1_tidak"].iloc[0]
    top_leak = leakage_tree_df.iloc[0]
    top_fi = fi_df.iloc[0]
    f1_kfold = kfold_agg[kfold_agg["metric"] == "f1_tidak"].iloc[0]
    f1_rs = rs_agg[rs_agg["metric"] == "f1_tidak"].iloc[0]
    top_perm = perm_df.iloc[0]

    # Kriteria sederhana
    overfit_status = (
        "tidak kuat" if test_f1_gap_row["gap_abs"] <= 0.05 else
        "sedang/perlu cek" if test_f1_gap_row["gap_abs"] <= 0.10 else
        "kuat"
    )

    leakage_status = (
        "sangat tinggi" if top_leak["one_node_accuracy"] >= 0.95 else
        "tinggi" if top_leak["one_node_accuracy"] >= 0.90 else
        "sedang" if top_leak["one_node_accuracy"] >= 0.85 else
        "rendah"
    )

    dominance_status = (
        "sangat dominan" if top_fi["importance_pct"] >= 80 else
        "dominan" if top_fi["importance_pct"] >= 60 else
        "cukup tersebar"
    )

    lines = []
    lines.append("RINGKASAN DIAGNOSTIK MODEL 4 SKOR")
    lines.append("=" * 82)
    lines.append("")
    lines.append("A. OVERFITTING")
    lines.append("-" * 82)
    lines.append(f"Gap F1 Tidak Layak train-test : {test_f1_gap_row['gap_abs']:.4f}")
    lines.append(f"Status overfitting            : {overfit_status}")
    lines.append("Catatan: jika gap kecil tetapi performa test rendah, masalah utama bukan overfitting,")
    lines.append("melainkan keterbatasan informasi fitur/skor atau ketidakstabilan kelas minoritas.")
    lines.append("")
    lines.append("B. DATA LEAKAGE")
    lines.append("-" * 82)
    lines.append(f"Fitur/skor paling mencurigakan  : {top_leak['feature']}")
    lines.append(f"One-node accuracy tertinggi     : {top_leak['one_node_accuracy']:.4f}")
    lines.append(f"Status leakage                  : {leakage_status}")
    lines.append("Catatan: jika satu skor saja mampu memisahkan target terlalu tinggi, skor tersebut")
    lines.append("mungkin terlalu dekat dengan aturan pembentukan label.")
    lines.append("")
    lines.append("C. DOMINASI SKOR")
    lines.append("-" * 82)
    lines.append(f"Skor paling dominan             : {top_fi['score_feature']} ({top_fi['score_display']})")
    lines.append(f"Importance                      : {top_fi['importance']:.4f}")
    lines.append(f"Persentase importance           : {top_fi['importance_pct']:.2f}%")
    lines.append(f"Status dominasi                 : {dominance_status}")
    lines.append(f"Permutation importance tertinggi: {top_perm['score_feature']} ({top_perm['score_display']})")
    lines.append("")
    lines.append("D. K-FOLD")
    lines.append("-" * 82)
    lines.append(f"F1 Tidak Layak K-Fold           : {f1_kfold['mean']:.4f} ± {f1_kfold['std']:.4f}")
    lines.append("")
    lines.append("E. MULTI-RANDOM-STATE")
    lines.append("-" * 82)
    lines.append(f"F1 Tidak Layak multi-RS         : {f1_rs['mean']:.4f} ± {f1_rs['std']:.4f}")
    lines.append(f"Minimum F1 Tidak Layak          : {f1_rs['min']:.4f}")
    lines.append(f"Maksimum F1 Tidak Layak         : {f1_rs['max']:.4f}")
    lines.append("")
    lines.append("F. KESIMPULAN KRITIS")
    lines.append("-" * 82)

    if top_fi["importance_pct"] >= 80:
        lines.append("1. Model 4 skor masih sangat bergantung pada satu indikator utama.")
        lines.append("   Dalam hasil ini, dominasi skor kemampuan dasar perlu diperiksa serius.")
    else:
        lines.append("1. Kontribusi skor relatif lebih tersebar, tetapi tetap perlu dilihat detail komponen.")

    if f1_kfold["mean"] < 0.85:
        lines.append("2. F1 Tidak Layak K-Fold belum stabil melewati 0.85.")
        lines.append("   Model 4 skor lebih rapi secara interpretasi, tetapi performanya belum sekuat target utama.")
    else:
        lines.append("2. F1 Tidak Layak K-Fold sudah memenuhi target rata-rata 0.85.")

    if leakage_status in ["sangat tinggi", "tinggi"]:
        lines.append("3. Ada indikasi kuat bahwa satu skor/komponen terlalu dekat dengan target.")
        lines.append("   Perlu audit komponen penyusun skor tersebut sebelum model dijadikan final.")
    else:
        lines.append("3. Tidak ada indikasi leakage ekstrem dari audit satu-node, tetapi tetap perlu validasi domain.")

    lines.append("4. Jika tujuan utama adalah performa, model 16 fitur + 4 skor lama mungkin masih lebih kuat.")
    lines.append("5. Jika tujuan utama adalah interpretasi sesuai arahan pembimbing, model 4 skor lebih rapi,")
    lines.append("   tetapi bobot skor dan komponen dominan harus dipertanggungjawabkan.")
    lines.append("")
    lines.append("G. REKOMENDASI LANJUTAN")
    lines.append("-" * 82)
    lines.append("1. Periksa detail komponen skor_kemampuan_dasar di file D5_audit_dominasi_komponen_skor.csv.")
    lines.append("2. Cek apakah 'mampu beli baju 2x setahun' atau 'mampu menyekolahkan anak' terlalu dekat dengan target.")
    lines.append("3. Buat eksperimen alternatif:")
    lines.append("   A. 4 skor tanpa mampu beli baju 2x setahun")
    lines.append("   B. 4 skor tanpa mampu menyekolahkan anak")
    lines.append("   C. 4 skor dengan bobot kemampuan dasar dibuat lebih seimbang")
    lines.append("   D. 4 skor + fitur mentah terbatas yang aman, jika pembimbing mengizinkan.")
    lines.append("")

    summary = "\n".join(lines)

    print(summary)

    path = os.path.join(OUTPUT_DIR, "Z_RINGKASAN_DIAGNOSTIK_4SKOR.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"\n  [TXT] {path}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 13 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI PENGUJIAN DIAGNOSTIK LENGKAP MODEL 4 SKOR")

    df_raw, df_score, detail_df = load_and_prepare_data()

    # 1. Overfitting
    overfit_df = audit_overfitting(df_score)

    # 2. Leakage
    leakage_tree_df, leakage_corr_df = audit_leakage(df_score)

    # 3. Dominasi skor dan komponen
    fi_df, dist_df, comp_df = audit_dominasi_skor(df_score, detail_df)

    # 4. K-Fold
    kfold_detail, kfold_agg = audit_kfold(df_score, n_splits=5)

    # 5. Multi-random-state
    # Jumlah RS sengaja 30 agar masih masuk akal secara waktu. Kalau mau lebih berat,
    # ubah range(1, 101). Ya, komputer juga punya batas kesabaran.
    random_states = list(range(1, 31))
    rs_detail, rs_agg = audit_multi_random_state(df_score, random_states)

    # 6. Learning curve
    learning_df = audit_learning_curve_manual(df_score)

    # 7. Permutation importance
    perm_df = audit_permutation_importance(df_score)

    # 8. Ringkasan akhir
    write_summary(
        overfit_df=overfit_df,
        leakage_tree_df=leakage_tree_df,
        leakage_corr_df=leakage_corr_df,
        fi_df=fi_df,
        dist_df=dist_df,
        comp_df=comp_df,
        kfold_agg=kfold_agg,
        rs_agg=rs_agg,
        learning_df=learning_df,
        perm_df=perm_df,
    )

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File paling penting untuk dibaca:")
    print("  - Z_RINGKASAN_DIAGNOSTIK_4SKOR.txt")
    print("  - L1_one_node_tree_leakage_audit.csv")
    print("  - L2_correlation_mutual_info_audit.csv")
    print("  - D5_audit_dominasi_komponen_skor.csv")
    print("  - R2_multi_random_state_agregat.csv")
    print("  - O1_train_test_gap.csv")


if __name__ == "__main__":
    main()
