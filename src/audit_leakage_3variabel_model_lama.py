"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        audit_leakage_3variabel_model_lama.py                                ║
║  Audit Leakage + Cleaning + Tes Ulang 3 Variabel Terindikasi Leakage         ║
║  untuk Pipeline Model Lama: 16 Fitur Bersih + 4 Skor Komposit                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Fokus script:                                                               ║
║  1. Cleaning awal dataset: missing, duplikasi, kolom konstan.                ║
║  2. Membentuk ulang 4 skor komposit sesuai model lama.                       ║
║  3. Audit data leakage pada semua variabel administrasi.                     ║
║  4. Tes ulang 3 variabel yang pernah dicurigai leakage:                      ║
║       - gaji                                                                 ║
║       - atap                                                                 ║
║       - mampu beli baju 2x setahun                                           ║
║  5. Membandingkan beberapa model eksperimen:                                 ║
║       - BASE_MODEL_LAMA                                                      ║
║       - PLUS_GAJI                                                            ║
║       - PLUS_ATAP                                                            ║
║       - PLUS_BAJU                                                            ║
║       - PLUS_ATAP_BAJU                                                       ║
║       - PLUS_ALL_3                                                           ║
║  6. Menjalankan evaluasi hold-out, train-test gap, K-Fold, robustness,       ║
║     feature importance, single-feature audit, dan one-node leakage audit.    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan dari root project:                                                 ║
║      python src/audit_leakage_3variabel_model_lama.py                        ║
║                                                                            ║
║  Output:                                                                     ║
║      outputs/audit_leakage_3variabel_model_lama/                             ║
║                                                                            ║
║  Penting:                                                                    ║
║  - Script ini TIDAK menimpa model final.                                     ║
║  - Letakkan di folder src/.                                                  ║
║  - Pakai script ini SEBELUM mengubah training.py final.                      ║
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

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "audit_leakage_3variabel_model_lama")
MODEL_DIR = os.path.join(OUTPUT_DIR, "candidate_models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Target ───────────────────────────────────────────────────────────────────
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
N_SPLITS_KFOLD = 5

# Agar tidak terlalu menyiksa laptop. Kalau mau lebih lengkap, ubah ke range(1, 31)
# atau range(1, 101). Karena rupanya laptop juga punya batas kesabaran.
MULTI_RS = list(range(1, 16))


# ── Semua variabel administrasi awal ─────────────────────────────────────────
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


# ── 3 variabel yang diuji ulang karena pernah dicurigai leakage ──────────────
LEAKAGE_CANDIDATES = [
    "gaji",
    "atap",
    "mampu beli baju 2x setahun",
]


# ── Kolom konstan yang biasanya dibuang dari model lama ──────────────────────
EXPECTED_CONSTANT_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]


# ── 16 fitur mentah bersih pada model lama ───────────────────────────────────
OLD_RAW_16_FEATURES = [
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


# ── 4 skor komposit model lama ───────────────────────────────────────────────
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


# ── Fitur baseline lama = 16 fitur mentah + 4 skor ───────────────────────────
BASE_MODEL_LAMA_FEATURES = OLD_RAW_16_FEATURES + SCORE_FEATURES


# ── Varian eksperimen untuk tes ulang 3 leakage ──────────────────────────────
# Catatan:
# Atap diuji sebagai fitur mentah tambahan. Pada skor lama, atap TIDAK masuk skor.
# Gaji dan baju diuji untuk melihat apakah benar menaikkan performa secara mencurigakan.
MODEL_VARIANTS = {
    "BASE_MODEL_LAMA": BASE_MODEL_LAMA_FEATURES,
    "PLUS_GAJI": BASE_MODEL_LAMA_FEATURES + ["gaji"],
    "PLUS_ATAP": BASE_MODEL_LAMA_FEATURES + ["atap"],
    "PLUS_BAJU": BASE_MODEL_LAMA_FEATURES + ["mampu beli baju 2x setahun"],
    "PLUS_ATAP_BAJU": BASE_MODEL_LAMA_FEATURES + ["atap", "mampu beli baju 2x setahun"],
    "PLUS_ALL_3": BASE_MODEL_LAMA_FEATURES + ["gaji", "atap", "mampu beli baju 2x setahun"],
}


# ── Parameter CatBoost model lama ────────────────────────────────────────────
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


def encode_series_for_audit(s: pd.Series) -> pd.Series:
    if str(s.dtype) in ("object", "string", "category"):
        return s.astype(str).fillna("__missing__").astype("category").cat.codes
    return pd.to_numeric(s, errors="coerce").fillna(-999)


def get_cat_features(df: pd.DataFrame, feature_cols: List[str]) -> List[str]:
    cat_cols = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        if str(df[col].dtype) in ("object", "string", "category"):
            cat_cols.append(col)
    return cat_cols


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


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — SKOR MODEL LAMA
# ══════════════════════════════════════════════════════════════════════════════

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


def add_old_4_scores(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Membentuk 4 skor model lama.
    Skor ini TIDAK memasukkan gaji, atap, baju, gaji untuk makan, dan beasiswa.
    """
    df = df_input.copy()
    detail_rows = []

    score_rules = {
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
                "mampu berobat": {
                    "max": 2.0,
                    "mapping": {"tidak": 2.0, "iya": 0.0},
                },
                "mampu menyekolahkan anak": {
                    "max": 2.0,
                    "mapping": {"tidak": 2.0, "iya": 0.0},
                },
                "mampu beli makan yang bergizi": {
                    "max": 2.0,
                    "mapping": {"tidak": 2.0, "iya": 0.0},
                },
                "frekuensi makan per hari": {
                    "max": 2.0,
                    "mapping": {2: 2.0, 3: 0.0, "2": 2.0, "3": 0.0},
                },
                "konsumsi listrik": {
                    "max": 2.0,
                    "special": "listrik",
                },
            },
        },
        "skor_aset_kendaraan": {
            "max": 7.0,
            "components": {
                "punya mobil": {
                    "max": 2.0,
                    "mapping": {"tidak": 2.0, "iya": 0.0},
                },
                "punya motor": {
                    "max": 1.0,
                    "mapping": {"tidak": 1.0, "iya": 0.0},
                },
                "jumlah kenderaan": {
                    "max": 2.0,
                    "special": "jumlah_kendaraan",
                },
                "kegunaan kenderaan": {
                    "max": 2.0,
                    "mapping": {
                        "tidak punya kenderaan": 2.0,
                        "untuk bekerja": 1.0,
                        "untuk mobilitas": 0.0,
                    },
                },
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

    for score_name, cfg in score_rules.items():
        raw_scores = []
        for row_pos, (_, row) in enumerate(df.iterrows()):
            raw = 0.0
            for comp, rule in cfg["components"].items():
                value = row.get(comp)
                if rule.get("special") == "listrik":
                    val_score = skor_listrik(value)
                elif rule.get("special") == "jumlah_kendaraan":
                    val_score = skor_jumlah_kendaraan(value)
                else:
                    val_score = skor_nilai(value, rule["mapping"], default=0.0)

                raw += val_score
                detail_rows.append({
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "component": comp,
                    "input_value": value,
                    "component_score": val_score,
                    "component_max": rule["max"],
                })

            raw_scores.append(raw)

        df[f"{score_name}_raw"] = raw_scores
        df[f"{score_name}_max"] = cfg["max"]
        df[score_name] = [normalisasi_skor(v, cfg["max"]) for v in raw_scores]

    return df, pd.DataFrame(detail_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LOAD DATA DAN CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_and_score() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — LOAD DATA, CLEANING, DAN PEMBENTUKAN SKOR MODEL LAMA")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df_raw = pd.read_excel(data_path)
    print(f"  Ukuran awal: {df_raw.shape[0]} baris × {df_raw.shape[1]} kolom")

    missing_cols = [c for c in ADMIN_FEATURES + [TARGET_COL] if c not in df_raw.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing_cols))

    # Normalisasi teks
    for col in df_raw.select_dtypes(include=["object"]).columns:
        df_raw[col] = df_raw[col].apply(normalisasi_teks)

    # Missing value
    mv = df_raw.isna().sum()
    mv_df = mv[mv > 0].reset_index()
    if not mv_df.empty:
        mv_df.columns = ["kolom", "jumlah_missing"]
    else:
        mv_df = pd.DataFrame(columns=["kolom", "jumlah_missing"])
    mv_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

    # Duplikasi
    dup_count = int(df_raw.duplicated().sum())
    pd.DataFrame([{"jumlah_duplikasi": dup_count}]).to_csv(
        os.path.join(OUTPUT_DIR, "02_duplikasi.csv"),
        index=False,
    )

    # Kolom konstan
    constant_rows = []
    constant_cols = []
    for col in ADMIN_FEATURES:
        n_unique = df_raw[col].nunique(dropna=False)
        if n_unique <= 1:
            constant_cols.append(col)
            vals = df_raw[col].dropna().unique().tolist()
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, vals)),
                "status": "konstan",
            })

    pd.DataFrame(constant_rows).to_csv(
        os.path.join(OUTPUT_DIR, "03_kolom_konstan.csv"),
        index=False,
    )

    print(f"  Missing value total : {int(mv.sum())}")
    print(f"  Duplikasi baris     : {dup_count}")
    print(f"  Kolom konstan       : {constant_cols}")

    # Target
    df_raw["target"] = df_raw[TARGET_COL].map(LABEL_MAP)
    if df_raw["target"].isna().any():
        bad = df_raw.loc[df_raw["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Nilai target tidak sesuai LABEL_MAP: {bad}")

    # Bentuk skor lama
    df_score, detail_df = add_old_4_scores(df_raw)

    # Simpan dataset audit
    score_extra = []
    for score in SCORE_FEATURES:
        score_extra.extend([score, f"{score}_raw", f"{score}_max"])

    keep_cols = ADMIN_FEATURES + [TARGET_COL, "target"] + score_extra
    keep_cols = [c for c in keep_cols if c in df_score.columns]

    df_score[keep_cols].to_csv(
        os.path.join(OUTPUT_DIR, "04_dataset_dengan_skor_model_lama.csv"),
        index=False,
    )
    detail_df.to_csv(
        os.path.join(OUTPUT_DIR, "05_detail_komponen_skor_model_lama.csv"),
        index=False,
    )

    # Catatan overlap model lama
    overlap_rows = []
    for raw in OLD_RAW_16_FEATURES:
        appears_in_scores = []
        for score in SCORE_FEATURES:
            rows = detail_df[detail_df["score_feature"] == score]
            if raw in rows["component"].unique().tolist():
                appears_in_scores.append(score)

        overlap_rows.append({
            "raw_feature": raw,
            "used_as_raw_feature": True,
            "also_inside_score": ", ".join(appears_in_scores),
            "has_double_reading_risk": len(appears_in_scores) > 0,
        })

    pd.DataFrame(overlap_rows).to_csv(
        os.path.join(OUTPUT_DIR, "06_overlap_fitur_mentah_dan_skor_model_lama.csv"),
        index=False,
    )

    print("  [CSV] 04_dataset_dengan_skor_model_lama.csv")
    print("  [CSV] 05_detail_komponen_skor_model_lama.csv")
    print("  [CSV] 06_overlap_fitur_mentah_dan_skor_model_lama.csv")

    return df_raw, df_score, detail_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — LEAKAGE AUDIT STATISTIK
# ══════════════════════════════════════════════════════════════════════════════

def one_node_tree_audit(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    y = df["target"].copy()
    rows = []

    for col in features:
        if col not in df.columns:
            continue

        X_col = encode_series_for_audit(df[col]).to_frame(name=col)
        tree = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
        tree.fit(X_col, y)
        pred = tree.predict(X_col)

        try:
            prob = tree.predict_proba(X_col)[:, 1]
            auc = roc_auc_score(y, prob)
        except Exception:
            auc = np.nan

        rows.append({
            "feature": col,
            "category": (
                "leakage_candidate" if col in LEAKAGE_CANDIDATES else
                "old_raw_16" if col in OLD_RAW_16_FEATURES else
                "score_feature" if col in SCORE_FEATURES else
                "other_admin"
            ),
            "one_node_accuracy": accuracy_score(y, pred),
            "one_node_f1_tidak": f1_score(y, pred, pos_label=0, zero_division=0),
            "one_node_roc_auc": auc,
            "n_unique": df[col].nunique(dropna=False),
        })

    out = pd.DataFrame(rows).sort_values(
        ["one_node_accuracy", "one_node_f1_tidak", "one_node_roc_auc"],
        ascending=False,
    ).reset_index(drop=True)

    out["risk_level"] = np.select(
        [
            out["one_node_accuracy"] >= 0.95,
            out["one_node_accuracy"] >= 0.90,
            out["one_node_accuracy"] >= 0.85,
        ],
        ["SANGAT TINGGI", "TINGGI", "SEDANG"],
        default="RENDAH",
    )

    return out


def correlation_mutual_info_audit(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    y = df["target"].copy()
    X_enc = pd.DataFrame({
        col: encode_series_for_audit(df[col])
        for col in features
        if col in df.columns
    })

    try:
        mi = mutual_info_classif(X_enc, y, discrete_features="auto", random_state=RANDOM_STATE)
        mi_map = dict(zip(X_enc.columns, mi))
    except Exception:
        mi_map = {c: np.nan for c in X_enc.columns}

    rows = []
    for col in X_enc.columns:
        corr = X_enc[col].corr(y, method="spearman")
        rows.append({
            "feature": col,
            "category": (
                "leakage_candidate" if col in LEAKAGE_CANDIDATES else
                "old_raw_16" if col in OLD_RAW_16_FEATURES else
                "score_feature" if col in SCORE_FEATURES else
                "other_admin"
            ),
            "spearman_signed": corr,
            "spearman_abs": abs(corr) if pd.notna(corr) else np.nan,
            "mutual_info": mi_map.get(col, np.nan),
            "n_unique": df[col].nunique(dropna=False),
        })

    out = pd.DataFrame(rows).sort_values(
        ["spearman_abs", "mutual_info"],
        ascending=False,
    ).reset_index(drop=True)

    out["risk_level"] = np.select(
        [
            out["spearman_abs"] >= 0.90,
            out["spearman_abs"] >= 0.75,
            out["spearman_abs"] >= 0.60,
        ],
        ["SANGAT TINGGI", "TINGGI", "SEDANG"],
        default="RENDAH",
    )

    return out


def single_feature_catboost_audit(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    rows = []
    y = df["target"].copy()

    for i, col in enumerate(features, start=1):
        if col not in df.columns:
            continue

        X = df[[col]].copy()
        cat_features = get_cat_features(df, [col])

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

        params = CB_PARAMS.copy()
        params["depth"] = 2
        params["rsm"] = 1.0
        params["verbose"] = False

        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr, y_tr, cat_features=cat_features),
            eval_set=Pool(X_val, y_val, cat_features=cat_features),
            plot=False,
        )

        test_pool = Pool(X_test, y_test, cat_features=cat_features)
        y_pred = model.predict(test_pool)
        y_prob = model.predict_proba(test_pool)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_prob)

        rows.append({
            "feature": col,
            "category": (
                "leakage_candidate" if col in LEAKAGE_CANDIDATES else
                "old_raw_16" if col in OLD_RAW_16_FEATURES else
                "score_feature" if col in SCORE_FEATURES else
                "other_admin"
            ),
            "test_accuracy": metrics["accuracy"],
            "test_f1_tidak": metrics["f1_tidak"],
            "test_roc_auc": metrics["roc_auc"],
            "test_precision_tidak": metrics["precision_tidak"],
            "test_recall_tidak": metrics["recall_tidak"],
            "n_unique": df[col].nunique(dropna=False),
            "best_iteration": model.get_best_iteration(),
        })

        print(
            f"  [{i:>2}/{len(features)}] {col:<35} "
            f"Acc={metrics['accuracy']:.4f} | F1 Tidak={metrics['f1_tidak']:.4f} | AUC={metrics['roc_auc']:.4f}"
        )

    out = pd.DataFrame(rows).sort_values(
        ["test_accuracy", "test_f1_tidak", "test_roc_auc"],
        ascending=False,
    ).reset_index(drop=True)

    out["risk_level"] = np.select(
        [
            out["test_accuracy"] >= 0.95,
            out["test_accuracy"] >= 0.90,
            out["test_accuracy"] >= 0.85,
        ],
        ["SANGAT TINGGI", "TINGGI", "SEDANG"],
        default="RENDAH",
    )

    return out


def run_leakage_audits(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 2 — AUDIT DATA LEAKAGE DAN SINGLE-FEATURE")

    audit_features = ADMIN_FEATURES + SCORE_FEATURES
    audit_features = [c for c in audit_features if c in df_score.columns]

    sub("2.1 One-node Decision Tree Audit")
    one_node_df = one_node_tree_audit(df_score, audit_features)
    one_node_df.to_csv(os.path.join(OUTPUT_DIR, "07_leakage_one_node_tree.csv"), index=False)
    print(one_node_df.head(30).round(4).to_string(index=False))

    sub("2.2 Spearman Correlation dan Mutual Information")
    corr_df = correlation_mutual_info_audit(df_score, audit_features)
    corr_df.to_csv(os.path.join(OUTPUT_DIR, "08_leakage_correlation_mutual_info.csv"), index=False)
    print(corr_df.head(30).round(4).to_string(index=False))

    sub("2.3 Single-Feature CatBoost Audit")
    single_df = single_feature_catboost_audit(df_score, audit_features)
    single_df.to_csv(os.path.join(OUTPUT_DIR, "09_single_feature_catboost_audit.csv"), index=False)
    print(single_df.head(30).round(4).to_string(index=False))

    # Plot one-node
    top = one_node_df.head(25).sort_values("one_node_accuracy")
    fig, ax = plt.subplots(figsize=(11, 10))
    colors = [
        WARNA["tidak"] if c == "leakage_candidate" else
        WARNA["oranye"] if c == "score_feature" else
        WARNA["primer"]
        for c in top["category"]
    ]
    ax.barh(top["feature"], top["one_node_accuracy"], color=colors, edgecolor="white")
    ax.axvline(0.95, linestyle="--", color=WARNA["tidak"], label="Sangat tinggi >= 0.95")
    ax.axvline(0.90, linestyle="--", color=WARNA["oranye"], label="Tinggi >= 0.90")
    ax.axvline(0.85, linestyle="--", color=WARNA["abu"], label="Sedang >= 0.85")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Accuracy Decision Tree 1 Node")
    ax.set_title("Leakage Audit — One-node Decision Tree", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "07_leakage_one_node_tree.png")

    # Plot single-feature
    top = single_df.head(25).sort_values("test_accuracy")
    fig, ax = plt.subplots(figsize=(11, 10))
    colors = [
        WARNA["tidak"] if c == "leakage_candidate" else
        WARNA["oranye"] if c == "score_feature" else
        WARNA["primer"]
        for c in top["category"]
    ]
    ax.barh(top["feature"], top["test_accuracy"], color=colors, edgecolor="white")
    ax.axvline(0.95, linestyle="--", color=WARNA["tidak"], label="Sangat tinggi >= 0.95")
    ax.axvline(0.90, linestyle="--", color=WARNA["oranye"], label="Tinggi >= 0.90")
    ax.axvline(0.85, linestyle="--", color=WARNA["abu"], label="Sedang >= 0.85")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Accuracy Single-Feature CatBoost")
    ax.set_title("Single-Feature CatBoost Audit", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "09_single_feature_catboost_audit.png")

    return one_node_df, corr_df, single_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — TRAINING DAN EVALUASI VARIAN MODEL
# ══════════════════════════════════════════════════════════════════════════════

def train_one_variant(
    df: pd.DataFrame,
    variant_name: str,
    feature_cols: List[str],
    random_state: int = RANDOM_STATE,
    verbose: bool = False,
) -> Dict[str, Any]:
    feature_cols = [c for c in feature_cols if c in df.columns]
    cat_features = get_cat_features(df, feature_cols)

    X = df[feature_cols].copy()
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
    params["verbose"] = 50 if verbose else False

    model = CatBoostClassifier(**params)
    model.fit(
        Pool(X_tr, y_tr, cat_features=cat_features),
        eval_set=Pool(X_val, y_val, cat_features=cat_features),
        plot=False,
    )

    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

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
        "variant": variant_name,
        "feature": feature_cols,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)

    return {
        "variant": variant_name,
        "feature_cols": feature_cols,
        "cat_features": cat_features,
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_metrics": train_m,
        "test_metrics": test_m,
        "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "best_iteration": model.get_best_iteration(),
        "tree_count": getattr(model, "tree_count_", None),
        "feature_importance": fi_df,
    }


def evaluate_variants_holdout(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    sep("BAGIAN 3 — HOLD-OUT EVALUATION: MODEL LAMA VS 3 VARIABEL LEAKAGE")

    summary_rows = []
    all_fi = []
    result_map = {}

    for variant_name, features in MODEL_VARIANTS.items():
        print(f"\n  Training varian: {variant_name}")
        result = train_one_variant(df_score, variant_name, features, RANDOM_STATE, verbose=False)
        result_map[variant_name] = result

        test_m = result["test_metrics"]
        train_m = result["train_metrics"]
        cm = result["confusion"]

        row = {
            "variant": variant_name,
            "n_features": len(result["feature_cols"]),
            "features": ", ".join(result["feature_cols"]),
            **{f"test_{k}": v for k, v in test_m.items()},
            **{f"train_{k}": v for k, v in train_m.items()},
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            "TN": cm["TN"],
            "FP": cm["FP"],
            "FN": cm["FN"],
            "TP": cm["TP"],
            "best_iteration": result["best_iteration"],
            "top_feature": result["feature_importance"].iloc[0]["feature"],
            "top_feature_importance_pct": result["feature_importance"].iloc[0]["importance_pct"],
        }
        summary_rows.append(row)
        all_fi.append(result["feature_importance"])

        print(
            f"    Acc={test_m['accuracy']:.4f} | "
            f"F1 Tidak={test_m['f1_tidak']:.4f} | "
            f"AUC={test_m['roc_auc']:.4f} | "
            f"Gap F1={row['gap_f1_tidak']:.4f} | "
            f"Top={row['top_feature']} ({row['top_feature_importance_pct']:.2f}%)"
        )

        # Simpan report tiap varian
        test_pool = Pool(result["X_test"], result["y_test"], cat_features=result["cat_features"])
        y_pred = result["model"].predict(test_pool)
        report = classification_report(
            result["y_test"],
            y_pred,
            target_names=["Tidak Layak", "Layak"],
            digits=4,
            zero_division=0,
        )
        with open(os.path.join(OUTPUT_DIR, f"report_{variant_name}.txt"), "w", encoding="utf-8") as f:
            f.write(report)

        # Save model candidate
        model_path = os.path.join(MODEL_DIR, f"{variant_name}.cbm")
        result["model"].save_model(model_path)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "10_holdout_comparison_variants.csv"), index=False)

    fi_df = pd.concat(all_fi, ignore_index=True)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "11_feature_importance_all_variants.csv"), index=False)

    # Delta vs baseline
    base = summary_df[summary_df["variant"] == "BASE_MODEL_LAMA"].iloc[0]
    delta_rows = []
    for _, row in summary_df.iterrows():
        delta_rows.append({
            "variant": row["variant"],
            "delta_accuracy_vs_base": row["test_accuracy"] - base["test_accuracy"],
            "delta_f1_tidak_vs_base": row["test_f1_tidak"] - base["test_f1_tidak"],
            "delta_roc_auc_vs_base": row["test_roc_auc"] - base["test_roc_auc"],
            "delta_recall_tidak_vs_base": row["test_recall_tidak"] - base["test_recall_tidak"],
            "delta_precision_tidak_vs_base": row["test_precision_tidak"] - base["test_precision_tidak"],
            "top_feature": row["top_feature"],
            "top_feature_importance_pct": row["top_feature_importance_pct"],
        })
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(os.path.join(OUTPUT_DIR, "12_delta_vs_base_model_lama.csv"), index=False)

    # Plot comparison
    plot_df = summary_df.copy()
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(plot_df))
    w = 0.25
    ax.bar(x - w, plot_df["test_accuracy"], width=w, label="Accuracy", edgecolor="white")
    ax.bar(x, plot_df["test_f1_tidak"], width=w, label="F1 Tidak Layak", edgecolor="white")
    ax.bar(x + w, plot_df["test_roc_auc"], width=w, label="ROC-AUC", edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["variant"], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Perbandingan Hold-out Model Lama vs Kandidat Leakage", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "10_holdout_comparison_variants.png")

    # Plot top FI for each variant
    for variant_name in MODEL_VARIANTS.keys():
        data = fi_df[fi_df["variant"] == variant_name].head(15).sort_values("importance")
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(data["feature"], data["importance"], edgecolor="white")
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Feature Importance — {variant_name}", fontweight="bold")
        max_v = max(data["importance"].max(), 1e-6)
        for y, v in enumerate(data["importance"]):
            ax.text(v + max_v * 0.01, y, f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
        fig.tight_layout()
        save_fig(fig, f"FI_{variant_name}.png")

    return summary_df, fi_df, result_map


def run_kfold_for_variant(df_score: pd.DataFrame, variant_name: str, features: List[str]) -> Dict[str, Any]:
    feature_cols = [c for c in features if c in df_score.columns]
    cat_features = get_cat_features(df_score, feature_cols)

    X = df_score[feature_cols].copy()
    y = df_score["target"].copy()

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

        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr, y_tr, cat_features=cat_features),
            eval_set=Pool(X_val, y_val, cat_features=cat_features),
            plot=False,
        )

        test_pool = Pool(X_test, y_test, cat_features=cat_features)
        y_pred = model.predict(test_pool)
        y_prob = model.predict_proba(test_pool)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)

        rows.append({
            "variant": variant_name,
            "fold": fold,
            **metrics,
            "best_iteration": model.get_best_iteration(),
        })

    detail_df = pd.DataFrame(rows)
    agg = {
        "variant": variant_name,
    }
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        agg[f"{metric}_mean"] = detail_df[metric].mean()
        agg[f"{metric}_std"] = detail_df[metric].std()
        agg[f"{metric}_min"] = detail_df[metric].min()
        agg[f"{metric}_max"] = detail_df[metric].max()

    return {"detail": detail_df, "agg": agg}


def run_kfold_all_variants(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 4 — K-FOLD VALIDATION SEMUA VARIAN")

    details = []
    aggs = []

    for variant_name, features in MODEL_VARIANTS.items():
        print(f"  K-Fold: {variant_name}")
        res = run_kfold_for_variant(df_score, variant_name, features)
        details.append(res["detail"])
        aggs.append(res["agg"])
        print(
            f"    F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± {res['agg']['f1_tidak_std']:.4f} | "
            f"AUC={res['agg']['roc_auc_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "13_kfold_detail_all_variants.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "14_kfold_summary_all_variants.csv"), index=False)

    return detail_df, agg_df


def run_multi_rs_for_variant(df_score: pd.DataFrame, variant_name: str, features: List[str]) -> Dict[str, Any]:
    rows = []

    for rs in MULTI_RS:
        result = train_one_variant(df_score, variant_name, features, random_state=rs, verbose=False)
        test_m = result["test_metrics"]
        train_m = result["train_metrics"]
        rows.append({
            "variant": variant_name,
            "random_state": rs,
            **test_m,
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            **result["confusion"],
            "top_feature": result["feature_importance"].iloc[0]["feature"],
            "top_feature_importance_pct": result["feature_importance"].iloc[0]["importance_pct"],
        })

    detail_df = pd.DataFrame(rows)
    agg = {"variant": variant_name}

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
        agg[f"{metric}_mean"] = detail_df[metric].mean()
        agg[f"{metric}_std"] = detail_df[metric].std()
        agg[f"{metric}_min"] = detail_df[metric].min()
        agg[f"{metric}_max"] = detail_df[metric].max()

    return {"detail": detail_df, "agg": agg}


def run_multi_rs_all_variants(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 5 — MULTI-RANDOM-STATE SEMUA VARIAN")

    details = []
    aggs = []

    for variant_name, features in MODEL_VARIANTS.items():
        print(f"  Multi-RS: {variant_name}")
        res = run_multi_rs_for_variant(df_score, variant_name, features)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"    F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± {res['agg']['f1_tidak_std']:.4f} | "
            f"AUC={res['agg']['roc_auc_mean']:.4f} | "
            f"Gap F1={res['agg']['gap_f1_tidak_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "15_multi_rs_detail_all_variants.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "16_multi_rs_summary_all_variants.csv"), index=False)

    # Plot F1 mean
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(agg_df["variant"], agg_df["f1_tidak_mean"], yerr=agg_df["f1_tidak_std"], edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean F1 Tidak Layak")
    ax.set_title("Multi-RS Mean F1 Tidak Layak per Varian", fontweight="bold")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "16_multi_rs_f1_mean_variants.png")

    return detail_df, agg_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — ANALISIS 3 VARIABEL LEAKAGE CANDIDATE
# ══════════════════════════════════════════════════════════════════════════════

def build_candidate_decision_table(
    one_node_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    single_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    fi_df: pd.DataFrame,
) -> pd.DataFrame:
    base_holdout = holdout_df[holdout_df["variant"] == "BASE_MODEL_LAMA"].iloc[0]
    base_kfold = kfold_df[kfold_df["variant"] == "BASE_MODEL_LAMA"].iloc[0]
    base_rs = rs_df[rs_df["variant"] == "BASE_MODEL_LAMA"].iloc[0]

    candidate_variant_map = {
        "gaji": "PLUS_GAJI",
        "atap": "PLUS_ATAP",
        "mampu beli baju 2x setahun": "PLUS_BAJU",
    }

    rows = []

    for cand, variant in candidate_variant_map.items():
        one = one_node_df[one_node_df["feature"] == cand]
        cor = corr_df[corr_df["feature"] == cand]
        sing = single_df[single_df["feature"] == cand]
        hold = holdout_df[holdout_df["variant"] == variant]
        kfo = kfold_df[kfold_df["variant"] == variant]
        mrs = rs_df[rs_df["variant"] == variant]
        fi_variant = fi_df[(fi_df["variant"] == variant) & (fi_df["feature"] == cand)]

        one_acc = float(one.iloc[0]["one_node_accuracy"]) if not one.empty else np.nan
        one_risk = one.iloc[0]["risk_level"] if not one.empty else "-"
        spearman = float(cor.iloc[0]["spearman_abs"]) if not cor.empty else np.nan
        corr_risk = cor.iloc[0]["risk_level"] if not cor.empty else "-"
        single_acc = float(sing.iloc[0]["test_accuracy"]) if not sing.empty else np.nan
        single_f1 = float(sing.iloc[0]["test_f1_tidak"]) if not sing.empty else np.nan
        single_risk = sing.iloc[0]["risk_level"] if not sing.empty else "-"

        if not hold.empty:
            h = hold.iloc[0]
            delta_f1 = h["test_f1_tidak"] - base_holdout["test_f1_tidak"]
            delta_acc = h["test_accuracy"] - base_holdout["test_accuracy"]
            delta_auc = h["test_roc_auc"] - base_holdout["test_roc_auc"]
            gap_f1 = h["gap_f1_tidak"]
        else:
            delta_f1 = delta_acc = delta_auc = gap_f1 = np.nan

        if not kfo.empty:
            k = kfo.iloc[0]
            delta_kfold_f1 = k["f1_tidak_mean"] - base_kfold["f1_tidak_mean"]
        else:
            delta_kfold_f1 = np.nan

        if not mrs.empty:
            r = mrs.iloc[0]
            delta_rs_f1 = r["f1_tidak_mean"] - base_rs["f1_tidak_mean"]
            rs_f1_mean = r["f1_tidak_mean"]
            rs_f1_std = r["f1_tidak_std"]
        else:
            delta_rs_f1 = rs_f1_mean = rs_f1_std = np.nan

        cand_importance_pct = float(fi_variant.iloc[0]["importance_pct"]) if not fi_variant.empty else 0.0
        cand_rank = int(fi_variant.iloc[0]["rank"]) if not fi_variant.empty else -1

        # Keputusan heuristik
        red_flags = []
        if one_acc >= 0.95:
            red_flags.append("one-node sangat tinggi")
        elif one_acc >= 0.90:
            red_flags.append("one-node tinggi")

        if single_acc >= 0.95:
            red_flags.append("single-feature sangat tinggi")
        elif single_acc >= 0.90:
            red_flags.append("single-feature tinggi")

        if delta_f1 > 0.03 and cand_importance_pct >= 20:
            red_flags.append("kenaikan F1 + importance kandidat tinggi")

        if delta_rs_f1 > 0.03 and cand_importance_pct >= 20:
            red_flags.append("kenaikan robustness + importance kandidat tinggi")

        if gap_f1 > 0.10:
            red_flags.append("gap F1 besar")

        if cand == "gaji":
            recommendation = "TETAP BUANG"
            reason = "Gaji terlalu dekat dengan target dan lazim menjadi proxy kelayakan ekonomi."
        elif red_flags:
            recommendation = "JANGAN MASUK FINAL, BOLEH SEBAGAI EKSPERIMEN PEMBANDING"
            reason = "; ".join(red_flags)
        else:
            recommendation = "BOLEH DIPERTIMBANGKAN SEBAGAI KANDIDAT"
            reason = "Tidak menunjukkan red flag ekstrem pada audit otomatis."

        rows.append({
            "candidate": cand,
            "variant_tested": variant,
            "one_node_accuracy": one_acc,
            "one_node_risk": one_risk,
            "spearman_abs": spearman,
            "correlation_risk": corr_risk,
            "single_feature_accuracy": single_acc,
            "single_feature_f1_tidak": single_f1,
            "single_feature_risk": single_risk,
            "delta_holdout_accuracy_vs_base": delta_acc,
            "delta_holdout_f1_tidak_vs_base": delta_f1,
            "delta_holdout_roc_auc_vs_base": delta_auc,
            "delta_kfold_f1_tidak_vs_base": delta_kfold_f1,
            "multi_rs_f1_tidak_mean": rs_f1_mean,
            "multi_rs_f1_tidak_std": rs_f1_std,
            "delta_multi_rs_f1_tidak_vs_base": delta_rs_f1,
            "candidate_importance_pct_in_variant": cand_importance_pct,
            "candidate_importance_rank_in_variant": cand_rank,
            "gap_f1_tidak_variant": gap_f1,
            "recommendation": recommendation,
            "reason": reason,
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════

def write_final_summary(
    one_node_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    single_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    candidate_decision_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 6 — RINGKASAN AKHIR AUDIT 3 VARIABEL LEAKAGE")

    base = holdout_df[holdout_df["variant"] == "BASE_MODEL_LAMA"].iloc[0]
    best_holdout = holdout_df.sort_values("test_f1_tidak", ascending=False).iloc[0]
    best_rs = rs_df.sort_values("f1_tidak_mean", ascending=False).iloc[0]

    top_one = one_node_df.iloc[0]
    top_single = single_df.iloc[0]

    lines = []
    lines.append("RINGKASAN AKHIR — AUDIT 3 VARIABEL LEAKAGE UNTUK MODEL LAMA")
    lines.append("=" * 90)
    lines.append("")
    lines.append("A. POSISI SCRIPT")
    lines.append("-" * 90)
    lines.append("Script ini adalah script AUDIT/EXPERIMENT, bukan training final.")
    lines.append("Letakkan di folder src/ dan jalankan sebelum mengubah training.py final.")
    lines.append("Hasilnya dipakai untuk memutuskan apakah atap/baju/gaji layak dimasukkan.")
    lines.append("")
    lines.append("B. BASELINE MODEL LAMA")
    lines.append("-" * 90)
    lines.append("BASE_MODEL_LAMA = 16 fitur mentah bersih + 4 skor komposit.")
    lines.append(f"Accuracy test       : {base['test_accuracy']:.4f}")
    lines.append(f"F1 Tidak Layak test : {base['test_f1_tidak']:.4f}")
    lines.append(f"ROC-AUC test        : {base['test_roc_auc']:.4f}")
    lines.append(f"Top feature         : {base['top_feature']} ({base['top_feature_importance_pct']:.2f}%)")
    lines.append("")
    lines.append("C. AUDIT LEAKAGE STATISTIK")
    lines.append("-" * 90)
    lines.append(f"One-node tertinggi       : {top_one['feature']} ({top_one['one_node_accuracy']:.4f}, {top_one['risk_level']})")
    lines.append(f"Single-feature tertinggi : {top_single['feature']} ({top_single['test_accuracy']:.4f}, {top_single['risk_level']})")
    lines.append("")
    lines.append("D. HASIL TERBAIK SEMENTARA")
    lines.append("-" * 90)
    lines.append(f"Hold-out F1 tertinggi : {best_holdout['variant']} = {best_holdout['test_f1_tidak']:.4f}")
    lines.append(f"Multi-RS F1 tertinggi : {best_rs['variant']} = {best_rs['f1_tidak_mean']:.4f} ± {best_rs['f1_tidak_std']:.4f}")
    lines.append("")
    lines.append("E. KEPUTUSAN 3 VARIABEL")
    lines.append("-" * 90)

    for _, row in candidate_decision_df.iterrows():
        lines.append(f"{row['candidate']}:")
        lines.append(f"  Rekomendasi : {row['recommendation']}")
        lines.append(f"  Alasan      : {row['reason']}")
        lines.append(f"  One-node acc: {row['one_node_accuracy']:.4f}")
        lines.append(f"  Single acc  : {row['single_feature_accuracy']:.4f}")
        lines.append(f"  Delta F1 holdout vs base : {row['delta_holdout_f1_tidak_vs_base']:.4f}")
        lines.append(f"  Delta F1 Multi-RS vs base: {row['delta_multi_rs_f1_tidak_vs_base']:.4f}")
        lines.append(f"  Importance kandidat     : {row['candidate_importance_pct_in_variant']:.2f}%")
        lines.append("")

    lines.append("F. CATATAN METODOLOGIS")
    lines.append("-" * 90)
    lines.append("1. Jika sebuah variabel menaikkan performa terlalu besar dan menjadi fitur dominan,")
    lines.append("   variabel tersebut perlu dicurigai sebagai leakage/target-proxy kuat.")
    lines.append("2. Gaji tetap harus dianggap paling berisiko karena secara domain terlalu dekat")
    lines.append("   dengan kelayakan ekonomi.")
    lines.append("3. Atap boleh diuji sebagai kandidat jika hasil audit tidak menunjukkan red flag")
    lines.append("   ekstrem, tetapi jangan digabung ganda dengan skor hunian yang juga berisi atap.")
    lines.append("4. Model lama 16 fitur + 4 skor punya masalah overlap/double-reading. File")
    lines.append("   06_overlap_fitur_mentah_dan_skor_model_lama.csv menunjukkan fitur mana saja")
    lines.append("   yang dibaca sebagai fitur mentah sekaligus sebagai komponen skor.")
    lines.append("")
    lines.append("G. FILE OUTPUT PENTING")
    lines.append("-" * 90)
    lines.append("- 03_kolom_konstan.csv")
    lines.append("- 06_overlap_fitur_mentah_dan_skor_model_lama.csv")
    lines.append("- 07_leakage_one_node_tree.csv")
    lines.append("- 08_leakage_correlation_mutual_info.csv")
    lines.append("- 09_single_feature_catboost_audit.csv")
    lines.append("- 10_holdout_comparison_variants.csv")
    lines.append("- 12_delta_vs_base_model_lama.csv")
    lines.append("- 14_kfold_summary_all_variants.csv")
    lines.append("- 16_multi_rs_summary_all_variants.csv")
    lines.append("- 17_keputusan_3_variabel_leakage.csv")
    lines.append("")

    summary = "\n".join(lines)
    print(summary)

    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_AUDIT_3_VARIABEL_LEAKAGE.txt"), "w", encoding="utf-8") as f:
        f.write(summary)


def save_metadata(
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    candidate_decision_df: pd.DataFrame,
) -> None:
    meta = {
        "script": "audit_leakage_3variabel_model_lama.py",
        "purpose": "Audit leakage + tes ulang 3 variabel pada pipeline model lama.",
        "base_model_features": BASE_MODEL_LAMA_FEATURES,
        "leakage_candidates": LEAKAGE_CANDIDATES,
        "model_variants": MODEL_VARIANTS,
        "cb_params": CB_PARAMS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "multi_rs": MULTI_RS,
        "holdout_summary": holdout_df.to_dict(orient="records"),
        "kfold_summary": kfold_df.to_dict(orient="records"),
        "multi_rs_summary": rs_df.to_dict(orient="records"),
        "candidate_decision": candidate_decision_df.to_dict(orient="records"),
        "note": "Script ini tidak menimpa model final.",
    }

    with open(os.path.join(OUTPUT_DIR, "metadata_audit_3_variabel_leakage.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4, default=str)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI AUDIT LEAKAGE 3 VARIABEL — MODEL LAMA")

    df_raw, df_score, detail_df = load_clean_and_score()

    one_node_df, corr_df, single_df = run_leakage_audits(df_score)

    holdout_df, fi_df, result_map = evaluate_variants_holdout(df_score)

    kfold_detail_df, kfold_summary_df = run_kfold_all_variants(df_score)

    rs_detail_df, rs_summary_df = run_multi_rs_all_variants(df_score)

    candidate_decision_df = build_candidate_decision_table(
        one_node_df=one_node_df,
        corr_df=corr_df,
        single_df=single_df,
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=rs_summary_df,
        fi_df=fi_df,
    )

    candidate_decision_df.to_csv(
        os.path.join(OUTPUT_DIR, "17_keputusan_3_variabel_leakage.csv"),
        index=False,
    )

    save_metadata(
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=rs_summary_df,
        candidate_decision_df=candidate_decision_df,
    )

    write_final_summary(
        one_node_df=one_node_df,
        corr_df=corr_df,
        single_df=single_df,
        holdout_df=holdout_df,
        delta_df=pd.read_csv(os.path.join(OUTPUT_DIR, "12_delta_vs_base_model_lama.csv")),
        kfold_df=kfold_summary_df,
        rs_df=rs_summary_df,
        candidate_decision_df=candidate_decision_df,
    )

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Model kandidat: {MODEL_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File pertama yang harus kamu baca:")
    print("  - Z_RINGKASAN_AUDIT_3_VARIABEL_LEAKAGE.txt")
    print("  - 17_keputusan_3_variabel_leakage.csv")
    print("  - 10_holdout_comparison_variants.csv")
    print("  - 14_kfold_summary_all_variants.csv")
    print("  - 16_multi_rs_summary_all_variants.csv")
    print("  - 06_overlap_fitur_mentah_dan_skor_model_lama.csv")


if __name__ == "__main__":
    main()
