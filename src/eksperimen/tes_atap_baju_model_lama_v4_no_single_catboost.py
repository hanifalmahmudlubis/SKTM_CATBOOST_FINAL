"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          tes_atap_baju_model_lama_v4_no_single_catboost.py                                         ║
║  Tes Ulang Kandidat Variabel: atap dan mampu beli baju 2x setahun            ║
║  terhadap Pipeline Model Lama: 16 Fitur Bersih + 4 Skor Komposit             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Tujuan:                                                                     ║
║  1. Cleaning dataset: missing, duplikasi, kolom konstan.                     ║
║  2. Membentuk skor model lama.                                               ║
║  3. Menguji apakah "atap" layak dimasukkan kembali sebagai fitur.            ║
║  4. Menguji apakah "mampu beli baju 2x setahun" layak dimasukkan kembali.   ║
║  5. Membandingkan:                                                           ║
║       - BASE_MODEL_LAMA                                                      ║
║       - PLUS_ATAP                                                            ║
║       - PLUS_BAJU                                                            ║
║       - PLUS_ATAP_DAN_BAJU                                                   ║
║  6. Audit leakage khusus kandidat:                                           ║
║       - crosstab target                                                      ║
║       - one-node decision tree                                               ║
║       - single-feature CatBoost                                              ║
║       - hold-out evaluation                                                  ║
║       - K-Fold validation                                                    ║
║       - multi-random-state robustness                                        ║
║       - feature importance                                                   ║
║       - permutation importance                                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan dari root project:                                                 ║
║      python src/tes_atap_baju_model_lama_v4_no_single_catboost.py                                  ║
║                                                                            ║
║  Output:                                                                     ║
║      outputs/tes_atap_baju_model_lama/                                       ║
║                                                                            ║
║  Catatan penting:                                                            ║
║  - Script ini TIDAK menimpa model final. Versi v4 meng-encode kategori secara manual dan single-feature audit tidak memakai CatBoost agar tidak error fitur konstan.                                     ║
║  - Script ini hanya untuk eksperimen/audit.                                  ║
║  - Kalau hasil PLUS_ATAP bagus dan aman, baru buat/update training final.    ║
║  - Gaji tetap tidak diuji sebagai fitur final karena risiko leakage tinggi.  ║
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

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "tes_atap_baju_model_lama")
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

# Supaya tidak terlalu berat. Kalau ingin lebih kuat untuk skripsi, ubah ke range(1, 31)
# atau range(1, 101). Tetapi jangan menangis kalau laptop mendadak filosofis.
MULTI_RS = list(range(1, 21))

# Rekomendasi metodologis: hapus duplikasi sebelum split.
# Kalau ingin membandingkan persis dengan hasil lama yang belum drop duplicate, ubah False.
DROP_DUPLICATES = True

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

# Dua kandidat yang ingin diuji.
CANDIDATE_FEATURES = [
    "atap",
    "mampu beli baju 2x setahun",
]

# Kolom yang tetap dibuang.
REMOVED_FEATURES = [
    "gaji",  # leakage kuat
    "gaji untuk makan",  # konstan
    "anggota keluarga penerima beasiswa",  # konstan
]

# Model lama 16 fitur mentah bersih.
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

SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

BASE_MODEL_FEATURES = OLD_RAW_16_FEATURES + SCORE_FEATURES

MODEL_VARIANTS = {
    "BASE_MODEL_LAMA": BASE_MODEL_FEATURES,
    "PLUS_ATAP": BASE_MODEL_FEATURES + ["atap"],
    "PLUS_BAJU": BASE_MODEL_FEATURES + ["mampu beli baju 2x setahun"],
    "PLUS_ATAP_DAN_BAJU": BASE_MODEL_FEATURES + ["atap", "mampu beli baju 2x setahun"],
}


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


def get_cat_features(df: pd.DataFrame, feature_cols: List[str]) -> List[str]:
    """
    Versi paling aman: kita tidak mengandalkan cat_features CatBoost.
    Semua kolom kategorikal akan di-encode manual menjadi angka sebelum masuk model.
    Ini menghindari error:
        Cannot convert 'seng kualitas rendah' to float
    """
    return []


def encode_model_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    """
    Encode fitur untuk CatBoost secara eksplisit.
    - Kolom teks/kategorikal -> category codes.
    - Kolom numerik -> numeric.
    - Missing -> -999.

    Catatan:
    Ini dipakai hanya untuk training/audit model, bukan mengubah file dataset asli.
    """
    X_enc = X.copy()

    for col in X_enc.columns:
        dtype_str = str(X_enc[col].dtype)

        if dtype_str in ("object", "string", "category"):
            X_enc[col] = X_enc[col].astype(str).fillna("__missing__").astype("category").cat.codes
        else:
            X_enc[col] = pd.to_numeric(X_enc[col], errors="coerce").fillna(-999)

    return X_enc


def encode_series_for_audit(s: pd.Series) -> pd.Series:
    if str(s.dtype) in ("object", "string", "category"):
        return s.astype(str).fillna("__missing__").astype("category").cat.codes
    return pd.to_numeric(s, errors="coerce").fillna(-999)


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
    Membentuk 4 skor model lama:
    - skor_kondisi_hunian TIDAK memakai atap.
    - skor_kemampuan_dasar TIDAK memakai mampu beli baju.
    Ini mengikuti baseline model lama 16 fitur + 4 skor yang sudah kamu pakai.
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
# BAGIAN 4 — LOAD DATA, CLEANING, SKOR
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_and_score() -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — LOAD, CLEANING, DAN PEMBENTUKAN SKOR MODEL LAMA")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    n_awal = len(df)

    missing_cols = [c for c in ADMIN_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing_cols))

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    # Pastikan kolom kategorikal tetap bertipe object/string setelah normalisasi.
    # Ini mencegah CatBoost salah membaca kategori sebagai numeric feature.
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str)

    # Missing
    mv = df.isna().sum()
    mv_df = mv[mv > 0].reset_index()
    if not mv_df.empty:
        mv_df.columns = ["kolom", "jumlah_missing"]
    else:
        mv_df = pd.DataFrame(columns=["kolom", "jumlah_missing"])
    mv_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

    # Duplikasi
    duplicate_count = int(df.duplicated().sum())
    if DROP_DUPLICATES:
        df = df.drop_duplicates().reset_index(drop=True)

    # Konstan
    constant_rows = []
    for col in ADMIN_FEATURES:
        nunique = df[col].nunique(dropna=False)
        if nunique <= 1:
            vals = df[col].dropna().unique().tolist()
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, vals)),
                "n_unique": nunique,
                "status": "konstan",
            })

    pd.DataFrame(constant_rows).to_csv(os.path.join(OUTPUT_DIR, "02_kolom_konstan.csv"), index=False)

    # Target
    df["target"] = df[TARGET_COL].map(LABEL_MAP)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad))

    # Skor lama
    df_score, detail_df = add_old_4_scores(df)

    # Cleaning summary
    cleaning_summary = pd.DataFrame([{
        "n_awal": n_awal,
        "missing_total": int(mv.sum()),
        "duplicate_count": duplicate_count,
        "drop_duplicates": DROP_DUPLICATES,
        "n_setelah_drop_duplicate": len(df_score),
        "constant_columns": ", ".join([r["kolom"] for r in constant_rows]),
        "removed_features_fixed": ", ".join(REMOVED_FEATURES),
    }])
    cleaning_summary.to_csv(os.path.join(OUTPUT_DIR, "00_cleaning_summary.csv"), index=False)

    # Simpan dataset skor
    score_extra = []
    for s in SCORE_FEATURES:
        score_extra.extend([s, f"{s}_raw", f"{s}_max"])

    keep_cols = [c for c in ADMIN_FEATURES + [TARGET_COL, "target"] + score_extra if c in df_score.columns]
    df_score[keep_cols].to_csv(os.path.join(OUTPUT_DIR, "03_dataset_skor_model_lama.csv"), index=False)
    detail_df.to_csv(os.path.join(OUTPUT_DIR, "04_detail_skor_model_lama.csv"), index=False)

    print(f"  Data awal                  : {n_awal}")
    print(f"  Missing total              : {int(mv.sum())}")
    print(f"  Duplikasi                  : {duplicate_count}")
    print(f"  DROP_DUPLICATES            : {DROP_DUPLICATES}")
    print(f"  Data setelah cleaning      : {len(df_score)}")
    print(f"  Kolom konstan              : {[r['kolom'] for r in constant_rows]}")
    print(f"  Fitur kandidat diuji       : {CANDIDATE_FEATURES}")

    return df_score, detail_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — AUDIT KANDIDAT
# ══════════════════════════════════════════════════════════════════════════════

def candidate_crosstab_audit(df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 2 — CROSSTAB KANDIDAT TERHADAP TARGET")

    rows = []

    for feature in CANDIDATE_FEATURES:
        ct = pd.crosstab(df[feature], df[TARGET_COL], dropna=False)
        pct = pd.crosstab(df[feature], df[TARGET_COL], normalize="index", dropna=False) * 100

        for value in ct.index:
            layak_count = int(ct.loc[value].get("layak", 0))
            tidak_count = int(ct.loc[value].get("tidak layak", 0))
            layak_pct = float(pct.loc[value].get("layak", 0))
            tidak_pct = float(pct.loc[value].get("tidak layak", 0))

            rows.append({
                "feature": feature,
                "value": value,
                "count_layak": layak_count,
                "count_tidak_layak": tidak_count,
                "pct_layak": layak_pct,
                "pct_tidak_layak": tidak_pct,
                "dominant_class": "layak" if layak_pct >= tidak_pct else "tidak layak",
                "dominant_pct": max(layak_pct, tidak_pct),
            })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "05_crosstab_kandidat.csv"), index=False)
    print(out.round(2).to_string(index=False))

    return out


def one_node_and_corr_audit(df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 3 — ONE-NODE, KORELASI, MUTUAL INFO KANDIDAT")

    y = df["target"].copy()
    rows = []

    for feature in CANDIDATE_FEATURES:
        X_enc = encode_series_for_audit(df[feature]).to_frame(name=feature)

        tree = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
        tree.fit(X_enc, y)
        pred = tree.predict(X_enc)

        try:
            prob = tree.predict_proba(X_enc)[:, 1]
            auc = roc_auc_score(y, prob)
        except Exception:
            auc = np.nan

        try:
            mi = mutual_info_classif(X_enc, y, discrete_features="auto", random_state=RANDOM_STATE)[0]
        except Exception:
            mi = np.nan

        corr = X_enc[feature].corr(y, method="spearman")

        row = {
            "feature": feature,
            "one_node_accuracy": accuracy_score(y, pred),
            "one_node_f1_tidak": f1_score(y, pred, pos_label=0, zero_division=0),
            "one_node_roc_auc": auc,
            "spearman_signed": corr,
            "spearman_abs": abs(corr) if pd.notna(corr) else np.nan,
            "mutual_info": mi,
            "n_unique": df[feature].nunique(dropna=False),
        }

        # Risk level gabungan sederhana
        if row["one_node_accuracy"] >= 0.95 or row["spearman_abs"] >= 0.90:
            risk = "SANGAT TINGGI"
        elif row["one_node_accuracy"] >= 0.90 or row["spearman_abs"] >= 0.75:
            risk = "TINGGI"
        elif row["one_node_accuracy"] >= 0.85 or row["spearman_abs"] >= 0.60:
            risk = "SEDANG"
        else:
            risk = "RENDAH"

        row["risk_level"] = risk
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "06_one_node_corr_mi_kandidat.csv"), index=False)
    print(out.round(4).to_string(index=False))

    return out


def train_single_feature(df: pd.DataFrame, feature: str) -> Dict[str, Any]:
    """
    Single-feature audit versi aman tanpa CatBoost.

    Kenapa tidak CatBoost?
    Untuk fitur kandidat seperti "atap" dan "mampu beli baju 2x setahun",
    nilai kategorinya sangat sedikit. Pada split tertentu CatBoost bisa menganggap
    fitur tunggal tersebut constant/ignored dan berhenti dengan error:
        All features are either constant or ignored.

    Untuk audit leakage, yang kita butuhkan adalah:
    "Kalau hanya melihat 1 fitur ini, seberapa kuat ia menebak target?"

    Maka cara yang lebih stabil:
    - Split train/test stratified.
    - Di train, cari kelas mayoritas untuk setiap kategori fitur.
    - Di test, prediksi berdasarkan mayoritas kategori tersebut.
    - Kalau kategori belum pernah muncul, pakai kelas mayoritas train.
    - Probabilitas = rasio kelas Layak pada kategori tersebut.
    """
    X = df[[feature]].copy()
    y = df["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_temp = X_train.copy()
    train_temp["target"] = y_train.values

    global_majority = int(y_train.mode().iloc[0])
    global_prob_layak = float(y_train.mean())

    mapping_pred = {}
    mapping_prob = {}

    for value, group in train_temp.groupby(feature, dropna=False):
        target_counts = group["target"].value_counts()
        mapping_pred[value] = int(target_counts.idxmax())
        mapping_prob[value] = float(group["target"].mean())

    y_pred = []
    y_prob = []

    for value in X_test[feature].values:
        if value in mapping_pred:
            y_pred.append(mapping_pred[value])
            y_prob.append(mapping_prob[value])
        else:
            y_pred.append(global_majority)
            y_prob.append(global_prob_layak)

    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    test_m = compute_metrics(y_test, y_pred, y_prob)

    # Train metric juga dihitung untuk gap sederhana
    y_train_pred = []
    y_train_prob = []

    for value in X_train[feature].values:
        y_train_pred.append(mapping_pred.get(value, global_majority))
        y_train_prob.append(mapping_prob.get(value, global_prob_layak))

    y_train_pred = np.array(y_train_pred)
    y_train_prob = np.array(y_train_prob)

    train_m = compute_metrics(y_train, y_train_pred, y_train_prob)

    return {
        "feature": feature,
        "train_metrics": train_m,
        "test_metrics": test_m,
        "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
        "best_iteration": -1,
        "method": "category_majority_mapping",
    }


def single_feature_candidate_audit(df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 4 — SINGLE-FEATURE CATBOOST KANDIDAT")

    rows = []

    for feature in CANDIDATE_FEATURES:
        res = train_single_feature(df, feature)
        m = res["test_metrics"]

        row = {
            "feature": feature,
            "test_accuracy": m["accuracy"],
            "test_f1_tidak": m["f1_tidak"],
            "test_roc_auc": m["roc_auc"],
            "test_precision_tidak": m["precision_tidak"],
            "test_recall_tidak": m["recall_tidak"],
            "gap_f1_tidak": res["gap_f1_tidak"],
            "best_iteration": res["best_iteration"],
            "method": res.get("method", "unknown"),
        }

        if row["test_accuracy"] >= 0.95:
            risk = "SANGAT TINGGI"
        elif row["test_accuracy"] >= 0.90:
            risk = "TINGGI"
        elif row["test_accuracy"] >= 0.85:
            risk = "SEDANG"
        else:
            risk = "RENDAH"

        row["risk_level"] = risk
        rows.append(row)

        print(
            f"  {feature:<30} Acc={m['accuracy']:.4f} | "
            f"F1 Tidak={m['f1_tidak']:.4f} | AUC={m['roc_auc']:.4f} | Risk={risk}"
        )

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "07_single_feature_kandidat.csv"), index=False)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — TRAINING VARIAN
# ══════════════════════════════════════════════════════════════════════════════

def train_variant(df: pd.DataFrame, variant: str, features: List[str], random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    feature_cols = [c for c in features if c in df.columns]
    cat_features = []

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
        "variant": variant,
        "feature": feature_cols,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)

    # Save model kandidat
    model_path = os.path.join(MODEL_DIR, f"{variant}.cbm")
    model.save_model(model_path)

    return {
        "variant": variant,
        "features": feature_cols,
        "cat_features": cat_features,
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
    sep("BAGIAN 5 — HOLD-OUT COMPARISON VARIAN MODEL")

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
            f"  {variant:<20} Acc={test_m['accuracy']:.4f} | "
            f"F1 Tidak={test_m['f1_tidak']:.4f} | AUC={test_m['roc_auc']:.4f} | "
            f"Top={top_fi['feature']} ({top_fi['importance_pct']:.2f}%)"
        )

        # Report
        test_pool = Pool(res["X_test"], res["y_test"], cat_features=res["cat_features"])
        y_pred = res["model"].predict(test_pool)
        report = classification_report(
            res["y_test"],
            y_pred,
            target_names=["Tidak Layak", "Layak"],
            digits=4,
            zero_division=0,
        )
        with open(os.path.join(OUTPUT_DIR, f"report_{variant}.txt"), "w", encoding="utf-8") as f:
            f.write(report)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "08_holdout_comparison_varian.csv"), index=False)

    fi_df = pd.concat(all_fi, ignore_index=True)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "09_feature_importance_varian.csv"), index=False)

    # Delta vs base
    base = out[out["variant"] == "BASE_MODEL_LAMA"].iloc[0]
    delta_rows = []

    for _, row in out.iterrows():
        delta_rows.append({
            "variant": row["variant"],
            "delta_accuracy_vs_base": row["test_accuracy"] - base["test_accuracy"],
            "delta_f1_tidak_vs_base": row["test_f1_tidak"] - base["test_f1_tidak"],
            "delta_roc_auc_vs_base": row["test_roc_auc"] - base["test_roc_auc"],
            "delta_precision_tidak_vs_base": row["test_precision_tidak"] - base["test_precision_tidak"],
            "delta_recall_tidak_vs_base": row["test_recall_tidak"] - base["test_recall_tidak"],
            "gap_f1_tidak": row["gap_f1_tidak"],
            "top_feature": row["top_feature"],
            "top_feature_importance_pct": row["top_feature_importance_pct"],
        })

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(os.path.join(OUTPUT_DIR, "10_delta_vs_base.csv"), index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(11, 6))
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
    ax.set_title("Hold-out Comparison: Base vs Atap/Baju", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "08_holdout_comparison_varian.png")

    return out, fi_df, result_map


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — K-FOLD DAN MULTI-RS
# ══════════════════════════════════════════════════════════════════════════════

def kfold_variant(df: pd.DataFrame, variant: str, features: List[str]) -> Dict[str, Any]:
    feature_cols = [c for c in features if c in df.columns]
    cat_features = []

    X = df[feature_cols].copy()
    X = encode_model_dataframe(X)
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

        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr, y_tr, cat_features=cat_features),
            eval_set=Pool(X_val, y_val, cat_features=cat_features),
            plot=False,
        )

        test_pool = Pool(X_test, y_test, cat_features=cat_features)
        pred = model.predict(test_pool)
        prob = model.predict_proba(test_pool)[:, 1]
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
    sep("BAGIAN 6 — K-FOLD SEMUA VARIAN")

    details = []
    aggs = []

    for variant, features in MODEL_VARIANTS.items():
        res = kfold_variant(df, variant, features)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<20} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "11_kfold_detail_varian.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "12_kfold_summary_varian.csv"), index=False)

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
    sep("BAGIAN 7 — MULTI-RANDOM-STATE SEMUA VARIAN")

    details = []
    aggs = []

    for variant, features in MODEL_VARIANTS.items():
        res = multi_rs_variant(df, variant, features)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<20} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f} | "
            f"Gap F1={res['agg']['gap_f1_tidak_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "13_multi_rs_detail_varian.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "14_multi_rs_summary_varian.csv"), index=False)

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
    save_fig(fig, "14_multi_rs_f1_mean.png")

    return detail_df, agg_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — PERMUTATION IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def permutation_importance_for_selected(result_map: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 8 — PERMUTATION IMPORTANCE VARIAN UTAMA")

    rows = []

    for variant in ["BASE_MODEL_LAMA", "PLUS_ATAP", "PLUS_BAJU", "PLUS_ATAP_DAN_BAJU"]:
        res = result_map[variant]
        model = res["model"]
        X_test = res["X_test"]
        y_test = res["y_test"]
        cat_features = res["cat_features"]

        class Wrapper:
            def __init__(self, cb_model, cats):
                self.cb_model = cb_model
                self.cats = cats

            def predict(self, X):
                return self.cb_model.predict(Pool(X, cat_features=self.cats))

            def score(self, X, y):
                pred = self.predict(X)
                return f1_score(y, pred, pos_label=0, zero_division=0)

        wrapper = Wrapper(model, cat_features)

        try:
            pi = permutation_importance(
                wrapper,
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
            print(f"  [SKIP] Permutation {variant}: {e}")

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["variant", "importance_mean_f1_tidak_drop"], ascending=[True, False])
    out.to_csv(os.path.join(OUTPUT_DIR, "15_permutation_importance_varian.csv"), index=False)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — KEPUTUSAN OTOMATIS
# ══════════════════════════════════════════════════════════════════════════════

def make_decision_table(
    crosstab_df: pd.DataFrame,
    one_corr_df: pd.DataFrame,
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
        "atap": "PLUS_ATAP",
        "mampu beli baju 2x setahun": "PLUS_BAJU",
    }

    rows = []

    for candidate, variant in candidate_variant_map.items():
        oc = one_corr_df[one_corr_df["feature"] == candidate].iloc[0]
        sg = single_df[single_df["feature"] == candidate].iloc[0]
        hold = holdout_df[holdout_df["variant"] == variant].iloc[0]
        kfo = kfold_df[kfold_df["variant"] == variant].iloc[0]
        mrs = rs_df[rs_df["variant"] == variant].iloc[0]

        cand_fi = fi_df[(fi_df["variant"] == variant) & (fi_df["feature"] == candidate)]
        if not cand_fi.empty:
            cand_importance_pct = float(cand_fi.iloc[0]["importance_pct"])
            cand_rank = int(cand_fi.iloc[0]["rank"])
        else:
            cand_importance_pct = 0.0
            cand_rank = -1

        # Ukur dominasi kategori target dari crosstab
        ct_cand = crosstab_df[crosstab_df["feature"] == candidate]
        max_dominant_pct = float(ct_cand["dominant_pct"].max()) if not ct_cand.empty else np.nan

        delta_holdout_f1 = hold["test_f1_tidak"] - base_holdout["test_f1_tidak"]
        delta_kfold_f1 = kfo["f1_tidak_mean"] - base_kfold["f1_tidak_mean"]
        delta_rs_f1 = mrs["f1_tidak_mean"] - base_rs["f1_tidak_mean"]

        red_flags = []
        positives = []

        if oc["one_node_accuracy"] >= 0.95:
            red_flags.append("one-node sangat tinggi")
        elif oc["one_node_accuracy"] >= 0.90:
            red_flags.append("one-node tinggi")

        if sg["test_accuracy"] >= 0.95:
            red_flags.append("single-feature sangat tinggi")
        elif sg["test_accuracy"] >= 0.90:
            red_flags.append("single-feature tinggi")

        if max_dominant_pct >= 95:
            red_flags.append("kategori target hampir mutlak")
        elif max_dominant_pct >= 90:
            red_flags.append("kategori target sangat dominan")

        if cand_importance_pct >= 40:
            red_flags.append("fitur kandidat menjadi terlalu dominan")
        elif cand_importance_pct >= 20:
            red_flags.append("fitur kandidat cukup dominan")

        if hold["gap_f1_tidak"] > 0.10:
            red_flags.append("gap F1 holdout besar")

        if delta_holdout_f1 >= 0.02:
            positives.append("F1 holdout naik")
        if delta_kfold_f1 >= 0.02:
            positives.append("F1 K-Fold naik")
        if delta_rs_f1 >= 0.02:
            positives.append("F1 Multi-RS naik")

        if candidate == "mampu beli baju 2x setahun":
            # Lebih ketat karena secara domain sangat dekat dengan kemampuan ekonomi.
            if red_flags:
                recommendation = "BUANG DARI FINAL"
                reason = "Secara domain dekat dengan kemampuan ekonomi; " + "; ".join(red_flags)
            elif len(positives) >= 2:
                recommendation = "BOLEH SEBAGAI EKSPERIMEN PEMBANDING, JANGAN FINAL DULU"
                reason = "Ada kenaikan performa, tetapi tetap sensitif secara domain."
            else:
                recommendation = "BUANG DARI FINAL"
                reason = "Tidak memberi keuntungan stabil yang cukup untuk menanggung risiko target-proxy."
        else:
            # Atap: lebih bisa dibela karena indikator hunian.
            if "one-node sangat tinggi" in red_flags or "single-feature sangat tinggi" in red_flags:
                recommendation = "JANGAN FINAL DULU, TARGET-PROXY TERLALU KUAT"
                reason = "; ".join(red_flags)
            elif len(positives) >= 2 and cand_importance_pct < 40:
                recommendation = "LAYAK DIPERTIMBANGKAN MASUK MODEL"
                reason = "Kinerja naik/stabil dan kandidat tidak menjadi fitur yang terlalu dominan."
            elif len(positives) >= 1:
                recommendation = "BOLEH DIUJI LANJUT, BELUM FINAL"
                reason = "Ada sinyal positif, tetapi belum cukup kuat atau masih ada catatan."
            else:
                recommendation = "LEBIH BAIK TETAP DIBUANG"
                reason = "Tidak memberi peningkatan performa/stabilitas yang jelas."

        rows.append({
            "candidate": candidate,
            "variant_tested": variant,
            "one_node_accuracy": oc["one_node_accuracy"],
            "one_node_f1_tidak": oc["one_node_f1_tidak"],
            "spearman_abs": oc["spearman_abs"],
            "mutual_info": oc["mutual_info"],
            "one_node_risk": oc["risk_level"],
            "single_feature_accuracy": sg["test_accuracy"],
            "single_feature_f1_tidak": sg["test_f1_tidak"],
            "single_feature_roc_auc": sg["test_roc_auc"],
            "single_feature_risk": sg["risk_level"],
            "max_crosstab_dominant_pct": max_dominant_pct,
            "holdout_f1_tidak": hold["test_f1_tidak"],
            "delta_holdout_f1_vs_base": delta_holdout_f1,
            "kfold_f1_tidak_mean": kfo["f1_tidak_mean"],
            "delta_kfold_f1_vs_base": delta_kfold_f1,
            "multi_rs_f1_tidak_mean": mrs["f1_tidak_mean"],
            "multi_rs_f1_tidak_std": mrs["f1_tidak_std"],
            "delta_multi_rs_f1_vs_base": delta_rs_f1,
            "candidate_importance_pct": cand_importance_pct,
            "candidate_importance_rank": cand_rank,
            "gap_f1_tidak_variant": hold["gap_f1_tidak"],
            "positive_signals": "; ".join(positives),
            "red_flags": "; ".join(red_flags),
            "recommendation": recommendation,
            "reason": reason,
        })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "16_keputusan_atap_baju.csv"), index=False)

    return out


def write_summary(
    cleaning_df: pd.DataFrame,
    decision_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 9 — RINGKASAN AKHIR")

    lines = []
    lines.append("RINGKASAN TES ATAP DAN MAMPU BELI BAJU 2X SETAHUN")
    lines.append("=" * 90)
    lines.append("")
    lines.append("A. POSISI SCRIPT")
    lines.append("-" * 90)
    lines.append("Script ini adalah audit/eksperimen, bukan training final.")
    lines.append("Letakkan di folder src dan jalankan dari root project.")
    lines.append("")
    lines.append("B. CLEANING")
    lines.append("-" * 90)
    for _, r in cleaning_df.iterrows():
        lines.append(f"Data awal                  : {r['n_awal']}")
        lines.append(f"Missing total              : {r['missing_total']}")
        lines.append(f"Duplikasi                  : {r['duplicate_count']}")
        lines.append(f"Drop duplikasi             : {r['drop_duplicates']}")
        lines.append(f"Data setelah cleaning      : {r['n_setelah_drop_duplicate']}")
        lines.append(f"Kolom konstan              : {r['constant_columns']}")
    lines.append("")
    lines.append("C. MODEL YANG DIBANDINGKAN")
    lines.append("-" * 90)
    lines.append("1. BASE_MODEL_LAMA")
    lines.append("2. PLUS_ATAP")
    lines.append("3. PLUS_BAJU")
    lines.append("4. PLUS_ATAP_DAN_BAJU")
    lines.append("")
    lines.append("D. HASIL HOLD-OUT")
    lines.append("-" * 90)
    for _, r in holdout_df.iterrows():
        lines.append(
            f"{r['variant']}: Acc={r['test_accuracy']:.4f}, "
            f"F1 Tidak={r['test_f1_tidak']:.4f}, AUC={r['test_roc_auc']:.4f}, "
            f"Top={r['top_feature']} ({r['top_feature_importance_pct']:.2f}%)"
        )
    lines.append("")
    lines.append("E. HASIL K-FOLD")
    lines.append("-" * 90)
    for _, r in kfold_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}"
        )
    lines.append("")
    lines.append("F. HASIL MULTI-RANDOM-STATE")
    lines.append("-" * 90)
    for _, r in rs_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}, Gap F1={r['gap_f1_tidak_mean']:.4f}"
        )
    lines.append("")
    lines.append("G. KEPUTUSAN KANDIDAT")
    lines.append("-" * 90)
    for _, r in decision_df.iterrows():
        lines.append(f"{r['candidate']}:")
        lines.append(f"  Rekomendasi : {r['recommendation']}")
        lines.append(f"  Alasan      : {r['reason']}")
        lines.append(f"  Red flags   : {r['red_flags']}")
        lines.append(f"  Positives   : {r['positive_signals']}")
        lines.append(f"  Delta F1 holdout vs base : {r['delta_holdout_f1_vs_base']:.4f}")
        lines.append(f"  Delta F1 K-Fold vs base  : {r['delta_kfold_f1_vs_base']:.4f}")
        lines.append(f"  Delta F1 Multi-RS vs base: {r['delta_multi_rs_f1_vs_base']:.4f}")
        lines.append(f"  Importance kandidat      : {r['candidate_importance_pct']:.2f}%")
        lines.append("")
    lines.append("H. ARAH LANJUT")
    lines.append("-" * 90)
    lines.append("1. Kalau PLUS_ATAP direkomendasikan layak, buat eksperimen/training model lama + atap.")
    lines.append("2. Kalau PLUS_BAJU direkomendasikan buang, jangan masukkan ke training final.")
    lines.append("3. Jangan masukkan gaji. Gaji tetap risiko leakage paling kuat.")
    lines.append("4. Jangan edit training.py sebelum membaca file 16_keputusan_atap_baju.csv.")
    lines.append("")
    lines.append("I. FILE PENTING")
    lines.append("-" * 90)
    lines.append("- 05_crosstab_kandidat.csv")
    lines.append("- 06_one_node_corr_mi_kandidat.csv")
    lines.append("- 07_single_feature_kandidat.csv")
    lines.append("- 08_holdout_comparison_varian.csv")
    lines.append("- 10_delta_vs_base.csv")
    lines.append("- 12_kfold_summary_varian.csv")
    lines.append("- 14_multi_rs_summary_varian.csv")
    lines.append("- 15_permutation_importance_varian.csv")
    lines.append("- 16_keputusan_atap_baju.csv")

    summary = "\n".join(lines)

    print(summary)

    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_TES_ATAP_BAJU.txt"), "w", encoding="utf-8") as f:
        f.write(summary)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI TES ATAP DAN MAMPU BELI BAJU — MODEL LAMA")

    df_score, detail_df = load_clean_and_score()

    crosstab_df = candidate_crosstab_audit(df_score)
    one_corr_df = one_node_and_corr_audit(df_score)
    single_df = single_feature_candidate_audit(df_score)

    holdout_df, fi_df, result_map = holdout_comparison(df_score)
    kfold_detail_df, kfold_summary_df = kfold_all(df_score)
    multi_detail_df, multi_summary_df = multi_rs_all(df_score)
    perm_df = permutation_importance_for_selected(result_map)

    decision_df = make_decision_table(
        crosstab_df=crosstab_df,
        one_corr_df=one_corr_df,
        single_df=single_df,
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
        fi_df=fi_df,
    )

    cleaning_df = pd.read_csv(os.path.join(OUTPUT_DIR, "00_cleaning_summary.csv"))

    write_summary(
        cleaning_df=cleaning_df,
        decision_df=decision_df,
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
    )

    # Metadata ringkas
    meta = {
        "script": "tes_atap_baju_model_lama_v4_no_single_catboost.py",
        "drop_duplicates": DROP_DUPLICATES,
        "candidate_features": CANDIDATE_FEATURES,
        "removed_features": REMOVED_FEATURES,
        "model_variants": MODEL_VARIANTS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "multi_rs": MULTI_RS,
        "cb_params": CB_PARAMS,
        "decision": decision_df.to_dict(orient="records"),
        "note": "Script ini tidak menimpa model final. Versi ini memperbaiki deteksi cat_features CatBoost.",
    }
    with open(os.path.join(OUTPUT_DIR, "metadata_tes_atap_baju.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4, default=str)

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Model kandidat: {MODEL_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File pertama yang harus dibaca:")
    print("  - Z_RINGKASAN_TES_ATAP_BAJU.txt")
    print("  - 16_keputusan_atap_baju.csv")
    print("  - 08_holdout_comparison_varian.csv")
    print("  - 12_kfold_summary_varian.csv")
    print("  - 14_multi_rs_summary_varian.csv")
    print("  - 15_permutation_importance_varian.csv")


if __name__ == "__main__":
    main()
