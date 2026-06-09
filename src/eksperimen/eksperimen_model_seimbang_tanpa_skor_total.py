"""
eksperimen_model_seimbang.py
============================

Eksperimen lanjutan untuk mengurangi dominasi 3 fitur utama dan membuat
fitur lain tetap memiliki representasi dalam proses prediksi melalui
feature engineering skor komposit.

Tujuan:
1. Membandingkan model training awal/baseline dengan beberapa model alternatif.
2. Menambahkan skor komposit sosial-ekonomi tanpa memasukkan fitur leakage.
3. Mengukur apakah kontribusi fitur menjadi lebih tersebar.
4. Menjaga performa utama, terutama F1-score kelas Tidak Layak.

Jalankan dari root project:
    python src/eksperimen_model_seimbang.py

Output:
    outputs/eksperimen_model_seimbang/

Catatan metodologis:
- Fitur leakage tetap TIDAK digunakan:
  gaji, atap, mampu beli baju 2x setahun.
- Kolom konstan tetap TIDAK digunakan:
  gaji untuk makan, anggota keluarga penerima beasiswa.
- Skor komposit dibuat dari fitur bersih berbasis logika domain,
  bukan dari target dan bukan dari hasil statistik target.
- skor_kerentanan_total sengaja tidak digunakan agar tidak terjadi
  skor bertingkat/nested score yang membuat interpretasi tumpang tindih.
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import time
import warnings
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


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — PATH & KONFIGURASI GLOBAL
# ══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Jika script berada di src/, BASE_DIR = parent src.
# Jika script berada di root, BASE_DIR = lokasi script.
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

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "eksperimen_model_seimbang_tanpa_skor_total")
MODEL_CANDIDATE_DIR = os.path.join(OUTPUT_DIR, "candidate_model")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_CANDIDATE_DIR, exist_ok=True)

TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20

# Kolom yang tidak digunakan model.
KONSTAN_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

LEAKAGE_COLS = [
    "gaji",
    "atap",
    "mampu beli baju 2x setahun",
]

TOP3_DOMINANT_FEATURES = [
    "dinding",
    "tempat tinggal",
    "kegunaan kenderaan",
]

SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

# Parameter yang mengikuti training awal.
BASELINE_PARAMS = {
    "iterations": 500,
    "learning_rate": 0.1,
    "depth": 5,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 50,
    "random_seed": RANDOM_STATE,
    "verbose": False,
}

# Parameter regularized untuk mengurangi dominasi fitur tertentu.
REGULARIZED_PARAMS = {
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
# BAGIAN 3 — FUNGSI UTILITAS UMUM
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str, width: int = 82) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 76) -> None:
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


def safe_drop(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    existing = [c for c in cols if c in df.columns]
    return df.drop(columns=existing, errors="ignore")


def clean_str_value(x):
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def normalize_score(raw_score: float, max_score: float) -> float:
    if max_score == 0:
        return 0.0
    return round((raw_score / max_score) * 100, 4)


def value_score(value, mapping: Dict, default: float = 0.0) -> float:
    """
    Ambil skor dari mapping. Aman untuk string/numerik.
    """
    if pd.isna(value):
        return default

    # Coba lookup original
    if value in mapping:
        return mapping[value]

    # Coba lookup string lowercase
    value_str = str(value).strip().lower()
    return mapping.get(value_str, default)


def listrik_score(value) -> float:
    """
    Skor konsumsi listrik:
    Semakin kecil daya/konsumsi, semakin rentan.
    Mapping dibuat fleksibel untuk nilai 450/900/1300 atau nilai numerik lain.
    """
    try:
        v = float(value)
    except Exception:
        return 0.0

    if v <= 450:
        return 2.0
    if v <= 900:
        return 1.0
    return 0.0


def jumlah_kendaraan_score(value) -> float:
    try:
        v = int(value)
    except Exception:
        return 0.0

    if v <= 0:
        return 2.0
    if v == 1:
        return 1.0
    return 0.0


def identify_features(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    feature_cols = [c for c in df.columns if c not in [TARGET_COL, "target"]]
    cat_features = [
        c for c in feature_cols
        if str(df[c].dtype) in ("object", "string", "str", "category")
    ]
    num_features = [c for c in feature_cols if c not in cat_features]
    return feature_cols, cat_features, num_features


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LOAD, CLEANING, DAN FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def load_and_prepare_base_data() -> pd.DataFrame:
    sep("BAGIAN 1 — LOAD DATASET DAN CLEANING DASAR")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    print(f"  Dataset awal: {df.shape[0]} baris × {df.shape[1]} kolom")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan.")

    # Normalisasi string object supaya mapping lebih stabil.
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # Encode target
    df["target"] = df[TARGET_COL].map(LABEL_MAP)

    if df["target"].isna().any():
        bad_values = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Nilai target tidak sesuai LABEL_MAP: {bad_values}")

    # Hapus kolom konstan dan leakage.
    drop_cols = [c for c in KONSTAN_COLS + LEAKAGE_COLS if c in df.columns]
    df_clean = safe_drop(df, KONSTAN_COLS + LEAKAGE_COLS)

    print(f"  Kolom dihapus: {drop_cols}")
    print(f"  Dataset bersih sebelum skor: {df_clean.shape[0]} baris × {df_clean.shape[1]} kolom")

    feature_cols, cat_features, num_features = identify_features(df_clean)
    print(f"  Fitur baseline bersih: {len(feature_cols)}")
    print(f"  Kategorikal: {len(cat_features)} | Numerik: {len(num_features)}")

    return df_clean


def add_composite_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambahkan skor komposit domain-based.
    Semakin tinggi skor, semakin besar indikasi kerentanan sosial-ekonomi.

    Penting:
    - Tidak menggunakan target.
    - Tidak menggunakan fitur leakage.
    - Dibangun dari fitur bersih.
    """
    sep("BAGIAN 2 — MEMBENTUK SKOR KOMPOSIT")

    df_score = df.copy()

    # Mapping skor kondisi hunian.
    m_tempat_tinggal = {
        "menumpang": 3.0,
        "menyewa": 2.0,
        "milik sendiri": 0.0,
    }
    m_dinding = {
        "kayu": 3.0,
        "tembok kualitas rendah": 2.0,
        "tembok kualitas baik": 0.0,
    }
    m_dinding_kes = {
        "plester": 1.0,
        "beton": 0.0,
    }
    m_lantai = {
        "semen": 2.0,
        "keramik": 0.0,
    }
    m_bahan_bakar = {
        "kayu bakar": 2.0,
        "gas 3 kg": 1.0,
    }

    # Mapping kemampuan dasar.
    m_yes_no_rentannya_tidak = {
        "tidak": 2.0,
        "iya": 0.0,
    }
    m_frekuensi_makan = {
        2: 2.0,
        3: 0.0,
        "2": 2.0,
        "3": 0.0,
    }

    # Mapping aset kendaraan.
    m_punya_mobil = {
        "tidak": 2.0,
        "iya": 0.0,
    }
    m_punya_motor = {
        "tidak": 1.0,
        "iya": 0.0,
    }
    m_kegunaan = {
        "tidak punya kenderaan": 2.0,
        "untuk bekerja": 1.0,
        "untuk mobilitas": 0.0,
    }

    # Mapping pendidikan dan pekerjaan.
    m_pendidikan = {
        "sd": 3.0,
        "smp": 2.0,
        "sma": 1.0,
        "smk": 1.0,
        "d3": 0.0,
        "s1": 0.0,
    }
    m_pekerjaan = {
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

    skor_hunian = []
    skor_dasar = []
    skor_kendaraan = []
    skor_pendidikan_pekerjaan = []

    for _, row in df_score.iterrows():
        # A. Skor kondisi hunian
        raw_hunian = 0.0
        raw_hunian += value_score(row.get("tempat tinggal"), m_tempat_tinggal)
        raw_hunian += value_score(row.get("dinding"), m_dinding)
        raw_hunian += value_score(row.get("dinding keseluruhan"), m_dinding_kes)
        raw_hunian += value_score(row.get("lantai"), m_lantai)
        raw_hunian += value_score(row.get("bahan bakar memasak sehari hari"), m_bahan_bakar)
        skor_hunian.append(normalize_score(raw_hunian, max_score=11.0))

        # B. Skor kemampuan dasar
        raw_dasar = 0.0
        raw_dasar += value_score(row.get("mampu berobat"), m_yes_no_rentannya_tidak)
        raw_dasar += value_score(row.get("mampu menyekolahkan anak"), m_yes_no_rentannya_tidak)
        raw_dasar += value_score(row.get("mampu beli makan yang bergizi"), m_yes_no_rentannya_tidak)
        raw_dasar += value_score(row.get("frekuensi makan per hari"), m_frekuensi_makan)
        raw_dasar += listrik_score(row.get("konsumsi listrik"))
        skor_dasar.append(normalize_score(raw_dasar, max_score=10.0))

        # C. Skor aset kendaraan
        raw_kend = 0.0
        raw_kend += value_score(row.get("punya mobil"), m_punya_mobil)
        raw_kend += value_score(row.get("punya motor"), m_punya_motor)
        raw_kend += jumlah_kendaraan_score(row.get("jumlah kenderaan"))
        raw_kend += value_score(row.get("kegunaan kenderaan"), m_kegunaan)
        skor_kendaraan.append(normalize_score(raw_kend, max_score=7.0))

        # D. Skor pendidikan dan pekerjaan
        raw_pendidikan_pekerjaan = 0.0
        raw_pendidikan_pekerjaan += value_score(row.get("pendidikan tertinggi"), m_pendidikan)
        raw_pendidikan_pekerjaan += value_score(row.get("pekerjaan"), m_pekerjaan)
        skor_pendidikan_pekerjaan.append(normalize_score(raw_pendidikan_pekerjaan, max_score=6.0))

    df_score["skor_kondisi_hunian"] = skor_hunian
    df_score["skor_kemampuan_dasar"] = skor_dasar
    df_score["skor_aset_kendaraan"] = skor_kendaraan
    df_score["skor_pendidikan_pekerjaan"] = skor_pendidikan_pekerjaan
    print("  Skor komposit berhasil dibuat:")
    for col in SCORE_FEATURES:
        print(
            f"  - {col:<32} min={df_score[col].min():>6.2f} "
            f"mean={df_score[col].mean():>6.2f} max={df_score[col].max():>6.2f}"
        )

    # Simpan distribusi skor.
    score_stats_path = os.path.join(OUTPUT_DIR, "E0_statistik_skor_komposit.csv")
    df_score[SCORE_FEATURES].describe().round(4).to_csv(score_stats_path)
    print(f"  [CSV] Statistik skor -> {score_stats_path}")

    return df_score


def plot_score_distributions(df_score: pd.DataFrame) -> None:
    sub("Visualisasi distribusi skor komposit")

    for col in SCORE_FEATURES:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(df_score[col], bins=15, edgecolor="white")
        ax.set_title(f"Distribusi {col}", fontweight="bold")
        ax.set_xlabel("Skor 0-100")
        ax.set_ylabel("Frekuensi")
        save_fig(fig, f"E0_distribusi_{col}.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — TRAIN/EVALUATE SATU EKSPERIMEN
# ══════════════════════════════════════════════════════════════════════════════

def make_split(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df[feature_cols].copy()
    y = df["target"].copy()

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

    return X_train, X_test, y_train, y_test, X_tr, X_val, y_tr, y_val


def get_cat_features(feature_cols: List[str], df: pd.DataFrame) -> List[str]:
    return [
        c for c in feature_cols
        if str(df[c].dtype) in ("object", "string", "str", "category")
    ]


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
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def get_feature_importance_df(
    model: CatBoostClassifier,
    pool_test: Pool,
    feature_cols: List[str],
    experiment_name: str,
) -> pd.DataFrame:
    try:
        fi = model.get_feature_importance(pool_test, type="PredictionValuesChange")
    except Exception:
        try:
            fi = model.get_feature_importance()
        except Exception:
            fi = np.zeros(len(feature_cols))

    fi_df = pd.DataFrame({
        "experiment": experiment_name,
        "feature": feature_cols,
        "importance": fi,
    })

    total = fi_df["importance"].sum()
    if total > 0:
        fi_df["importance_pct"] = fi_df["importance"] / total * 100
    else:
        fi_df["importance_pct"] = 0.0

    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    fi_df["rank"] = range(1, len(fi_df) + 1)
    fi_df["is_score_feature"] = fi_df["feature"].isin(SCORE_FEATURES)
    fi_df["is_top3_original"] = fi_df["feature"].isin(TOP3_DOMINANT_FEATURES)

    return fi_df


def summarize_feature_diversity(fi_df: pd.DataFrame) -> Dict[str, float]:
    eps = 1e-8
    total_features = len(fi_df)
    nonzero_features = int((fi_df["importance"] > eps).sum())

    top3_sum = fi_df.head(3)["importance"].sum()
    total_sum = fi_df["importance"].sum()
    top3_dominance_ratio = float(top3_sum / total_sum) if total_sum > 0 else 0.0

    score_sum = fi_df[fi_df["is_score_feature"]]["importance"].sum()
    score_feature_ratio = float(score_sum / total_sum) if total_sum > 0 else 0.0

    original_top3_sum = fi_df[fi_df["is_top3_original"]]["importance"].sum()
    original_top3_ratio = float(original_top3_sum / total_sum) if total_sum > 0 else 0.0

    diversity_ratio = nonzero_features / total_features if total_features > 0 else 0.0

    return {
        "total_features": total_features,
        "nonzero_importance_features": nonzero_features,
        "feature_diversity_ratio": diversity_ratio,
        "top3_dominance_ratio": top3_dominance_ratio,
        "score_feature_importance_ratio": score_feature_ratio,
        "original_top3_importance_ratio": original_top3_ratio,
    }


def train_evaluate_experiment(
    df: pd.DataFrame,
    experiment_name: str,
    description: str,
    feature_cols: List[str],
    params: Dict,
) -> Tuple[Dict, pd.DataFrame, CatBoostClassifier]:
    sub(f"EKSPERIMEN: {experiment_name}")
    print(f"  Deskripsi: {description}")
    print(f"  Jumlah fitur: {len(feature_cols)}")
    print(f"  Fitur: {feature_cols}")

    cat_features = get_cat_features(feature_cols, df)

    X_train, X_test, y_train, y_test, X_tr, X_val, y_tr, y_val = make_split(df, feature_cols)

    pool_tr = Pool(X_tr, y_tr, cat_features=cat_features)
    pool_val = Pool(X_val, y_val, cat_features=cat_features)
    pool_train = Pool(X_train, y_train, cat_features=cat_features)
    pool_test = Pool(X_test, y_test, cat_features=cat_features)

    start = time.time()
    model = CatBoostClassifier(**params)
    model.fit(pool_tr, eval_set=pool_val, plot=False)
    duration = time.time() - start

    # Prediksi train dan test.
    y_train_pred = model.predict(pool_train)
    y_train_prob = model.predict_proba(pool_train)[:, 1]

    y_test_pred = model.predict(pool_test)
    y_test_prob = model.predict_proba(pool_test)[:, 1]

    train_m = compute_metrics(y_train, y_train_pred, y_train_prob)
    test_m = compute_metrics(y_test, y_test_pred, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    fi_df = get_feature_importance_df(model, pool_test, feature_cols, experiment_name)
    diversity = summarize_feature_diversity(fi_df)

    best_iteration = model.get_best_iteration()
    tree_count = getattr(model, "tree_count_", None)

    result = {
        "experiment": experiment_name,
        "description": description,
        "n_features": len(feature_cols),
        "n_cat_features": len(cat_features),
        "n_num_features": len(feature_cols) - len(cat_features),
        "params": json.dumps(params, ensure_ascii=False),
        "best_iteration": best_iteration,
        "tree_count": tree_count,
        "duration_sec": round(duration, 4),

        # Train metrics
        "train_accuracy": train_m["accuracy"],
        "train_f1_tidak": train_m["f1_tidak"],
        "train_roc_auc": train_m["roc_auc"],

        # Test metrics
        "accuracy": test_m["accuracy"],
        "precision_tidak": test_m["precision_tidak"],
        "recall_tidak": test_m["recall_tidak"],
        "f1_tidak": test_m["f1_tidak"],
        "precision_layak": test_m["precision_layak"],
        "recall_layak": test_m["recall_layak"],
        "f1_layak": test_m["f1_layak"],
        "f1_macro": test_m["f1_macro"],
        "f1_weighted": test_m["f1_weighted"],
        "roc_auc": test_m["roc_auc"],

        # Gaps
        "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
        "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
        "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),

        # Confusion matrix
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,

        # Feature diversity
        **diversity,
    }

    # Skor seleksi: menjaga performa, menghargai diversity, menghukum dominasi top3.
    result["selection_score"] = (
        result["f1_tidak"] * 0.42
        + result["roc_auc"] * 0.23
        + result["accuracy"] * 0.15
        + result["feature_diversity_ratio"] * 0.15
        - result["top3_dominance_ratio"] * 0.05
    )

    # Simpan classification report.
    report = classification_report(
        y_test,
        y_test_pred,
        target_names=["Tidak Layak", "Layak"],
        digits=4,
        zero_division=0,
    )
    report_path = os.path.join(OUTPUT_DIR, f"REPORT_{experiment_name}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"  Accuracy       : {result['accuracy']:.4f}")
    print(f"  F1 Tidak Layak : {result['f1_tidak']:.4f}")
    print(f"  ROC-AUC        : {result['roc_auc']:.4f}")
    print(f"  Non-zero FI    : {result['nonzero_importance_features']}/{result['total_features']}")
    print(f"  Top3 dominance : {result['top3_dominance_ratio']:.4f}")
    print(f"  Score features : {result['score_feature_importance_ratio']:.4f}")

    return result, fi_df, model


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — DEFINISI EKSPERIMEN
# ══════════════════════════════════════════════════════════════════════════════

def define_experiments(df_base: pd.DataFrame, df_score: pd.DataFrame) -> List[Dict]:
    base_features, _, _ = identify_features(df_base)

    # Pastikan target, helper, dan skor komposit tidak masuk ke baseline.
    # Catatan: SCORE_FEATURES sekarang hanya berisi 4 skor, tanpa skor_kerentanan_total.
    base_features = [c for c in base_features if c not in SCORE_FEATURES]

    score_features_existing = [c for c in SCORE_FEATURES if c in df_score.columns]

    features_plus_scores = base_features + score_features_existing

    features_without_dinding_plus_scores = [
        c for c in base_features
        if c != "dinding"
    ] + score_features_existing

    features_without_top3_plus_scores = [
        c for c in base_features
        if c not in TOP3_DOMINANT_FEATURES
    ] + score_features_existing

    # Eksperimen pengganti total: fitur raw top3 diganti oleh skor komposit.
    # Ini mengurangi shortcut dari fitur mentah, tetapi informasi domainnya tetap masuk via skor.
    features_score_replacement = [
        c for c in base_features
        if c not in TOP3_DOMINANT_FEATURES
    ] + score_features_existing

    experiments = [
        {
            "name": "A_BASELINE_TRAINING_16",
            "description": "Model baseline yang mengikuti pipeline training awal: fitur bersih tanpa skor komposit.",
            "df": df_base,
            "features": base_features,
            "params": BASELINE_PARAMS,
        },
        {
            "name": "B_PLUS_4_SKOR_KOMPOSIT",
            "description": "Baseline + 4 skor komposit agar informasi fitur lemah ikut direpresentasikan.",
            "df": df_score,
            "features": features_plus_scores,
            "params": BASELINE_PARAMS,
        },
        {
            "name": "C_PLUS_4_SKOR_TANPA_DINDING",
            "description": "Menghapus fitur dinding mentah, tetapi informasi hunian tetap masuk melalui skor komposit.",
            "df": df_score,
            "features": features_without_dinding_plus_scores,
            "params": BASELINE_PARAMS,
        },
        {
            "name": "D_PLUS_4_SKOR_TANPA_TOP3_MENTAH",
            "description": "Menghapus dinding, tempat tinggal, dan kegunaan kenderaan mentah; informasi tetap lewat skor.",
            "df": df_score,
            "features": features_without_top3_plus_scores,
            "params": BASELINE_PARAMS,
        },
        {
            "name": "E_REGULARIZED_PLUS_4_SKOR",
            "description": "Model regularized + 4 skor komposit untuk mengurangi ketergantungan pada sedikit fitur dominan.",
            "df": df_score,
            "features": features_plus_scores,
            "params": REGULARIZED_PARAMS,
        },
        {
            "name": "F_REGULARIZED_4_SKOR_TANPA_TOP3_MENTAH",
            "description": "Regularized + 4 skor komposit tanpa top 3 fitur mentah. Uji model paling seimbang.",
            "df": df_score,
            "features": features_score_replacement,
            "params": REGULARIZED_PARAMS,
        },
    ]

    return experiments


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — PERBANDINGAN DENGAN OUTPUT TRAINING YANG SUDAH ADA
# ══════════════════════════════════════════════════════════════════════════════

def read_existing_training_metrics() -> Optional[pd.DataFrame]:
    """
    Membaca hasil evaluasi training lama jika file tersedia.
    Ini hanya pembanding eksternal, bukan syarat script berjalan.
    """
    candidates = [
        os.path.join(BASE_DIR, "outputs", "evaluasi", "E_metrik_test_set.csv"),
        os.path.join(os.getcwd(), "outputs", "evaluasi", "E_metrik_test_set.csv"),
    ]

    for path in candidates:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                if not df.empty:
                    df["source_file"] = path
                    return df
            except Exception:
                pass

    return None


def add_existing_training_comparison(results_df: pd.DataFrame) -> pd.DataFrame:
    existing = read_existing_training_metrics()
    if existing is None:
        return results_df

    row = existing.iloc[0]
    external_row = {
        "experiment": "TRAINING_EXISTING_EVALUASI_FILE",
        "description": "Metrik dari file evaluasi training yang sudah ada.",
        "n_features": np.nan,
        "n_cat_features": np.nan,
        "n_num_features": np.nan,
        "params": "-",
        "best_iteration": row.get("best_iteration", np.nan),
        "tree_count": np.nan,
        "duration_sec": np.nan,
        "train_accuracy": np.nan,
        "train_f1_tidak": np.nan,
        "train_roc_auc": np.nan,
        "accuracy": row.get("accuracy", np.nan),
        "precision_tidak": row.get("prec_tidak", np.nan),
        "recall_tidak": row.get("rec_tidak", np.nan),
        "f1_tidak": row.get("f1_tidak", np.nan),
        "precision_layak": row.get("prec_layak", np.nan),
        "recall_layak": row.get("rec_layak", np.nan),
        "f1_layak": row.get("f1_layak", np.nan),
        "f1_macro": row.get("f1_macro", np.nan),
        "f1_weighted": row.get("f1_weighted", np.nan),
        "roc_auc": row.get("roc_auc", np.nan),
        "gap_accuracy": np.nan,
        "gap_f1_tidak": np.nan,
        "gap_roc_auc": np.nan,
        "TN": row.get("TN", np.nan),
        "FP": row.get("FP", np.nan),
        "FN": row.get("FN", np.nan),
        "TP": row.get("TP", np.nan),
        "total_features": np.nan,
        "nonzero_importance_features": np.nan,
        "feature_diversity_ratio": np.nan,
        "top3_dominance_ratio": np.nan,
        "score_feature_importance_ratio": np.nan,
        "original_top3_importance_ratio": np.nan,
        "selection_score": np.nan,
    }

    out = pd.concat([results_df, pd.DataFrame([external_row])], ignore_index=True)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — VISUALISASI DAN PEMILIHAN MODEL
# ══════════════════════════════════════════════════════════════════════════════

def plot_metrics_comparison(results_df: pd.DataFrame) -> None:
    df_plot = results_df[~results_df["experiment"].eq("TRAINING_EXISTING_EVALUASI_FILE")].copy()

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(df_plot))
    w = 0.25

    ax.bar(x - w, df_plot["accuracy"], width=w, label="Accuracy", edgecolor="white")
    ax.bar(x, df_plot["f1_tidak"], width=w, label="F1 Tidak Layak", edgecolor="white")
    ax.bar(x + w, df_plot["roc_auc"], width=w, label="ROC-AUC", edgecolor="white")

    ax.axhline(0.85, linestyle="--", linewidth=1.5, label="Target 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["experiment"], rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Perbandingan Performa Model Eksperimen", fontweight="bold")
    ax.legend()

    for i, v in enumerate(df_plot["f1_tidak"]):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")

    save_fig(fig, "E1_perbandingan_metrik_model.png")


def plot_feature_diversity(results_df: pd.DataFrame) -> None:
    df_plot = results_df[~results_df["experiment"].eq("TRAINING_EXISTING_EVALUASI_FILE")].copy()

    fig, ax = plt.subplots(figsize=(13, 5))
    bars = ax.bar(
        df_plot["experiment"],
        df_plot["feature_diversity_ratio"],
        edgecolor="white",
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rasio Fitur dengan Importance > 0")
    ax.set_title("Feature Diversity: Seberapa Banyak Fitur Ikut Berkontribusi", fontweight="bold")
    ax.tick_params(axis="x", rotation=20)

    for bar, v, nz, total in zip(
        bars,
        df_plot["feature_diversity_ratio"],
        df_plot["nonzero_importance_features"],
        df_plot["total_features"],
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{int(nz)}/{int(total)}",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

    save_fig(fig, "E2_feature_diversity.png")


def plot_top3_dominance(results_df: pd.DataFrame) -> None:
    df_plot = results_df[~results_df["experiment"].eq("TRAINING_EXISTING_EVALUASI_FILE")].copy()

    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(df_plot))
    w = 0.35

    ax.bar(
        x - w / 2,
        df_plot["top3_dominance_ratio"],
        width=w,
        label="Dominasi Top 3 FI",
        edgecolor="white",
    )
    ax.bar(
        x + w / 2,
        df_plot["score_feature_importance_ratio"],
        width=w,
        label="Kontribusi Skor Komposit",
        edgecolor="white",
    )

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["experiment"], rotation=20, ha="right")
    ax.set_ylabel("Rasio terhadap total importance")
    ax.set_title("Dominasi Top 3 vs Kontribusi Skor Komposit", fontweight="bold")
    ax.legend()

    save_fig(fig, "E3_top3_dominance_vs_skor_komposit.png")


def plot_best_feature_importance(best_fi: pd.DataFrame, best_name: str) -> None:
    top = best_fi.head(15).sort_values("importance")

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top["feature"], top["importance"], edgecolor="white")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top Feature Importance — {best_name}", fontweight="bold")

    for bar, v in zip(bars, top["importance"]):
        ax.text(v + max(top["importance"]) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8)

    save_fig(fig, "E4_feature_importance_model_terpilih.png")


def select_best_model(results_df: pd.DataFrame) -> pd.Series:
    """
    Prioritas pemilihan:
    1. F1 Tidak Layak >= 0.85.
    2. Feature diversity lebih baik.
    3. Top3 dominance lebih rendah.
    4. Selection score lebih tinggi.

    Jika tidak ada yang memenuhi F1 >= 0.85,
    pilih selection_score tertinggi tetapi beri catatan.
    """
    df = results_df[~results_df["experiment"].eq("TRAINING_EXISTING_EVALUASI_FILE")].copy()

    eligible = df[df["f1_tidak"] >= 0.85].copy()

    if not eligible.empty:
        eligible = eligible.sort_values(
            by=[
                "feature_diversity_ratio",
                "top3_dominance_ratio",
                "f1_tidak",
                "roc_auc",
                "selection_score",
            ],
            ascending=[False, True, False, False, False],
        )
        return eligible.iloc[0]

    df = df.sort_values("selection_score", ascending=False)
    return df.iloc[0]


def save_candidate_model(
    model: CatBoostClassifier,
    best_row: pd.Series,
    feature_cols: List[str],
    cat_features: List[str],
    params: Dict,
) -> None:
    model_path = os.path.join(MODEL_CANDIDATE_DIR, "catboost_candidate_balanced.cbm")
    meta_path = os.path.join(MODEL_CANDIDATE_DIR, "candidate_balanced_metadata.pkl")

    model.save_model(model_path)

    meta = {
        "experiment": best_row["experiment"],
        "description": best_row["description"],
        "feature_cols": feature_cols,
        "cat_features": cat_features,
        "params": params,
        "metrics": best_row.to_dict(),
        "score_features": SCORE_FEATURES,
        "removed_leakage_cols": LEAKAGE_COLS,
        "removed_constant_cols": KONSTAN_COLS,
        "note": (
            "Model kandidat hasil eksperimen seimbang. "
            "Belum otomatis mengganti models/catboost_final.cbm."
        ),
    }

    joblib.dump(meta, meta_path)

    print(f"  [MODEL] Kandidat model disimpan -> {model_path}")
    print(f"  [META] Metadata kandidat disimpan -> {meta_path}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════

def write_final_summary(
    results_df: pd.DataFrame,
    all_fi_df: pd.DataFrame,
    best_row: pd.Series,
) -> None:
    sep("RINGKASAN AKHIR EKSPERIMEN MODEL SEIMBANG")

    baseline = results_df[results_df["experiment"] == "A_BASELINE_TRAINING_16"].iloc[0]

    lines = []
    lines.append("RINGKASAN AKHIR — EKSPERIMEN MODEL SEIMBANG")
    lines.append("=" * 82)
    lines.append("")
    lines.append("Tujuan:")
    lines.append("Membandingkan model training awal dengan model yang menggunakan skor komposit")
    lines.append("untuk melihat apakah fitur lain dapat ikut berkontribusi tanpa memasukkan fitur leakage.")
    lines.append("")
    lines.append("A. BASELINE TRAINING")
    lines.append("-" * 82)
    lines.append(f"Model baseline       : {baseline['experiment']}")
    lines.append(f"Accuracy             : {baseline['accuracy']:.4f}")
    lines.append(f"F1 Tidak Layak       : {baseline['f1_tidak']:.4f}")
    lines.append(f"ROC-AUC              : {baseline['roc_auc']:.4f}")
    lines.append(f"Non-zero FI          : {int(baseline['nonzero_importance_features'])}/{int(baseline['total_features'])}")
    lines.append(f"Top3 dominance ratio : {baseline['top3_dominance_ratio']:.4f}")
    lines.append("")
    lines.append("B. MODEL TERPILIH")
    lines.append("-" * 82)
    lines.append(f"Model terpilih       : {best_row['experiment']}")
    lines.append(f"Deskripsi            : {best_row['description']}")
    lines.append(f"Accuracy             : {best_row['accuracy']:.4f}")
    lines.append(f"F1 Tidak Layak       : {best_row['f1_tidak']:.4f}")
    lines.append(f"ROC-AUC              : {best_row['roc_auc']:.4f}")
    lines.append(f"Non-zero FI          : {int(best_row['nonzero_importance_features'])}/{int(best_row['total_features'])}")
    lines.append(f"Feature diversity    : {best_row['feature_diversity_ratio']:.4f}")
    lines.append(f"Top3 dominance ratio : {best_row['top3_dominance_ratio']:.4f}")
    lines.append(f"Score feature ratio  : {best_row['score_feature_importance_ratio']:.4f}")
    lines.append("")
    lines.append("C. PERBANDINGAN DENGAN BASELINE")
    lines.append("-" * 82)
    lines.append(f"Δ Accuracy           : {best_row['accuracy'] - baseline['accuracy']:+.4f}")
    lines.append(f"Δ F1 Tidak Layak     : {best_row['f1_tidak'] - baseline['f1_tidak']:+.4f}")
    lines.append(f"Δ ROC-AUC            : {best_row['roc_auc'] - baseline['roc_auc']:+.4f}")
    lines.append(f"Δ Feature diversity  : {best_row['feature_diversity_ratio'] - baseline['feature_diversity_ratio']:+.4f}")
    lines.append(f"Δ Top3 dominance     : {best_row['top3_dominance_ratio'] - baseline['top3_dominance_ratio']:+.4f}")
    lines.append("")
    lines.append("D. INTERPRETASI")
    lines.append("-" * 82)

    if best_row["f1_tidak"] >= 0.85:
        lines.append("Model terpilih masih memenuhi target F1 Tidak Layak >= 0.85.")
    else:
        lines.append("Model terpilih belum memenuhi target F1 Tidak Layak >= 0.85.")
        lines.append("Model ini hanya layak sebagai eksperimen pembanding, bukan pengganti final.")

    if best_row["feature_diversity_ratio"] > baseline["feature_diversity_ratio"]:
        lines.append("Feature diversity meningkat dibanding baseline.")
        lines.append("Artinya lebih banyak fitur ikut berkontribusi dalam model.")
    else:
        lines.append("Feature diversity tidak meningkat signifikan dibanding baseline.")

    if best_row["top3_dominance_ratio"] < baseline["top3_dominance_ratio"]:
        lines.append("Dominasi tiga fitur utama berkurang dibanding baseline.")
    else:
        lines.append("Dominasi tiga fitur utama belum berkurang dibanding baseline.")

    if best_row["score_feature_importance_ratio"] > 0:
        lines.append("Skor komposit memiliki kontribusi terhadap model.")
        lines.append("Ini menunjukkan fitur-fitur lemah dapat direpresentasikan melalui indikator gabungan.")
    else:
        lines.append("Skor komposit belum memberikan kontribusi berarti.")

    lines.append("")
    lines.append("E. CATATAN METODOLOGIS")
    lines.append("-" * 82)
    lines.append("Fitur leakage tidak dikembalikan ke model.")
    lines.append("Skor komposit dibuat dari fitur bersih dan logika domain, bukan dari target.")
    lines.append("skor_kerentanan_total tidak digunakan agar interpretasi tidak terlalu tumpang tindih.")
    lines.append("Model kandidat tidak otomatis mengganti model final.")
    lines.append("Jika ingin mengganti model final, lakukan evaluasi ulang, robustness, dan SHAP ulang.")
    lines.append("")
    lines.append("File output utama:")
    lines.append("- E1_comparison_metrics.csv")
    lines.append("- E2_feature_importance_all.csv")
    lines.append("- E3_feature_importance_top10.csv")
    lines.append("- E4_model_terpilih.json")
    lines.append("- candidate_model/catboost_candidate_balanced.cbm")

    summary_text = "\n".join(lines)

    print("\n" + summary_text)

    summary_path = os.path.join(OUTPUT_DIR, "E5_ringkasan_akhir_eksperimen_model_seimbang.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"\n  [TXT] Ringkasan disimpan -> {summary_path}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start_all = time.time()

    df_base = load_and_prepare_base_data()
    df_score = add_composite_scores(df_base)
    plot_score_distributions(df_score)

    experiments = define_experiments(df_base, df_score)

    results = []
    all_fi = []
    trained_models = {}
    experiment_feature_cols = {}
    experiment_cat_features = {}
    experiment_params = {}

    sep("BAGIAN 3 — TRAINING DAN EVALUASI SEMUA MODEL EKSPERIMEN")

    for exp in experiments:
        result, fi_df, model = train_evaluate_experiment(
            df=exp["df"],
            experiment_name=exp["name"],
            description=exp["description"],
            feature_cols=exp["features"],
            params=exp["params"],
        )

        results.append(result)
        all_fi.append(fi_df)
        trained_models[exp["name"]] = model
        experiment_feature_cols[exp["name"]] = exp["features"]
        experiment_cat_features[exp["name"]] = get_cat_features(exp["features"], exp["df"])
        experiment_params[exp["name"]] = exp["params"]

    results_df = pd.DataFrame(results)
    all_fi_df = pd.concat(all_fi, ignore_index=True)

    # Simpan hasil inti.
    results_path = os.path.join(OUTPUT_DIR, "E1_comparison_metrics.csv")
    fi_all_path = os.path.join(OUTPUT_DIR, "E2_feature_importance_all.csv")

    results_df.to_csv(results_path, index=False)
    all_fi_df.to_csv(fi_all_path, index=False)

    print(f"\n  [CSV] Perbandingan metrik -> {results_path}")
    print(f"  [CSV] Semua feature importance -> {fi_all_path}")

    # Top 10 FI per eksperimen.
    top10_fi_df = (
        all_fi_df.sort_values(["experiment", "rank"])
        .groupby("experiment")
        .head(10)
        .reset_index(drop=True)
    )
    top10_path = os.path.join(OUTPUT_DIR, "E3_feature_importance_top10.csv")
    top10_fi_df.to_csv(top10_path, index=False)
    print(f"  [CSV] Top 10 feature importance -> {top10_path}")

    # Tambahkan perbandingan dengan file training existing jika ada.
    results_with_external = add_existing_training_comparison(results_df)
    results_external_path = os.path.join(OUTPUT_DIR, "E1b_comparison_plus_existing_training_file.csv")
    results_with_external.to_csv(results_external_path, index=False)
    print(f"  [CSV] Perbandingan + training existing -> {results_external_path}")

    # Visualisasi.
    sep("BAGIAN 4 — VISUALISASI PERBANDINGAN")
    plot_metrics_comparison(results_df)
    plot_feature_diversity(results_df)
    plot_top3_dominance(results_df)

    # Pilih model kandidat.
    best_row = select_best_model(results_df)
    best_name = best_row["experiment"]
    best_model = trained_models[best_name]
    best_features = experiment_feature_cols[best_name]
    best_cat_features = experiment_cat_features[best_name]
    best_params = experiment_params[best_name]
    best_fi = all_fi_df[all_fi_df["experiment"] == best_name].copy()

    plot_best_feature_importance(best_fi, best_name)

    best_json_path = os.path.join(OUTPUT_DIR, "E4_model_terpilih.json")
    with open(best_json_path, "w", encoding="utf-8") as f:
        json.dump(best_row.to_dict(), f, ensure_ascii=False, indent=4)

    print(f"  [JSON] Model terpilih -> {best_json_path}")

    save_candidate_model(
        model=best_model,
        best_row=best_row,
        feature_cols=best_features,
        cat_features=best_cat_features,
        params=best_params,
    )

    # Ringkasan akhir.
    write_final_summary(results_df, all_fi_df, best_row)

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Durasi total  : {time.time() - start_all:.1f} detik")
    print("\n  Catatan:")
    print("  - Model kandidat belum otomatis mengganti models/catboost_final.cbm.")
    print("  - Jika kandidat lebih baik, jalankan evaluasi, robustness, dan SHAP ulang.")
    print("  - Jangan mengganti model final hanya karena grafik terlihat lebih ramai. Tolong.")


if __name__ == "__main__":
    main()
