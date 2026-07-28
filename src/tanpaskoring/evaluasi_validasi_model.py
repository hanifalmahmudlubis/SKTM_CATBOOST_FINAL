
"""
evaluasi_validasi_model_RAW22_PEMBANDING.py
===========================================

Evaluasi dan validasi model pembanding awal SKTM.

Tujuan:
    Mengevaluasi model pembanding yang memakai 21 variabel mentah secara langsung:
    - Dataset tetap: DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx
    - Tidak membuang gaji
    - Tidak membuang kolom konstan
    - Tidak memakai 4 skor komposit
    - CatBoost membaca fitur mentah, fitur kategorikal ditangani langsung oleh CatBoost

PENTING:
    Script ini hanya untuk PERBANDINGAN dengan model final 4 skor.
    Jangan menimpa model final 4 skor, karena nanti foldermu berubah jadi museum kekacauan.

Output:
    outputs/evaluasi_raw22/
"""

from __future__ import annotations

import os
import json
import time
import warnings
from typing import Any, Dict, List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
TARGET_COL = "status kelayakan"

MODEL_PATH = os.path.join("models_perbandingan_raw22", "catboost_raw21_pembanding.cbm")
METADATA_PATH = os.path.join("models_perbandingan_raw22", "model_metadata_raw21_pembanding.pkl")
TRAINING_META_PATH = os.path.join("outputs", "perbandingan_raw22", "pipeline_meta_raw21_pembanding.pkl")

OUTPUT_DIR = os.path.join("outputs", "evaluasi_raw22")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}
LABEL_NAMES = ["Tidak Layak (0)", "Layak (1)"]

RAW_21_FEATURES = [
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

LEAKAGE_RISK_FEATURES = [
    "gaji",
]

CONSTANT_RISK_FEATURES = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
K_FOLD = 5

# Jika laptop terasa seperti kipas angin patah, ubah range(1, 31) menjadi range(1, 11).
MULTI_RS = list(range(1, 31))

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

CB_PARAMS = {
    "iterations": 900,
    "learning_rate": 0.04,
    "depth": 3,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 80,
    "random_seed": RANDOM_STATE,
    "l2_leaf_reg": 10,
    "random_strength": 2,
    "rsm": 1.0,
    "verbose": False,
}

TARGET_METRIC = 0.85

C = {
    "biru": "#2980b9",
    "hijau": "#27ae60",
    "merah": "#e74c3c",
    "oranye": "#e67e22",
    "ungu": "#8e44ad",
    "abu": "#7f8c8d",
    "gelap": "#2c3e50",
    "terang": "#ecf0f1",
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
# BAGIAN 0B — UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str, width: int = 96) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def save_plot(fig, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return path


def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def save_simple_table_image(
    df: pd.DataFrame,
    filename: str,
    title: str,
    figsize: Tuple[float, float] = (13, 4.5),
    font_size: int = 8,
) -> str:
    show = df.copy().astype(str)
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title, fontweight="bold", pad=14)

    table = ax.table(
        cellText=show.values,
        colLabels=show.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.45)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor(C["biru"])
        else:
            cell.set_facecolor("#f8fafc" if row % 2 == 0 else "white")

    fig.tight_layout()
    return save_plot(fig, filename)


def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)


def safe_roc_auc(y_true, prob_layak) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, prob_layak)
    except Exception:
        return np.nan


def safe_log_loss(y_true, prob_layak) -> float:
    try:
        probs = np.vstack([1 - prob_layak, prob_layak]).T
        return log_loss(y_true, probs, labels=[0, 1])
    except Exception:
        return np.nan


def safe_brier(y_true, prob_layak) -> float:
    try:
        return brier_score_loss(y_true, prob_layak)
    except Exception:
        return np.nan


def safe_ap_tidak(y_true, prob_layak) -> float:
    try:
        prob_tidak = 1 - np.asarray(prob_layak, dtype=float)
        return average_precision_score(y_true, prob_tidak, pos_label=0)
    except Exception:
        return np.nan


def compute_metrics(y_true, y_pred, prob_layak) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    prob_layak = np.asarray(prob_layak).astype(float).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_tidak": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_tidak": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_tidak": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_layak": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_layak": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_layak": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(safe_roc_auc(y_true, prob_layak)),
        "average_precision_tidak": float(safe_ap_tidak(y_true, prob_layak)),
        "brier_score": float(safe_brier(y_true, prob_layak)),
        "log_loss": float(safe_log_loss(y_true, prob_layak)),
    }


def tune_threshold_f1_tidak(y_true, prob_layak) -> Tuple[float, float, pd.DataFrame]:
    rows = []
    best_thr = 0.50
    best_f1 = -1.0

    for thr in THRESHOLDS:
        pred = pred_from_threshold(prob_layak, thr)
        metrics = compute_metrics(y_true, pred, prob_layak)
        row = {"threshold": float(thr)}
        row.update(metrics)
        rows.append(row)

        if metrics["f1_tidak"] > best_f1:
            best_f1 = metrics["f1_tidak"]
            best_thr = float(thr)

    return best_thr, best_f1, pd.DataFrame(rows)


def get_cm_parts(y_true, y_pred) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    benar_tidak, salah_tidak_jadi_layak, salah_layak_jadi_tidak, benar_layak = [int(v) for v in cm.ravel()]
    return {
        "benar_tidak_layak": benar_tidak,
        "tidak_layak_salah_jadi_layak": salah_tidak_jadi_layak,
        "layak_salah_jadi_tidak_layak": salah_layak_jadi_tidak,
        "benar_layak": benar_layak,
        "cm": cm,
    }


def ensure_required_columns(df: pd.DataFrame) -> None:
    missing = [c for c in RAW_21_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))


def prepare_raw_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    X = df[RAW_21_FEATURES].copy()

    cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_features = [c for c in RAW_21_FEATURES if c not in cat_features]

    for col in cat_features:
        X[col] = X[col].fillna("__missing__").astype(str)

    for col in num_features:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        median = X[col].median()
        if pd.isna(median):
            median = 0.0
        X[col] = X[col].fillna(median)

    return X, cat_features, num_features


def cat_feature_indices(feature_cols: List[str], cat_features: List[str]) -> List[int]:
    return [feature_cols.index(c) for c in cat_features if c in feature_cols]


def make_pool(X: pd.DataFrame, y=None, cat_features: Optional[List[str]] = None) -> Pool:
    if cat_features is None:
        cat_features = []
    idx = cat_feature_indices(list(X.columns), cat_features)
    return Pool(X, y, cat_features=idx)


def train_catboost_raw(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cat_features: List[str],
    random_state: int = RANDOM_STATE,
    verbose: bool = False,
) -> CatBoostClassifier:
    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = 50 if verbose else False

    model = CatBoostClassifier(**params)
    model.fit(
        make_pool(X_tr, y_tr, cat_features),
        eval_set=make_pool(X_val, y_val, cat_features),
        plot=False,
    )
    return model


def train_eval_once(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cat_features: List[str],
    random_state: int,
) -> Dict[str, Any]:
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=random_state,
        stratify=y_train,
    )

    model = train_catboost_raw(X_tr, y_tr, X_val, y_val, cat_features, random_state, verbose=False)

    prob_val = model.predict_proba(make_pool(X_val, y_val, cat_features))[:, 1]
    best_thr, best_val_f1, _ = tune_threshold_f1_tidak(y_val, prob_val)

    prob_train = model.predict_proba(make_pool(X_train, y_train, cat_features))[:, 1]
    prob_test = model.predict_proba(make_pool(X_test, y_test, cat_features))[:, 1]

    pred_train = pred_from_threshold(prob_train, best_thr)
    pred_test = pred_from_threshold(prob_test, best_thr)

    train_metrics = compute_metrics(y_train, pred_train, prob_train)
    test_metrics = compute_metrics(y_test, pred_test, prob_test)

    return {
        "model": model,
        "threshold": best_thr,
        "best_val_f1_tidak": best_val_f1,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "prob_train": prob_train,
        "prob_test": prob_test,
        "pred_train": pred_train,
        "pred_test": pred_test,
        "best_iteration": model.get_best_iteration(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — DATA PREPARATION RAW 21
# ══════════════════════════════════════════════════════════════════════════════

def prepare_dataset_raw() -> Dict[str, Any]:
    sep("BAGIAN 1 — AUDIT PIPELINE DAN PERSIAPAN DATA RAW 21")

    if not os.path.exists(FILE_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {FILE_PATH}")

    df = pd.read_excel(FILE_PATH)
    n_rows_start = len(df)
    n_cols_start = df.shape[1]

    ensure_required_columns(df)

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    kategori_rows = []
    for col in RAW_21_FEATURES + [TARGET_COL]:
        if col in df.columns:
            for value, count in df[col].value_counts(dropna=False).items():
                kategori_rows.append({"kolom": col, "nilai": value, "jumlah": int(count)})
    pd.DataFrame(kategori_rows).to_csv(os.path.join(OUTPUT_DIR, "E0_audit_kategori_raw22.csv"), index=False)

    missing_df = df.isna().sum().reset_index()
    missing_df.columns = ["kolom", "jumlah_missing"]
    missing_df["pct_missing"] = (missing_df["jumlah_missing"] / len(df) * 100).round(4)
    missing_df.to_csv(os.path.join(OUTPUT_DIR, "E0_missing_value_raw22.csv"), index=False)

    duplicate_count = int(df.duplicated().sum())
    df[df.duplicated()].to_csv(os.path.join(OUTPUT_DIR, "E0_data_duplikat_raw22.csv"), index=False)

    # Supaya sebanding dengan model final, duplikat dihapus.
    # Bedanya: tidak ada fitur yang dibuang dan tidak ada skoring 4 skor.
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    n_rows_after_dup = len(df)

    constant_rows = []
    for col in RAW_21_FEATURES:
        nunique = df[col].nunique(dropna=False)
        if nunique <= 1:
            constant_rows.append({
                "kolom": col,
                "n_unique": int(nunique),
                "nilai_unik": ", ".join(map(str, df[col].dropna().unique().tolist())),
                "catatan": "Tetap dipakai pada model raw pembanding",
            })
    pd.DataFrame(constant_rows).to_csv(os.path.join(OUTPUT_DIR, "E0_kolom_konstan_tetap_dipakai_raw22.csv"), index=False)

    df["target"] = df[TARGET_COL].map(LABEL_MAP)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad))

    X, cat_features, num_features = prepare_raw_features(df)
    y = df["target"].copy()

    X.to_csv(os.path.join(OUTPUT_DIR, "E0_dataset_raw21_input_model.csv"), index=False)
    df[RAW_21_FEATURES + [TARGET_COL]].to_csv(os.path.join(OUTPUT_DIR, "E0_dataset_raw21_dengan_target.csv"), index=False)

    fitur_df = pd.DataFrame({
        "urutan": range(1, len(RAW_21_FEATURES) + 1),
        "feature": RAW_21_FEATURES,
        "tipe": ["kategorikal" if c in cat_features else "numerik" for c in RAW_21_FEATURES],
        "dipakai_model": "ya",
        "catatan": [
            "risiko leakage/proxy ekonomi" if c in LEAKAGE_RISK_FEATURES
            else "kolom konstan/tidak informatif tetapi tetap dipakai" if c in CONSTANT_RISK_FEATURES
            else "fitur mentah raw"
            for c in RAW_21_FEATURES
        ],
    })
    fitur_df.to_csv(os.path.join(OUTPUT_DIR, "E0_fitur_raw21_dipakai_model.csv"), index=False)

    audit_df = pd.DataFrame([{
        "dataset_file": FILE_PATH,
        "n_rows_start": n_rows_start,
        "n_cols_start": n_cols_start,
        "duplicate_count_removed": duplicate_count,
        "n_rows_after_duplicate_removal": n_rows_after_dup,
        "n_feature_model": len(RAW_21_FEATURES),
        "removed_features": "Tidak ada",
        "scoring": "Tidak ada",
        "cat_features": ", ".join(cat_features),
        "num_features": ", ".join(num_features),
        "leakage_warning": "gaji tetap dipakai untuk perbandingan",
        "constant_warning": "gaji untuk makan dan anggota keluarga penerima beasiswa tetap dipakai untuk perbandingan",
    }])
    audit_df.to_csv(os.path.join(OUTPUT_DIR, "E0_pipeline_audit_raw22.csv"), index=False)

    save_simple_table_image(
        pd.DataFrame([
            ["Dataset awal", f"{n_rows_start} baris × {n_cols_start} kolom", "21 variabel + target"],
            ["Duplikasi dihapus", f"{duplicate_count} baris", "Agar sebanding dengan model final"],
            ["Fitur dibuang", "Tidak ada", "Semua 21 variabel mentah tetap dipakai"],
            ["Fitur scoring", "Tidak ada", "Tidak ada 4 skor komposit"],
            ["Fitur risiko leakage", ", ".join(LEAKAGE_RISK_FEATURES), "Tetap dipakai untuk pembanding awal"],
            ["Kolom konstan", ", ".join(CONSTANT_RISK_FEATURES), "Tetap dipakai untuk pembanding awal"],
        ], columns=["Bagian", "Isi", "Keterangan"]),
        "E0_ringkasan_pipeline_raw22.png",
        "Ringkasan Pipeline Evaluasi Raw 21 Variabel",
        figsize=(14, 5),
        font_size=8,
    )

    print(f"\n  Dataset awal            : {n_rows_start} baris × {n_cols_start} kolom")
    print(f"  Duplikasi dihapus       : {duplicate_count}")
    print(f"  Data modeling           : {n_rows_after_dup}")
    print(f"  Fitur model             : 21 variabel mentah")
    print(f"  Fitur dibuang           : Tidak ada")
    print(f"  Scoring                 : Tidak ada")
    print(f"  Cat features            : {cat_features}")
    print(f"  Num features            : {num_features}")
    print(f"  Peringatan              : gaji tetap dipakai, raw model berisiko leakage/proxy.")

    return {
        "df": df,
        "X": X,
        "y": y,
        "cat_features": cat_features,
        "num_features": num_features,
        "audit": audit_df,
    }


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — LOAD MODEL RAW ATAU TRAIN ULANG
# ══════════════════════════════════════════════════════════════════════════════

def load_model_metadata_or_train_raw(data: Dict[str, Any]) -> Dict[str, Any]:
    sep("BAGIAN 2 — LOAD MODEL PEMBANDING RAW ATAU TRAIN ULANG")

    X = data["X"]
    y = data["y"]
    cat_features = data["cat_features"]

    metadata = None
    metadata_source = None
    for p in [METADATA_PATH, TRAINING_META_PATH]:
        if os.path.exists(p):
            try:
                metadata = joblib.load(p)
                metadata_source = p
                break
            except Exception as e:
                print(f"  [WARN] Gagal load metadata {p}: {e}")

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

    selected_threshold = 0.50
    if metadata is not None:
        selected_threshold = float(metadata.get("selected_threshold", 0.50))
        print(f"  Metadata ditemukan       : {metadata_source}")
        print(f"  Threshold metadata       : {selected_threshold:.2f}")
    else:
        print("  Metadata tidak ditemukan. Threshold akan dihitung ulang.")

    model = None
    model_source = None
    if os.path.exists(MODEL_PATH):
        try:
            model = CatBoostClassifier()
            model.load_model(MODEL_PATH)
            _ = model.predict_proba(make_pool(X_test.head(3), None, cat_features))
            model_source = MODEL_PATH
        except Exception as e:
            print(f"  [WARN] Model raw tidak kompatibel/gagal diload: {e}")
            model = None

    if model is None:
        print("  Model raw tidak tersedia. Melatih ulang model evaluasi raw.")
        model = train_catboost_raw(
            X_tr,
            y_tr,
            X_val,
            y_val,
            cat_features,
            RANDOM_STATE,
            verbose=True,
        )
        model_source = "retrained_in_evaluation_raw22"
        prob_val = model.predict_proba(make_pool(X_val, y_val, cat_features))[:, 1]
        selected_threshold, _, _ = tune_threshold_f1_tidak(y_val, prob_val)

    print(f"  Model source             : {model_source}")
    print(f"  Train full               : {len(X_train)}")
    print(f"  Train internal           : {len(X_tr)}")
    print(f"  Validasi internal        : {len(X_val)}")
    print(f"  Test hold-out            : {len(X_test)}")
    print(f"  Threshold final          : {selected_threshold:.2f}")
    print(f"  Fitur model              : {len(RAW_21_FEATURES)} variabel mentah")

    return {
        "model": model,
        "metadata": metadata,
        "metadata_source": metadata_source,
        "model_source": model_source,
        "selected_threshold": selected_threshold,
        "X": X,
        "y": y,
        "cat_features": cat_features,
        "num_features": data["num_features"],
        "X_train": X_train,
        "y_train": y_train,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — EVALUASI TEST SET
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_test_set_raw(bundle: Dict[str, Any]) -> Dict[str, Any]:
    sep("BAGIAN 3 — EVALUASI UTAMA TEST SET RAW 21")

    model = bundle["model"]
    threshold = bundle["selected_threshold"]
    cat_features = bundle["cat_features"]

    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    prob_train = model.predict_proba(make_pool(X_train, y_train, cat_features))[:, 1]
    prob_test = model.predict_proba(make_pool(X_test, y_test, cat_features))[:, 1]

    pred_train_default = pred_from_threshold(prob_train, 0.50)
    pred_test_default = pred_from_threshold(prob_test, 0.50)

    pred_train_tuned = pred_from_threshold(prob_train, threshold)
    pred_test_tuned = pred_from_threshold(prob_test, threshold)

    train_default = compute_metrics(y_train, pred_train_default, prob_train)
    test_default = compute_metrics(y_test, pred_test_default, prob_test)
    train_tuned = compute_metrics(y_train, pred_train_tuned, prob_train)
    test_tuned = compute_metrics(y_test, pred_test_tuned, prob_test)

    cm_parts = get_cm_parts(y_test, pred_test_tuned)

    rows = []
    for split_name, mode_name, metrics in [
        ("train", "default_0.50", train_default),
        ("test", "default_0.50", test_default),
        ("train", f"tuned_{threshold:.2f}", train_tuned),
        ("test", f"tuned_{threshold:.2f}", test_tuned),
    ]:
        row = {
            "split": split_name,
            "prediction_mode": mode_name,
            "threshold": 0.50 if "default" in mode_name else threshold,
        }
        row.update(metrics)
        if split_name == "test" and "tuned" in mode_name:
            row.update({k: v for k, v in cm_parts.items() if k != "cm"})
        rows.append(row)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "E1_metrik_test_set_dan_train_raw21.csv"), index=False)

    report_text = classification_report(
        y_test,
        pred_test_tuned,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )
    with open(os.path.join(OUTPUT_DIR, "E1_classification_report_test_tuned_raw21.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        y_test,
        pred_test_tuned,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report_dict).T.to_csv(os.path.join(OUTPUT_DIR, "E1_classification_report_test_tuned_raw21.csv"))

    print("\n  METRIK TEST SET — RAW 21 TUNED THRESHOLD")
    for k, v in test_tuned.items():
        print(f"    {k:<30}: {v:.4f}")

    print("\n  CONFUSION MATRIX TEST — labels [Tidak Layak=0, Layak=1]")
    print(f"    Benar Tidak Layak              : {cm_parts['benar_tidak_layak']}")
    print(f"    Tidak Layak salah jadi Layak   : {cm_parts['tidak_layak_salah_jadi_layak']}")
    print(f"    Layak salah jadi Tidak Layak   : {cm_parts['layak_salah_jadi_tidak_layak']}")
    print(f"    Benar Layak                    : {cm_parts['benar_layak']}")

    return {
        "prob_train": prob_train,
        "prob_test": prob_test,
        "pred_train_default": pred_train_default,
        "pred_test_default": pred_test_default,
        "pred_train_tuned": pred_train_tuned,
        "pred_test_tuned": pred_test_tuned,
        "train_default": train_default,
        "test_default": test_default,
        "train_tuned": train_tuned,
        "test_tuned": test_tuned,
        "cm": cm_parts["cm"],
        "cm_parts": cm_parts,
        "report_text": report_text,
    }


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — BASELINE DUMMY DAN THRESHOLD
# ══════════════════════════════════════════════════════════════════════════════

def baseline_dummy_raw(bundle: Dict[str, Any], eval_result: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 4 — BASELINE DUMMY CLASSIFIER RAW 21")

    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)

    pred_dummy = dummy.predict(X_test)
    prob_dummy = dummy.predict_proba(X_test)[:, 1]

    dummy_metrics = compute_metrics(y_test, pred_dummy, prob_dummy)
    dummy_cm = get_cm_parts(y_test, pred_dummy)

    row_model = {"model": "CatBoost_Raw21_Pembanding", **eval_result["test_tuned"]}
    row_model.update({k: v for k, v in eval_result["cm_parts"].items() if k != "cm"})

    row_dummy = {"model": "Dummy_most_frequent", **dummy_metrics}
    row_dummy.update({k: v for k, v in dummy_cm.items() if k != "cm"})

    out = pd.DataFrame([row_model, row_dummy])
    out.to_csv(os.path.join(OUTPUT_DIR, "E2_baseline_dummy_comparison_raw21.csv"), index=False)

    print(out[["model", "accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]].round(4).to_string(index=False))
    return out


def threshold_sensitivity_raw(bundle: Dict[str, Any]) -> Tuple[float, float, pd.DataFrame]:
    sep("BAGIAN 5 — THRESHOLD SENSITIVITY RAW 21")

    model = bundle["model"]
    cat_features = bundle["cat_features"]
    X_val = bundle["X_val"]
    y_val = bundle["y_val"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    prob_val = model.predict_proba(make_pool(X_val, y_val, cat_features))[:, 1]
    val_best_thr, val_best_f1, val_thr_df = tune_threshold_f1_tidak(y_val, prob_val)
    val_thr_df["source"] = "validation"

    prob_test = model.predict_proba(make_pool(X_test, y_test, cat_features))[:, 1]
    _, _, test_thr_df = tune_threshold_f1_tidak(y_test, prob_test)
    test_thr_df["source"] = "test_reference_only"

    out = pd.concat([val_thr_df, test_thr_df], ignore_index=True)
    out.to_csv(os.path.join(OUTPUT_DIR, "E3_threshold_sensitivity_raw21.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    val_df = out[out["source"] == "validation"]
    test_df = out[out["source"] == "test_reference_only"]

    ax.plot(val_df["threshold"], val_df["f1_tidak"], label="Validation F1 Tidak", linewidth=2, color=C["biru"])
    ax.plot(test_df["threshold"], test_df["f1_tidak"], label="Test F1 Tidak (referensi)", linewidth=2, color=C["merah"], alpha=0.8)
    ax.axvline(val_best_thr, linestyle="--", color=C["hijau"], label=f"Best Val Thr={val_best_thr:.2f}")
    ax.axhline(TARGET_METRIC, linestyle=":", color=C["abu"], label=f"Target {TARGET_METRIC:.2f}")
    ax.set_title("Threshold Sensitivity — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("Threshold P(Layak)")
    ax.set_ylabel("F1 Tidak Layak")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    save_plot(fig, "E3_threshold_sensitivity_raw21.png")

    print(f"  Best threshold validation : {val_best_thr:.2f}")
    print(f"  Best F1 Tidak validation  : {val_best_f1:.4f}")

    return val_best_thr, val_best_f1, out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — VISUALISASI UTAMA
# ══════════════════════════════════════════════════════════════════════════════

def plot_main_evaluation_raw(bundle: Dict[str, Any], eval_result: Dict[str, Any]) -> None:
    sep("BAGIAN 6 — VISUALISASI EVALUASI UTAMA RAW 21")

    y_test = bundle["y_test"]
    prob_test = eval_result["prob_test"]
    threshold = bundle["selected_threshold"]
    m = eval_result["test_tuned"]
    cm = eval_result["cm"]
    cm_parts = eval_result["cm_parts"]

    fig = plt.figure(figsize=(20, 14))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_title("Confusion Matrix\n(Test Set Tuned Raw 21)", fontweight="bold")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pred Tidak", "Pred Layak"])
    ax1.set_yticklabels(["True Tidak", "True Layak"])
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(gs[0, 1])
    labels = ["Precision", "Recall", "F1"]
    layak_vals = [m["precision_layak"], m["recall_layak"], m["f1_layak"]]
    tidak_vals = [m["precision_tidak"], m["recall_tidak"], m["f1_tidak"]]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax2.bar(x - w/2, layak_vals, width=w, color=C["hijau"], label="Layak", edgecolor="white")
    b2 = ax2.bar(x + w/2, tidak_vals, width=w, color=C["merah"], label="Tidak Layak", edgecolor="white")
    ax2.axhline(TARGET_METRIC, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIC:.2f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 1.15)
    ax2.set_title("Metrik per Kelas", fontweight="bold")
    ax2.legend(fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8, fontweight="bold")

    ax3 = fig.add_subplot(gs[0, 2])
    overall_labels = ["Accuracy", "ROC-AUC", "F1 Macro", "F1 Weighted", "F1 Tidak"]
    overall_vals = [m["accuracy"], m["roc_auc"], m["f1_macro"], m["f1_weighted"], m["f1_tidak"]]
    colors = [C["hijau"] if v >= TARGET_METRIC else C["oranye"] for v in overall_vals]
    bars = ax3.bar(overall_labels, overall_vals, color=colors, edgecolor="white")
    ax3.axhline(TARGET_METRIC, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIC:.2f}")
    ax3.set_ylim(0, 1.15)
    ax3.set_title("Metrik Keseluruhan", fontweight="bold")
    ax3.tick_params(axis="x", rotation=15)
    for bar, v in zip(bars, overall_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[1, 0])
    fpr, tpr, _ = roc_curve(y_test, prob_test)
    ax4.plot(fpr, tpr, color=C["biru"], linewidth=2.5, label=f"AUC={m['roc_auc']:.4f}")
    ax4.plot([0, 1], [0, 1], "--", color=C["abu"], label="Random")
    ax4.fill_between(fpr, tpr, alpha=0.1, color=C["biru"])
    ax4.set_title("ROC Curve", fontweight="bold")
    ax4.set_xlabel("False Positive Rate")
    ax4.set_ylabel("True Positive Rate")
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1.05)
    ax4.legend(fontsize=8)

    ax5 = fig.add_subplot(gs[1, 1])
    prob_tidak = 1 - prob_test
    prec, rec, _ = precision_recall_curve(y_test, prob_tidak, pos_label=0)
    ap = average_precision_score(y_test, prob_tidak, pos_label=0)
    baseline = (y_test == 0).mean()
    ax5.plot(rec, prec, color=C["merah"], linewidth=2.5, label=f"AP={ap:.4f}")
    ax5.axhline(baseline, linestyle="--", color=C["abu"], label=f"Baseline={baseline:.2f}")
    ax5.fill_between(rec, prec, alpha=0.1, color=C["merah"])
    ax5.set_title("Precision-Recall Curve\nKelas Tidak Layak", fontweight="bold")
    ax5.set_xlabel("Recall Tidak Layak")
    ax5.set_ylabel("Precision Tidak Layak")
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1.05)
    ax5.legend(fontsize=8)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.hist(prob_test[y_test == 1], bins=15, alpha=0.7, color=C["hijau"], edgecolor="white", label="Aktual Layak")
    ax6.hist(prob_test[y_test == 0], bins=15, alpha=0.7, color=C["merah"], edgecolor="white", label="Aktual Tidak Layak")
    ax6.axvline(threshold, linestyle="--", color="black", label=f"Threshold={threshold:.2f}")
    ax6.set_title("Distribusi Probabilitas P(Layak)", fontweight="bold")
    ax6.set_xlabel("P(Layak)")
    ax6.set_ylabel("Frekuensi")
    ax6.legend(fontsize=8)

    ax7 = fig.add_subplot(gs[2, 0])
    cm_labels = ["Benar\nTidak", "Tidak→\nLayak", "Layak→\nTidak", "Benar\nLayak"]
    cm_vals = [
        cm_parts["benar_tidak_layak"],
        cm_parts["tidak_layak_salah_jadi_layak"],
        cm_parts["layak_salah_jadi_tidak_layak"],
        cm_parts["benar_layak"],
    ]
    cm_colors = [C["hijau"], C["merah"], C["oranye"], C["hijau"]]
    bars = ax7.bar(cm_labels, cm_vals, color=cm_colors, edgecolor="white")
    ax7.set_title("Detail Kesalahan", fontweight="bold")
    ax7.set_ylabel("Jumlah")
    for bar, v in zip(bars, cm_vals):
        ax7.text(bar.get_x() + bar.get_width()/2, v + 0.3, str(v), ha="center", fontsize=11, fontweight="bold")

    ax8 = fig.add_subplot(gs[2, 1])
    heat = np.array([
        [m["precision_layak"], m["recall_layak"], m["f1_layak"]],
        [m["precision_tidak"], m["recall_tidak"], m["f1_tidak"]],
    ])
    im = ax8.imshow(heat, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax8.set_xticks([0, 1, 2])
    ax8.set_xticklabels(["Precision", "Recall", "F1"])
    ax8.set_yticks([0, 1])
    ax8.set_yticklabels(["Layak", "Tidak Layak"])
    for i in range(2):
        for j in range(3):
            v = heat[i, j]
            ax8.text(j, i, f"{v:.3f}", ha="center", va="center", fontweight="bold",
                     color="white" if v < 0.7 else "black")
    fig.colorbar(im, ax=ax8, shrink=0.85)
    ax8.set_title("Heatmap Metrik per Kelas", fontweight="bold")

    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis("off")
    all_pass = m["accuracy"] >= TARGET_METRIC and m["f1_tidak"] >= TARGET_METRIC and m["roc_auc"] >= TARGET_METRIC
    box_color = C["hijau"] if all_pass else C["oranye"]

    txt = (
        "RINGKASAN TEST SET RAW 21\n"
        "────────────────────────────\n\n"
        f"n test               : {len(y_test)}\n"
        f"Threshold            : {threshold:.2f}\n\n"
        f"Accuracy             : {m['accuracy']:.4f}\n"
        f"F1 Tidak Layak       : {m['f1_tidak']:.4f}\n"
        f"ROC-AUC              : {m['roc_auc']:.4f}\n"
        f"AP Tidak Layak       : {m['average_precision_tidak']:.4f}\n"
        f"Brier Score          : {m['brier_score']:.4f}\n"
        f"Log Loss             : {m['log_loss']:.4f}\n\n"
        f"Benar Tidak Layak    : {cm_parts['benar_tidak_layak']}\n"
        f"Tidak→Layak          : {cm_parts['tidak_layak_salah_jadi_layak']}\n"
        f"Layak→Tidak          : {cm_parts['layak_salah_jadi_tidak_layak']}\n"
        f"Benar Layak          : {cm_parts['benar_layak']}\n\n"
        f"Status utama         : {'LULUS' if all_pass else 'PERLU REVIEW'}\n\n"
        "Catatan: raw model masih memakai gaji."
    )
    ax9.text(0.04, 0.97, txt, transform=ax9.transAxes, va="top", fontsize=9,
             fontfamily="monospace", bbox=dict(boxstyle="round,pad=0.6",
                                               facecolor=box_color + "22",
                                               edgecolor=box_color,
                                               linewidth=2))

    fig.suptitle("Evaluasi Utama Model CatBoost Pembanding — Raw 21 Variabel", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_plot(fig, "E1_evaluasi_utama_raw21.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — K-FOLD DAN MULTI-RS
# ══════════════════════════════════════════════════════════════════════════════

def run_kfold_raw(data: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 7 — STRATIFIED K-FOLD CROSS-VALIDATION RAW 21")

    X = data["X"]
    y = data["y"]
    cat_features = data["cat_features"]

    skf = StratifiedKFold(n_splits=K_FOLD, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    print(f"  {'Fold':>4} {'n_train':>8} {'n_test':>7} {'Thr':>5} {'Acc':>7} {'F1 Tdk':>8} {'AUC':>8} {'Gap?':>8}")

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train_fold = X.iloc[train_idx].copy()
        X_test_fold = X.iloc[test_idx].copy()
        y_train_fold = y.iloc[train_idx].copy()
        y_test_fold = y.iloc[test_idx].copy()

        res = train_eval_once(
            X_train_fold,
            y_train_fold,
            X_test_fold,
            y_test_fold,
            cat_features,
            random_state=RANDOM_STATE + fold,
        )

        cm_parts = get_cm_parts(y_test_fold, res["pred_test"])
        gap_f1 = abs(res["train_metrics"]["f1_tidak"] - res["test_metrics"]["f1_tidak"])

        row = {
            "fold": fold,
            "n_train": len(y_train_fold),
            "n_test": len(y_test_fold),
            "n_tidak_test": int((y_test_fold == 0).sum()),
            "n_layak_test": int((y_test_fold == 1).sum()),
            "threshold": res["threshold"],
            "best_val_f1_tidak": res["best_val_f1_tidak"],
            **res["test_metrics"],
            "train_f1_tidak": res["train_metrics"]["f1_tidak"],
            "gap_f1_tidak": gap_f1,
            "best_iteration": res["best_iteration"],
        }
        row.update({k: v for k, v in cm_parts.items() if k != "cm"})
        rows.append(row)

        print(f"  {fold:>4} {len(y_train_fold):>8} {len(y_test_fold):>7} {res['threshold']:>5.2f} "
              f"{res['test_metrics']['accuracy']:>7.4f} {res['test_metrics']['f1_tidak']:>8.4f} "
              f"{res['test_metrics']['roc_auc']:>8.4f} {gap_f1:>8.4f}")

    df_folds = pd.DataFrame(rows)
    df_folds.to_csv(os.path.join(OUTPUT_DIR, "E4_kfold_per_fold_raw21.csv"), index=False)

    agg_rows = []
    for metric in [
        "accuracy",
        "f1_tidak",
        "roc_auc",
        "precision_tidak",
        "recall_tidak",
        "f1_layak",
        "f1_macro",
        "average_precision_tidak",
        "brier_score",
        "log_loss",
        "gap_f1_tidak",
    ]:
        vals = df_folds[metric]
        agg_rows.append({
            "metric": metric,
            "mean": vals.mean(),
            "std": vals.std(),
            "min": vals.min(),
            "max": vals.max(),
        })

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "E4_kfold_agregat_raw21.csv"), index=False)

    fig = plt.figure(figsize=(18, 11))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.30)
    x = np.arange(1, K_FOLD + 1)

    plot_metrics = [
        ("accuracy", "Accuracy", C["biru"]),
        ("f1_tidak", "F1 Tidak Layak", C["merah"]),
        ("roc_auc", "ROC-AUC", C["hijau"]),
        ("precision_tidak", "Precision Tidak", C["oranye"]),
        ("recall_tidak", "Recall Tidak", C["ungu"]),
        ("gap_f1_tidak", "Gap F1 Tidak", C["abu"]),
    ]

    for idx, (metric, title, color) in enumerate(plot_metrics):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        vals = df_folds[metric].values
        bars = ax.bar(x, vals, color=color, edgecolor="white", alpha=0.85)
        ax.axhline(vals.mean(), linestyle="--", color="black", label=f"Mean={vals.mean():.4f}")
        if metric != "gap_f1_tidak":
            ax.axhline(TARGET_METRIC, linestyle=":", color=C["abu"], label=f"Target={TARGET_METRIC:.2f}")
            ax.set_ylim(max(0, vals.min() - 0.1), 1.08)
        else:
            ax.set_ylim(0, max(0.15, vals.max() + 0.05))
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"F{i}" for i in x])
        ax.legend(fontsize=8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.3f}",
                    ha="center", fontsize=8, fontweight="bold")

    fig.suptitle("Stratified K-Fold Validation — Raw 21 Variabel", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, "E4_kfold_validation_raw21.png")

    print("\n  K-Fold aggregate:")
    print(agg_df.round(4).to_string(index=False))

    return df_folds, agg_df


def run_multi_rs_raw(data: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 8 — MULTI-RANDOM-STATE REPEATED HOLD-OUT RAW 21")

    X = data["X"]
    y = data["y"]
    cat_features = data["cat_features"]

    rows = []

    print(f"  {'RS':>4} {'Thr':>5} {'Acc':>7} {'F1 Tdk':>8} {'AUC':>8} {'Gap F1':>8}")

    for rs in MULTI_RS:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=rs,
            stratify=y,
        )

        res = train_eval_once(
            X_train,
            y_train,
            X_test,
            y_test,
            cat_features,
            random_state=rs,
        )

        cm_parts = get_cm_parts(y_test, res["pred_test"])
        gap_f1 = abs(res["train_metrics"]["f1_tidak"] - res["test_metrics"]["f1_tidak"])

        row = {
            "random_state": rs,
            "threshold": res["threshold"],
            "best_val_f1_tidak": res["best_val_f1_tidak"],
            **res["test_metrics"],
            "train_accuracy": res["train_metrics"]["accuracy"],
            "train_f1_tidak": res["train_metrics"]["f1_tidak"],
            "train_roc_auc": res["train_metrics"]["roc_auc"],
            "gap_accuracy": abs(res["train_metrics"]["accuracy"] - res["test_metrics"]["accuracy"]),
            "gap_f1_tidak": gap_f1,
            "gap_roc_auc": abs(res["train_metrics"]["roc_auc"] - res["test_metrics"]["roc_auc"]),
            "best_iteration": res["best_iteration"],
        }
        row.update({k: v for k, v in cm_parts.items() if k != "cm"})
        rows.append(row)

        print(f"  {rs:>4} {res['threshold']:>5.2f} {res['test_metrics']['accuracy']:>7.4f} "
              f"{res['test_metrics']['f1_tidak']:>8.4f} {res['test_metrics']['roc_auc']:>8.4f} {gap_f1:>8.4f}")

    detail_df = pd.DataFrame(rows)
    detail_df.to_csv(os.path.join(OUTPUT_DIR, "E5_multi_rs_detail_raw21.csv"), index=False)

    summary_rows = []
    for metric in [
        "accuracy",
        "f1_tidak",
        "roc_auc",
        "precision_tidak",
        "recall_tidak",
        "f1_layak",
        "f1_macro",
        "average_precision_tidak",
        "brier_score",
        "log_loss",
        "gap_accuracy",
        "gap_f1_tidak",
        "gap_roc_auc",
    ]:
        vals = detail_df[metric]
        summary_rows.append({
            "metric": metric,
            "mean": vals.mean(),
            "std": vals.std(),
            "min": vals.min(),
            "max": vals.max(),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "E5_multi_rs_summary_raw21.csv"), index=False)

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(detail_df["random_state"], detail_df["f1_tidak"], marker="o", linewidth=2, label="F1 Tidak")
    ax.plot(detail_df["random_state"], detail_df["roc_auc"], marker="s", linewidth=2, label="ROC-AUC")
    ax.plot(detail_df["random_state"], detail_df["accuracy"], marker="^", linewidth=2, label="Accuracy")
    ax.axhline(TARGET_METRIC, linestyle="--", color=C["abu"], label=f"Target={TARGET_METRIC:.2f}")
    ax.set_title("Multi-Random-State Stability — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("Random State")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    save_plot(fig, "E5_multi_rs_stability_raw21.png")

    print("\n  Multi-RS summary:")
    print(summary_df.round(4).to_string(index=False))

    return detail_df, summary_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — GAP, FEATURE IMPORTANCE, DAN PROBABILITAS
# ══════════════════════════════════════════════════════════════════════════════

def train_test_gap_raw(eval_result: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 9 — TRAIN-TEST GAP RAW 21")

    rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        train_v = eval_result["train_tuned"][metric]
        test_v = eval_result["test_tuned"][metric]
        gap = abs(train_v - test_v)
        status = "BAIK" if gap <= 0.05 else "PERLU REVIEW" if gap <= 0.10 else "TINGGI"
        rows.append({
            "metric": metric,
            "train": train_v,
            "test": test_v,
            "gap_abs": gap,
            "status": status,
        })

    gap_df = pd.DataFrame(rows)
    gap_df.to_csv(os.path.join(OUTPUT_DIR, "E6_train_test_gap_raw21.csv"), index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(gap_df))
    width = 0.35
    ax.bar(x - width/2, gap_df["train"], width, label="Train", color=C["biru"], edgecolor="white")
    ax.bar(x + width/2, gap_df["test"], width, label="Test", color=C["oranye"], edgecolor="white")
    ax.set_title("Train-Test Gap Analysis — Raw 21 Variabel", fontweight="bold")
    ax.set_ylabel("Nilai Metrik")
    ax.set_xticks(x)
    ax.set_xticklabels(gap_df["metric"], rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.legend()
    for i, row in gap_df.iterrows():
        ax.text(i, min(max(row["train"], row["test"]) + 0.025, 1.04),
                f"gap={row['gap_abs']:.3f}\n{row['status']}",
                ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, "E6_train_test_gap_raw21.png")

    print(gap_df.round(4).to_string(index=False))
    return gap_df


def feature_importance_raw(bundle: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 10 — FEATURE IMPORTANCE RAW 21")

    model = bundle["model"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    cat_features = bundle["cat_features"]

    fi = model.get_feature_importance(make_pool(X_test, y_test, cat_features), type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "feature": RAW_21_FEATURES,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total * 100 if total > 0 else 0.0
    fi_df["rank"] = np.arange(1, len(fi_df) + 1)
    fi_df["risk_note"] = fi_df["feature"].apply(
        lambda x: "leakage/proxy ekonomi" if x in LEAKAGE_RISK_FEATURES
        else "konstan/tidak informatif" if x in CONSTANT_RISK_FEATURES
        else ""
    )

    fi_df.to_csv(os.path.join(OUTPUT_DIR, "E7_feature_importance_raw21.csv"), index=False)

    top = fi_df.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = [C["merah"] if f in LEAKAGE_RISK_FEATURES else C["oranye"] if f in CONSTANT_RISK_FEATURES else C["biru"] for f in top["feature"]]
    ax.barh(top["feature"], top["importance"], color=colors, edgecolor="white")
    ax.set_title("Top Feature Importance — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("Importance")
    max_v = max(top["importance"].max(), 1e-6)
    for i, v in enumerate(top["importance"]):
        ax.text(v + max_v * 0.015, i, f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, "E7_feature_importance_raw21.png")

    print(fi_df.head(10).round(4).to_string(index=False))
    return fi_df


def probability_distribution_plot(bundle: Dict[str, Any], eval_result: Dict[str, Any]) -> None:
    y_test = bundle["y_test"]
    prob_test = eval_result["prob_test"]
    threshold = bundle["selected_threshold"]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hist(prob_test[y_test == 1], bins=15, alpha=0.65, color=C["hijau"], edgecolor="white", label="Aktual Layak")
    ax.hist(prob_test[y_test == 0], bins=15, alpha=0.65, color=C["merah"], edgecolor="white", label="Aktual Tidak Layak")
    ax.axvline(threshold, linestyle="--", color="black", linewidth=2, label=f"Threshold={threshold:.2f}")
    ax.set_title("Distribusi Probabilitas P(Layak) — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("P(Layak)")
    ax.set_ylabel("Frekuensi")
    ax.legend()
    fig.tight_layout()
    save_plot(fig, "E8_distribusi_probabilitas_raw21.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — RINGKASAN FINAL
# ══════════════════════════════════════════════════════════════════════════════

def final_summary_raw(
    data: Dict[str, Any],
    bundle: Dict[str, Any],
    eval_result: Dict[str, Any],
    dummy_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    kfold_agg: pd.DataFrame,
    multi_summary: pd.DataFrame,
    gap_df: pd.DataFrame,
    fi_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 11 — RINGKASAN FINAL EVALUASI RAW 21")

    m = eval_result["test_tuned"]
    threshold = bundle["selected_threshold"]

    def get_agg(df: pd.DataFrame, metric: str, col: str = "mean") -> float:
        hit = df[df["metric"] == metric]
        if hit.empty:
            return np.nan
        return float(hit.iloc[0][col])

    status_overall = "BAIK" if (
        m["accuracy"] >= TARGET_METRIC
        and m["f1_tidak"] >= TARGET_METRIC
        and m["roc_auc"] >= TARGET_METRIC
    ) else "PERLU REVIEW"

    leakage_in_top5 = any(f in LEAKAGE_RISK_FEATURES for f in fi_df.head(5)["feature"].tolist())

    lines = []
    lines.append("RINGKASAN EVALUASI MODEL PEMBANDING RAW 21 VARIABEL")
    lines.append("=" * 96)
    lines.append("")
    lines.append("A. TUJUAN")
    lines.append("-" * 96)
    lines.append("Evaluasi ini dibuat sebagai pembanding terhadap model final 4 skor.")
    lines.append("Model raw memakai 21 variabel mentah langsung tanpa menghapus fitur dan tanpa scoring komposit.")
    lines.append("Model ini bukan model final karena masih memakai fitur berisiko leakage/proxy seperti gaji.")
    lines.append("")
    lines.append("B. PIPELINE")
    lines.append("-" * 96)
    lines.append(f"Dataset                      : {FILE_PATH}")
    lines.append(f"Jumlah fitur model            : {len(RAW_21_FEATURES)} variabel mentah")
    lines.append("Fitur dibuang                 : Tidak ada")
    lines.append("Scoring 4 skor                : Tidak ada")
    lines.append(f"Fitur kategorikal             : {', '.join(data['cat_features'])}")
    lines.append(f"Fitur numerik                 : {', '.join(data['num_features']) if data['num_features'] else '-'}")
    lines.append(f"Model source                  : {bundle['model_source']}")
    lines.append(f"Metadata source               : {bundle['metadata_source']}")
    lines.append("")
    lines.append("C. HASIL TEST SET TUNED")
    lines.append("-" * 96)
    lines.append(f"Threshold                     : {threshold:.2f}")
    for key in [
        "accuracy",
        "precision_tidak",
        "recall_tidak",
        "f1_tidak",
        "precision_layak",
        "recall_layak",
        "f1_layak",
        "f1_macro",
        "f1_weighted",
        "roc_auc",
        "average_precision_tidak",
        "brier_score",
        "log_loss",
    ]:
        lines.append(f"{key:<30}: {m[key]:.4f}")
    lines.append("")
    lines.append("D. CONFUSION MATRIX")
    lines.append("-" * 96)
    cm_parts = eval_result["cm_parts"]
    lines.append(f"Benar Tidak Layak             : {cm_parts['benar_tidak_layak']}")
    lines.append(f"Tidak Layak salah jadi Layak  : {cm_parts['tidak_layak_salah_jadi_layak']}")
    lines.append(f"Layak salah jadi Tidak Layak  : {cm_parts['layak_salah_jadi_tidak_layak']}")
    lines.append(f"Benar Layak                   : {cm_parts['benar_layak']}")
    lines.append("")
    lines.append("E. K-FOLD DAN MULTI-RANDOM-STATE")
    lines.append("-" * 96)
    lines.append(f"KFold Accuracy mean           : {get_agg(kfold_agg, 'accuracy'):.4f}")
    lines.append(f"KFold F1 Tidak mean           : {get_agg(kfold_agg, 'f1_tidak'):.4f}")
    lines.append(f"KFold ROC-AUC mean            : {get_agg(kfold_agg, 'roc_auc'):.4f}")
    lines.append(f"Multi-RS Accuracy mean         : {get_agg(multi_summary, 'accuracy'):.4f}")
    lines.append(f"Multi-RS F1 Tidak mean         : {get_agg(multi_summary, 'f1_tidak'):.4f}")
    lines.append(f"Multi-RS ROC-AUC mean          : {get_agg(multi_summary, 'roc_auc'):.4f}")
    lines.append("")
    lines.append("F. FEATURE IMPORTANCE TOP 10")
    lines.append("-" * 96)
    for _, row in fi_df.head(10).iterrows():
        lines.append(
            f"{int(row['rank'])}. {row['feature']:<38} "
            f"importance={row['importance']:.4f} | pct={row['importance_pct']:.2f}% "
            f"{row['risk_note']}"
        )
    lines.append("")
    lines.append("G. STATUS DAN CATATAN")
    lines.append("-" * 96)
    lines.append(f"Status metrik utama            : {status_overall}")
    lines.append(f"Gaji muncul di top-5 FI         : {'YA' if leakage_in_top5 else 'TIDAK'}")
    lines.append("Catatan                         : Jika performa raw sangat tinggi, jangan langsung dianggap lebih baik.")
    lines.append("                                  Model raw masih memakai gaji dan kolom konstan, sehingga bisa mengalami leakage/proxy.")
    lines.append("                                  Model final 4 skor tetap lebih bersih secara metodologis.")
    lines.append("")
    lines.append("H. OUTPUT UTAMA")
    lines.append("-" * 96)
    output_files = [
        "E1_metrik_test_set_dan_train_raw21.csv",
        "E1_evaluasi_utama_raw21.png",
        "E2_baseline_dummy_comparison_raw21.csv",
        "E3_threshold_sensitivity_raw21.png",
        "E4_kfold_validation_raw21.png",
        "E5_multi_rs_stability_raw21.png",
        "E6_train_test_gap_raw21.png",
        "E7_feature_importance_raw21.png",
        "E8_distribusi_probabilitas_raw21.png",
        "Z_RINGKASAN_EVALUASI_RAW21_PEMBANDING.txt",
    ]
    for f in output_files:
        lines.append(f"- outputs/evaluasi_raw22/{f}")

    text = "\n".join(lines)
    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_EVALUASI_RAW21_PEMBANDING.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    summary_json = {
        "model_variant": "CatBoost RAW 21 Variabel Pembanding",
        "threshold": threshold,
        "test_metrics_tuned": m,
        "confusion_matrix_parts": {k: v for k, v in cm_parts.items() if k != "cm"},
        "kfold_accuracy_mean": get_agg(kfold_agg, "accuracy"),
        "kfold_f1_tidak_mean": get_agg(kfold_agg, "f1_tidak"),
        "kfold_roc_auc_mean": get_agg(kfold_agg, "roc_auc"),
        "multi_accuracy_mean": get_agg(multi_summary, "accuracy"),
        "multi_f1_tidak_mean": get_agg(multi_summary, "f1_tidak"),
        "multi_roc_auc_mean": get_agg(multi_summary, "roc_auc"),
        "top10_feature_importance": fi_df.head(10).to_dict(orient="records"),
        "leakage_warning": "Model raw memakai gaji. Hasil evaluasi perlu dibaca sebagai pembanding, bukan model final.",
    }
    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_EVALUASI_RAW21_PEMBANDING.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=4, default=str)

    print("\n" + text)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    start = time.time()

    data = prepare_dataset_raw()
    bundle = load_model_metadata_or_train_raw(data)

    eval_result = evaluate_test_set_raw(bundle)
    dummy_df = baseline_dummy_raw(bundle, eval_result)
    _, _, threshold_df = threshold_sensitivity_raw(bundle)
    plot_main_evaluation_raw(bundle, eval_result)

    kfold_detail, kfold_agg = run_kfold_raw(data)
    multi_detail, multi_summary = run_multi_rs_raw(data)

    gap_df = train_test_gap_raw(eval_result)
    fi_df = feature_importance_raw(bundle)
    probability_distribution_plot(bundle, eval_result)

    final_summary_raw(
        data=data,
        bundle=bundle,
        eval_result=eval_result,
        dummy_df=dummy_df,
        threshold_df=threshold_df,
        kfold_agg=kfold_agg,
        multi_summary=multi_summary,
        gap_df=gap_df,
        fi_df=fi_df,
    )

    sep("SELESAI")
    print(f"  Output evaluasi raw      : {OUTPUT_DIR}")
    print(f"  Durasi total             : {time.time() - start:.2f} detik")
    print("  Catatan                  : hasil raw dipakai untuk pembanding, bukan model final.")


if __name__ == "__main__":
    main()
