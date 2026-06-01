"""
test_ablation.py
================
Analisis kritis dominasi fitur untuk model CatBoost SKTM.

Tujuan:
1. Crosstab fitur dominan terhadap target untuk melihat apakah ada fitur yang
   terlalu "menentukan" status kelayakan.
2. Ablation test: melatih ulang model dengan menghapus fitur tertentu
   untuk melihat seberapa besar penurunan performa.
3. Permutation importance pada model final untuk menguji sensitivitas model
   terhadap pengacakan nilai fitur.

Jalankan dari root project:
    python src/test_ablation.py

Output:
    outputs/ablation/
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY & KONFIGURASI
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
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    make_scorer,
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Path project
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Jika file diletakkan di folder src/, base project adalah parent dari src.
# Jika file diletakkan di root, base project adalah folder file itu sendiri.
if os.path.basename(SCRIPT_DIR).lower() == "src":
    BASE_DIR = os.path.dirname(SCRIPT_DIR)
else:
    BASE_DIR = SCRIPT_DIR

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "ablation")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Konfigurasi dataset dan model
# ─────────────────────────────────────────────────────────────────────────────

DATA_FILENAME = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
MODEL_FILENAME = "catboost_final.cbm"
META_FILENAME = "model_metadata.pkl"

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

TOP_SHAP_FEATURES = [
    "dinding",
    "tempat tinggal",
    "kegunaan kenderaan",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20

CB_PARAMS = {
    "iterations": 500,
    "learning_rate": 0.1,
    "depth": 5,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 50,
    "random_seed": RANDOM_STATE,
    "verbose": False,
}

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


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — FUNGSI UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str) -> None:
    print("\n" + "═" * 78)
    print(f"  {title}")
    print("═" * 78)


def sub(title: str) -> None:
    print("\n" + "─" * 72)
    print(f"  {title}")
    print("─" * 72)


def find_existing_file(candidates: List[str], label: str) -> str:
    """
    Cari file dari beberapa kandidat path.
    Berguna supaya script tetap jalan walaupun dataset/model dipindah
    ke root project atau folder data/models.
    """
    for path in candidates:
        if os.path.exists(path):
            return path

    msg = f"[ERROR] {label} tidak ditemukan. Kandidat path:\n"
    msg += "\n".join([f"  - {p}" for p in candidates])
    raise FileNotFoundError(msg)


def save_fig(fig, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] Disimpan -> {path}")
    return path


def safe_drop(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    existing = [c for c in columns if c in df.columns]
    return df.drop(columns=existing)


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
        "f1_tidak_layak": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_layak": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def status_drop(drop_value: float) -> str:
    """
    Interpretasi sederhana untuk penurunan performa.
    Fokus utama: F1 kelas tidak layak.
    """
    if drop_value < 0.03:
        return "AMAN / pengaruh kecil"
    if drop_value < 0.08:
        return "CUKUP BERGANTUNG"
    return "SANGAT BERGANTUNG"


def load_metadata_if_available() -> Optional[dict]:
    candidates = [
        os.path.join(BASE_DIR, "models", META_FILENAME),
        os.path.join(BASE_DIR, META_FILENAME),
        os.path.join(BASE_DIR, "outputs", "training", "pipeline_meta.pkl"),
        os.path.join(os.getcwd(), "models", META_FILENAME),
        os.path.join(os.getcwd(), META_FILENAME),
    ]

    for path in candidates:
        if os.path.exists(path):
            try:
                meta = joblib.load(path)
                print(f"  [META] Metadata berhasil dibaca -> {path}")
                return meta
            except Exception as e:
                print(f"  [INFO] Metadata ditemukan tapi gagal dibaca: {path}")
                print(f"         Detail: {e}")

    print("  [INFO] Metadata tidak digunakan. Split akan dibuat ulang dari dataset.")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — LOAD & CLEAN DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_data() -> pd.DataFrame:
    sep("BAGIAN 1 — LOAD DATASET & CLEANING")

    data_path = find_existing_file(
        candidates=[
            os.path.join(BASE_DIR, "data", DATA_FILENAME),
            os.path.join(BASE_DIR, DATA_FILENAME),
            os.path.join(os.getcwd(), "data", DATA_FILENAME),
            os.path.join(os.getcwd(), DATA_FILENAME),
        ],
        label="Dataset Excel",
    )

    print(f"  Dataset dibaca dari: {data_path}")

    df = pd.read_excel(data_path)
    print(f"  Dataset awal: {df.shape[0]} baris × {df.shape[1]} kolom")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan di dataset.")

    # Hapus kolom konstan dan leakage, sama seperti training.py
    df = safe_drop(df, KONSTAN_COLS)
    df = safe_drop(df, LEAKAGE_COLS)

    df["target"] = df[TARGET_COL].map(LABEL_MAP)

    if df["target"].isna().any():
        bad_values = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError(
            f"Target mengandung nilai yang tidak sesuai LABEL_MAP: {bad_values}"
        )

    print(f"  Dataset bersih: {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"  Kolom konstan dihapus : {[c for c in KONSTAN_COLS if c not in df.columns]}")
    print(f"  Kolom leakage dihapus : {[c for c in LEAKAGE_COLS if c not in df.columns]}")

    feature_cols, cat_features, num_features = identify_features(df)
    print(f"  Fitur aktif: {len(feature_cols)}")
    print(f"  Fitur kategorikal: {len(cat_features)}")
    print(f"  Fitur numerik: {len(num_features)}")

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
# TES 1 — CROSSTAB FITUR DOMINAN TERHADAP TARGET
# ══════════════════════════════════════════════════════════════════════════════

def run_crosstab_analysis(df: pd.DataFrame) -> pd.DataFrame:
    sep("TES 1 — CROSSTAB FITUR DOMINAN TERHADAP TARGET")

    records = []

    for feature in TOP_SHAP_FEATURES:
        if feature not in df.columns:
            print(f"  [SKIP] Fitur '{feature}' tidak ditemukan.")
            continue

        sub(f"Crosstab: {feature}")

        ct_count = pd.crosstab(df[feature], df[TARGET_COL])
        ct_pct = pd.crosstab(df[feature], df[TARGET_COL], normalize="index") * 100

        # Pastikan kolom target lengkap
        for col in ["layak", "tidak layak"]:
            if col not in ct_count.columns:
                ct_count[col] = 0
            if col not in ct_pct.columns:
                ct_pct[col] = 0.0

        ct_count = ct_count[["layak", "tidak layak"]]
        ct_pct = ct_pct[["layak", "tidak layak"]]

        print("\n  Jumlah data:")
        print(ct_count.to_string())

        print("\n  Persentase per kategori:")
        print(ct_pct.round(2).to_string())

        count_path = os.path.join(OUTPUT_DIR, f"C1_crosstab_count_{feature.replace(' ', '_')}.csv")
        pct_path = os.path.join(OUTPUT_DIR, f"C2_crosstab_pct_{feature.replace(' ', '_')}.csv")

        ct_count.to_csv(count_path)
        ct_pct.round(4).to_csv(pct_path)

        print(f"\n  [CSV] Count -> {count_path}")
        print(f"  [CSV] Pct   -> {pct_path}")

        # Ringkasan dominasi per kategori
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
                "category": category,
                "n_total_category": int(ct_count.loc[category].sum()),
                "pct_layak": round(layak_pct, 2),
                "pct_tidak_layak": round(tidak_pct, 2),
                "dominant_class": dominant_class,
                "dominant_pct": round(dominant_pct, 2),
                "dominance_status": risk,
            })

        # Plot stacked bar persentase
        fig, ax = plt.subplots(figsize=(10, 5))
        ct_pct[["layak", "tidak layak"]].plot(
            kind="bar",
            stacked=True,
            ax=ax,
            edgecolor="white",
        )
        ax.set_title(f"Crosstab Persentase {feature} terhadap Status Kelayakan", fontweight="bold")
        ax.set_xlabel(feature)
        ax.set_ylabel("Persentase (%)")
        ax.legend(title="Status")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=20)
        save_fig(fig, f"C3_crosstab_pct_{feature.replace(' ', '_')}.png")

    df_summary = pd.DataFrame(records)
    summary_path = os.path.join(OUTPUT_DIR, "C4_crosstab_dominance_summary.csv")
    df_summary.to_csv(summary_path, index=False)

    print(f"\n  [CSV] Ringkasan dominasi crosstab -> {summary_path}")

    return df_summary


# ══════════════════════════════════════════════════════════════════════════════
# TES 2 — ABLATION TEST
# ══════════════════════════════════════════════════════════════════════════════

def train_eval_model(df: pd.DataFrame, experiment_name: str, drop_cols: Optional[List[str]] = None) -> Dict:
    if drop_cols is None:
        drop_cols = []

    (
        X, y,
        X_train, X_test, y_train, y_test,
        X_tr, X_val, y_tr, y_val,
        feature_cols, cat_features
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

    cm = confusion_matrix(y_test, y_test_pred)
    TN, FP = int(cm[0, 0]), int(cm[0, 1])
    FN, TP = int(cm[1, 0]), int(cm[1, 1])

    return {
        "experiment": experiment_name,
        "drop_cols": ", ".join(drop_cols) if drop_cols else "-",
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
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
    }


def run_ablation_test(df: pd.DataFrame) -> pd.DataFrame:
    sep("TES 2 — ABLATION TEST FITUR DOMINAN")

    experiments = [
        ("FULL_MODEL", []),
        ("TANPA_DINDING", ["dinding"]),
        ("TANPA_TEMPAT_TINGGAL", ["tempat tinggal"]),
        ("TANPA_KEGUNAAN_KENDERAAN", ["kegunaan kenderaan"]),
        ("TANPA_TOP3_SHAP", TOP_SHAP_FEATURES),
    ]

    records = []
    start = time.time()

    for name, drop_cols in experiments:
        sub(f"Training eksperimen: {name}")
        print(f"  Fitur dihapus: {drop_cols if drop_cols else 'Tidak ada'}")

        result = train_eval_model(df, name, drop_cols=drop_cols)
        records.append(result)

        print(f"  Accuracy Test       : {result['test_accuracy']:.4f}")
        print(f"  F1 Tidak Layak Test : {result['test_f1_tidak_layak']:.4f}")
        print(f"  ROC-AUC Test        : {result['test_roc_auc']:.4f}")
        print(f"  Gap F1 Tidak Layak  : {result['gap_f1_tidak_layak']:.4f}")

    df_ablation = pd.DataFrame(records)

    # Hitung drop terhadap full model
    full = df_ablation[df_ablation["experiment"] == "FULL_MODEL"].iloc[0]

    df_ablation["drop_accuracy_vs_full"] = full["test_accuracy"] - df_ablation["test_accuracy"]
    df_ablation["drop_f1_tidak_vs_full"] = full["test_f1_tidak_layak"] - df_ablation["test_f1_tidak_layak"]
    df_ablation["drop_roc_auc_vs_full"] = full["test_roc_auc"] - df_ablation["test_roc_auc"]

    df_ablation["dependency_status_by_f1_drop"] = df_ablation["drop_f1_tidak_vs_full"].apply(status_drop)

    path = os.path.join(OUTPUT_DIR, "A1_ablation_results.csv")
    df_ablation.to_csv(path, index=False)
    print(f"\n  [CSV] Hasil ablation -> {path}")

    # Plot penurunan F1 tidak layak
    plot_df = df_ablation[df_ablation["experiment"] != "FULL_MODEL"].copy()

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(
        plot_df["experiment"],
        plot_df["drop_f1_tidak_vs_full"],
        edgecolor="white",
    )
    ax.axhline(0.03, linestyle="--", linewidth=1.5, label="Batas kecil 0.03")
    ax.axhline(0.08, linestyle="--", linewidth=1.5, label="Batas besar 0.08")
    ax.set_title("Ablation Test — Penurunan F1 Tidak Layak terhadap Full Model", fontweight="bold")
    ax.set_xlabel("Eksperimen")
    ax.set_ylabel("Drop F1 Tidak Layak")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()

    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.005,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    save_fig(fig, "A2_ablation_drop_f1_tidak_layak.png")

    # Plot metrik test semua eksperimen
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df_ablation))
    w = 0.25

    ax.bar(x - w, df_ablation["test_accuracy"], width=w, label="Accuracy", edgecolor="white")
    ax.bar(x, df_ablation["test_f1_tidak_layak"], width=w, label="F1 Tidak Layak", edgecolor="white")
    ax.bar(x + w, df_ablation["test_roc_auc"], width=w, label="ROC-AUC", edgecolor="white")

    ax.axhline(0.85, linestyle="--", linewidth=1.5, label="Target 0.85")
    ax.set_title("Perbandingan Performa Test Set pada Setiap Ablation", fontweight="bold")
    ax.set_xlabel("Eksperimen")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(df_ablation["experiment"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()

    save_fig(fig, "A3_ablation_metric_comparison.png")

    print(f"  Durasi ablation test: {time.time() - start:.1f} detik")

    return df_ablation


# ══════════════════════════════════════════════════════════════════════════════
# TES 3 — PERMUTATION IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def load_final_model() -> Optional[CatBoostClassifier]:
    candidates = [
        os.path.join(BASE_DIR, "models", MODEL_FILENAME),
        os.path.join(BASE_DIR, MODEL_FILENAME),
        os.path.join(BASE_DIR, "outputs", "training", "catboost_model.cbm"),
        os.path.join(os.getcwd(), "models", MODEL_FILENAME),
        os.path.join(os.getcwd(), MODEL_FILENAME),
    ]

    for path in candidates:
        if os.path.exists(path):
            try:
                model = CatBoostClassifier()
                model.load_model(path)
                print(f"  [MODEL] Model final berhasil dibaca -> {path}")
                return model
            except Exception as e:
                print(f"  [INFO] Model ditemukan tapi gagal dibaca: {path}")
                print(f"         Detail: {e}")

    print("  [WARNING] Model final .cbm tidak ditemukan.")
    print("            Permutation importance akan memakai model full yang dilatih ulang.")
    return None


def train_full_model_for_permutation(df: pd.DataFrame):
    (
        X, y,
        X_train, X_test, y_train, y_test,
        X_tr, X_val, y_tr, y_val,
        feature_cols, cat_features
    ) = make_split(df, drop_cols=[])

    model = CatBoostClassifier(**CB_PARAMS)
    model.fit(
        Pool(X_tr, y_tr, cat_features=cat_features),
        eval_set=Pool(X_val, y_val, cat_features=cat_features),
        plot=False,
    )

    return model, X_test, y_test, feature_cols, cat_features


def run_permutation_importance_test(df: pd.DataFrame) -> pd.DataFrame:
    sep("TES 3 — PERMUTATION IMPORTANCE MODEL FINAL")

    (
        X, y,
        X_train, X_test, y_train, y_test,
        X_tr, X_val, y_tr, y_val,
        feature_cols, cat_features
    ) = make_split(df, drop_cols=[])

    model = load_final_model()

    if model is None:
        model, X_test, y_test, feature_cols, cat_features = train_full_model_for_permutation(df)

    # Skor dasar sebelum permutation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    base_accuracy = accuracy_score(y_test, y_pred)
    base_f1_tidak = f1_score(y_test, y_pred, pos_label=0, zero_division=0)
    base_roc_auc = roc_auc_score(y_test, y_prob)

    print(f"\n  Skor dasar model final pada test set:")
    print(f"    Accuracy       : {base_accuracy:.4f}")
    print(f"    F1 Tidak Layak : {base_f1_tidak:.4f}")
    print(f"    ROC-AUC        : {base_roc_auc:.4f}")

    # Permutation importance untuk F1 kelas tidak layak
    f1_tidak_scorer = make_scorer(
        f1_score,
        pos_label=0,
        zero_division=0,
    )

    print("\n  Menghitung permutation importance...")
    print("  Catatan: n_repeats=10. Jika agak lama, itu normal. Mesin juga butuh mengeluh.")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=f1_tidak_scorer,
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    df_perm = pd.DataFrame({
        "feature": feature_cols,
        "importance_mean_f1_tidak": result.importances_mean,
        "importance_std_f1_tidak": result.importances_std,
    }).sort_values("importance_mean_f1_tidak", ascending=False)

    df_perm["rank"] = range(1, len(df_perm) + 1)

    # Tandai top SHAP features
    df_perm["is_top_shap_feature"] = df_perm["feature"].isin(TOP_SHAP_FEATURES)

    path = os.path.join(OUTPUT_DIR, "P1_permutation_importance_f1_tidak_layak.csv")
    df_perm.to_csv(path, index=False)
    print(f"\n  [CSV] Permutation importance -> {path}")

    print("\n  Top 10 permutation importance:")
    print(df_perm.head(10).to_string(index=False))

    # Plot top 15
    top_plot = df_perm.head(15).sort_values("importance_mean_f1_tidak", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(
        top_plot["feature"],
        top_plot["importance_mean_f1_tidak"],
        xerr=top_plot["importance_std_f1_tidak"],
        edgecolor="white",
    )
    ax.axvline(0, linewidth=1)
    ax.set_title("Permutation Importance — Dampak Pengacakan Fitur terhadap F1 Tidak Layak", fontweight="bold")
    ax.set_xlabel("Penurunan skor F1 Tidak Layak saat fitur diacak")
    ax.set_ylabel("Fitur")

    save_fig(fig, "P2_permutation_importance_f1_tidak_layak.png")

    # Simpan base scores
    base_scores = {
        "base_accuracy": base_accuracy,
        "base_f1_tidak_layak": base_f1_tidak,
        "base_roc_auc": base_roc_auc,
    }

    with open(os.path.join(OUTPUT_DIR, "P0_permutation_base_scores.json"), "w", encoding="utf-8") as f:
        json.dump(base_scores, f, indent=4)

    return df_perm


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN AKHIR — RINGKASAN OTOMATIS
# ══════════════════════════════════════════════════════════════════════════════

def write_final_summary(
    crosstab_summary: pd.DataFrame,
    ablation_results: pd.DataFrame,
    permutation_results: pd.DataFrame,
) -> str:
    sep("RINGKASAN AKHIR — FEATURE DEPENDENCY / SHORTCUT CHECK")

    lines = []
    lines.append("RINGKASAN AKHIR — FEATURE DEPENDENCY / SHORTCUT CHECK")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Tujuan analisis:")
    lines.append("Menguji apakah model terlalu bergantung pada fitur dominan SHAP,")
    lines.append("terutama dinding, tempat tinggal, dan kegunaan kenderaan.")
    lines.append("")

    lines.append("A. CROSSTAB FITUR DOMINAN")
    lines.append("-" * 78)

    if crosstab_summary.empty:
        lines.append("Tidak ada hasil crosstab yang tersedia.")
    else:
        for feature in TOP_SHAP_FEATURES:
            dff = crosstab_summary[crosstab_summary["feature"] == feature]
            if dff.empty:
                continue

            max_row = dff.sort_values("dominant_pct", ascending=False).iloc[0]
            lines.append(
                f"{feature}: kategori paling dominan = '{max_row['category']}' "
                f"→ {max_row['dominant_class']} ({max_row['dominant_pct']:.2f}%) "
                f"[{max_row['dominance_status']}]"
            )

    lines.append("")
    lines.append("B. ABLATION TEST")
    lines.append("-" * 78)

    full = ablation_results[ablation_results["experiment"] == "FULL_MODEL"].iloc[0]
    lines.append(
        f"Full model: Accuracy={full['test_accuracy']:.4f}, "
        f"F1 Tidak Layak={full['test_f1_tidak_layak']:.4f}, "
        f"ROC-AUC={full['test_roc_auc']:.4f}"
    )

    for _, row in ablation_results[ablation_results["experiment"] != "FULL_MODEL"].iterrows():
        lines.append(
            f"{row['experiment']}: "
            f"F1={row['test_f1_tidak_layak']:.4f}, "
            f"drop F1={row['drop_f1_tidak_vs_full']:.4f} "
            f"[{row['dependency_status_by_f1_drop']}]"
        )

    lines.append("")
    lines.append("C. PERMUTATION IMPORTANCE")
    lines.append("-" * 78)

    for _, row in permutation_results.head(5).iterrows():
        marker = "TOP_SHAP" if row["is_top_shap_feature"] else "-"
        lines.append(
            f"Rank {int(row['rank'])}: {row['feature']} "
            f"importance={row['importance_mean_f1_tidak']:.4f} ± "
            f"{row['importance_std_f1_tidak']:.4f} [{marker}]"
        )

    lines.append("")
    lines.append("D. INTERPRETASI KRITIS")
    lines.append("-" * 78)

    # Interpretasi berdasarkan drop TANPA_DINDING dan TANPA_TOP3_SHAP
    row_dinding = ablation_results[ablation_results["experiment"] == "TANPA_DINDING"]
    row_top3 = ablation_results[ablation_results["experiment"] == "TANPA_TOP3_SHAP"]

    if not row_dinding.empty:
        drop_dinding = float(row_dinding.iloc[0]["drop_f1_tidak_vs_full"])
        if drop_dinding < 0.03:
            lines.append(
                "Penghapusan fitur dinding hanya menurunkan F1 Tidak Layak secara kecil. "
                "Ini menunjukkan model tidak terlalu bergantung pada dinding saja."
            )
        elif drop_dinding < 0.08:
            lines.append(
                "Penghapusan fitur dinding menyebabkan penurunan F1 Tidak Layak sedang. "
                "Model cukup bergantung pada dinding, sehingga perlu dijelaskan sebagai indikator kondisi rumah."
            )
        else:
            lines.append(
                "Penghapusan fitur dinding menyebabkan penurunan F1 Tidak Layak besar. "
                "Ini indikasi model sangat bergantung pada dinding dan berpotensi melakukan shortcut learning."
            )

    if not row_top3.empty:
        drop_top3 = float(row_top3.iloc[0]["drop_f1_tidak_vs_full"])
        if drop_top3 < 0.08:
            lines.append(
                "Penghapusan tiga fitur utama SHAP tidak menghancurkan performa model. "
                "Artinya fitur lain masih memberi kontribusi tambahan."
            )
        else:
            lines.append(
                "Penghapusan tiga fitur utama SHAP menurunkan performa secara besar. "
                "Model sangat mengandalkan fitur-fitur dominan tersebut; ini perlu dibahas secara kritis."
            )

    lines.append("")
    lines.append("E. OUTPUT FILE")
    lines.append("-" * 78)
    lines.append("C1/C2/C3/C4 = hasil crosstab.")
    lines.append("A1/A2/A3    = hasil ablation test.")
    lines.append("P1/P2       = hasil permutation importance.")
    lines.append("")
    lines.append("Catatan:")
    lines.append("Hasil ini bukan untuk mengganti model final .cbm.")
    lines.append("Hasil ini digunakan untuk mendukung pembahasan SHAP dan audit dominasi fitur.")

    summary_text = "\n".join(lines)

    print("\n" + summary_text)

    path = os.path.join(OUTPUT_DIR, "Z_ringkasan_feature_dependency_check.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"\n  [TXT] Ringkasan akhir disimpan -> {path}")

    return path


def main():
    start_all = time.time()

    df = load_clean_data()

    # Metadata tidak wajib, tapi dicoba dibaca untuk dokumentasi.
    load_metadata_if_available()

    crosstab_summary = run_crosstab_analysis(df)
    ablation_results = run_ablation_test(df)
    permutation_results = run_permutation_importance_test(df)

    write_final_summary(
        crosstab_summary=crosstab_summary,
        ablation_results=ablation_results,
        permutation_results=permutation_results,
    )

    print("\n" + "═" * 78)
    print("  SELESAI — test_ablation.py")
    print(f"  Semua output disimpan di: {OUTPUT_DIR}")
    print(f"  Total durasi: {time.time() - start_all:.1f} detik")
    print("═" * 78)


if __name__ == "__main__":
    main()
