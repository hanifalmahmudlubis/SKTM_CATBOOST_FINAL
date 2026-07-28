
"""
training_RAW22_TANPA_BUANG_TANPA_SKORING_PERBANDINGAN.py
========================================================

Model pembanding awal untuk skripsi SKTM.

Tujuan:
    Membuat model pembanding seperti pendekatan awal:
    - Dataset tetap memakai nama file yang sama.
    - Struktur awal 22 kolom: 21 variabel administrasi + 1 target.
    - Tidak ada fitur/variabel yang dibuang dari input model.
    - Tidak ada pembentukan 4 skor komposit.
    - CatBoost membaca 21 variabel mentah secara langsung.
    - Output training, evaluasi, robustness ringkas, dan SHAP dibuat lengkap.

PENTING:
    Script ini dibuat untuk PERBANDINGAN, bukan model final.
    Model ini sengaja masih memasukkan "gaji", "gaji untuk makan",
    dan "anggota keluarga penerima beasiswa". Karena itu hasilnya bisa tampak
    sangat tinggi akibat leakage/proxy dan kolom kurang informatif.

Jalankan:
    python training_RAW22_TANPA_BUANG_TANPA_SKORING_PERBANDINGAN.py

Output:
    outputs/perbandingan_raw22/
    models_perbandingan_raw22/
"""

from __future__ import annotations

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
    roc_curve,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
TARGET_COL = "status kelayakan"

OUTPUT_DIR = os.path.join("outputs", "perbandingan_raw22")
MODEL_DIR = "models_perbandingan_raw22"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

LABEL_MAP = {
    "layak": 1,
    "tidak layak": 0,
}
LABEL_INV = {
    1: "Layak",
    0: "Tidak Layak",
}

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

# Perbandingan dibuat pada data yang sudah dibersihkan duplikasi baris
# supaya jumlah baris sebanding dengan model final.
# Jika ingin benar-benar 500 baris awal tanpa hapus duplikasi, ubah menjadi False.
REMOVE_DUPLICATES = True

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
K_FOLD = 5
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
    "verbose": 50,
}

WARNA = {
    "layak": "#27ae60",
    "tidak": "#e74c3c",
    "primer": "#2980b9",
    "sekunder": "#8e44ad",
    "oranye": "#e67e22",
    "abu": "#7f8c8d",
    "kuning": "#f39c12",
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

def sep(title: str, width: int = 96) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def simpan_plot(fig, filename: str) -> str:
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
            cell.set_facecolor(WARNA["primer"])
        else:
            cell.set_facecolor("#f8fafc" if row % 2 == 0 else "white")

    fig.tight_layout()
    return simpan_plot(fig, filename)


def cek_kolom_wajib(df: pd.DataFrame) -> None:
    wajib = RAW_21_FEATURES + [TARGET_COL]
    missing = [c for c in wajib if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))


def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)


def safe_roc_auc(y_true, prob_layak) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, prob_layak)
    except Exception:
        return np.nan


def hitung_metrik(y_true, y_pred, prob_layak) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    prob_layak = np.asarray(prob_layak).astype(float).ravel()

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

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
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def tune_threshold_f1_tidak(y_true, prob_layak) -> Tuple[float, float, pd.DataFrame]:
    rows = []
    best_thr = 0.50
    best_f1 = -1.0

    for thr in THRESHOLDS:
        pred = pred_from_threshold(prob_layak, thr)
        p0 = precision_score(y_true, pred, pos_label=0, zero_division=0)
        r0 = recall_score(y_true, pred, pos_label=0, zero_division=0)
        f0 = f1_score(y_true, pred, pos_label=0, zero_division=0)

        rows.append({
            "threshold": float(thr),
            "precision_tidak": float(p0),
            "recall_tidak": float(r0),
            "f1_tidak": float(f0),
        })

        if f0 > best_f1:
            best_f1 = float(f0)
            best_thr = float(thr)

    return best_thr, best_f1, pd.DataFrame(rows)


def prepare_raw_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Menyiapkan 21 variabel mentah untuk CatBoost tanpa scoring.
    Kolom object/category dianggap kategorikal.
    Kolom numerik tetap numerik.

    Tidak ada encoding manual, karena CatBoost mampu menangani fitur kategorikal.
    """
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


def train_catboost_raw(
    X_train_local: pd.DataFrame,
    y_train_local: pd.Series,
    X_test_local: pd.DataFrame,
    y_test_local: pd.Series,
    cat_features: List[str],
    random_state: int,
    verbose: bool = False,
) -> Dict[str, Any]:
    X_tr_local, X_val_local, y_tr_local, y_val_local = train_test_split(
        X_train_local,
        y_train_local,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=random_state,
        stratify=y_train_local,
    )

    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = 50 if verbose else False

    model = CatBoostClassifier(**params)
    model.fit(
        Pool(X_tr_local, y_tr_local, cat_features=cat_features),
        eval_set=Pool(X_val_local, y_val_local, cat_features=cat_features),
        plot=False,
    )

    prob_val = model.predict_proba(Pool(X_val_local, y_val_local, cat_features=cat_features))[:, 1]
    best_thr, best_val_f1, thr_df = tune_threshold_f1_tidak(y_val_local, prob_val)

    prob_train = model.predict_proba(Pool(X_train_local, y_train_local, cat_features=cat_features))[:, 1]
    prob_test = model.predict_proba(Pool(X_test_local, y_test_local, cat_features=cat_features))[:, 1]

    pred_train = pred_from_threshold(prob_train, best_thr)
    pred_test = pred_from_threshold(prob_test, best_thr)

    train_metrics = hitung_metrik(y_train_local, pred_train, prob_train)
    test_metrics = hitung_metrik(y_test_local, pred_test, prob_test)

    return {
        "model": model,
        "threshold": best_thr,
        "best_val_f1_tidak": best_val_f1,
        "threshold_df": thr_df,
        "prob_train": prob_train,
        "prob_test": prob_test,
        "pred_train": pred_train,
        "pred_test": pred_test,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "best_iteration": model.get_best_iteration(),
        "best_score": model.get_best_score(),
    }


def plot_target_distribution(y: pd.Series, filename: str) -> None:
    n_total = len(y)
    n_layak = int((y == 1).sum())
    n_tidak = int((y == 0).sum())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    target_counts = pd.Series({"Layak": n_layak, "Tidak Layak": n_tidak})

    axes[0].bar(target_counts.index, target_counts.values, color=[WARNA["layak"], WARNA["tidak"]], edgecolor="white")
    axes[0].set_title("Distribusi Target", fontweight="bold")
    axes[0].set_ylabel("Jumlah Data")
    for i, v in enumerate(target_counts.values):
        axes[0].text(i, v + max(target_counts.values) * 0.02, f"{v}\n({v/n_total*100:.1f}%)",
                     ha="center", fontweight="bold")

    axes[1].pie(
        target_counts.values,
        labels=target_counts.index,
        autopct="%1.1f%%",
        colors=[WARNA["layak"], WARNA["tidak"]],
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2),
    )
    axes[1].set_title("Proporsi Target", fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, filename)


def plot_threshold(threshold_df: pd.DataFrame, best_threshold: float, best_f1: float) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(threshold_df["threshold"], threshold_df["f1_tidak"], marker="o", markersize=3,
            linewidth=2, color=WARNA["primer"], label="F1 Tidak Layak")
    ax.plot(threshold_df["threshold"], threshold_df["precision_tidak"], linestyle="--",
            linewidth=1.5, color=WARNA["oranye"], label="Precision Tidak Layak")
    ax.plot(threshold_df["threshold"], threshold_df["recall_tidak"], linestyle="--",
            linewidth=1.5, color=WARNA["layak"], label="Recall Tidak Layak")
    ax.axvline(best_threshold, color=WARNA["tidak"], linestyle="--", linewidth=2,
               label=f"Threshold terbaik = {best_threshold:.2f}")
    ax.scatter([best_threshold], [best_f1], s=80, color=WARNA["tidak"], zorder=5)
    ax.set_title("Threshold Tuning Berdasarkan F1 Tidak Layak — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("Threshold P(Layak)")
    ax.set_ylabel("Nilai Metrik")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.text(best_threshold, min(best_f1 + 0.06, 1.02), f"F1={best_f1:.4f}",
            ha="center", fontweight="bold", color=WARNA["tidak"])
    fig.tight_layout()
    simpan_plot(fig, "07_threshold_tuning_f1_tidak_layak_raw21.png")


def plot_confusion(cm: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix — Test Set Tuned Raw 21", fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Tidak", "Pred Layak"])
    ax.set_yticklabels(["True Tidak", "True Layak"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    simpan_plot(fig, "08_confusion_matrix_test_raw21.png")


def plot_roc(y_test, prob_test) -> None:
    fpr, tpr, roc_thresholds = roc_curve(y_test, prob_test)
    roc_auc_value = safe_roc_auc(y_test, prob_test)
    pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_thresholds}).to_csv(
        os.path.join(OUTPUT_DIR, "17_roc_curve_test_data_raw21.csv"),
        index=False,
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=WARNA["primer"], linewidth=2.5, label=f"ROC-AUC = {roc_auc_value:.4f}")
    ax.plot([0, 1], [0, 1], color=WARNA["abu"], linestyle="--", linewidth=1.5, label="Random baseline")
    ax.set_title("ROC Curve — Test Set Raw 21", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    fig.tight_layout()
    simpan_plot(fig, "09_roc_curve_test_raw21.png")


def plot_feature_importance(model, pool_test, feature_cols: List[str]) -> pd.DataFrame:
    fi = model.get_feature_importance(pool_test, type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total * 100 if total > 0 else 0
    fi_df["rank"] = np.arange(1, len(fi_df) + 1)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "14_feature_importance_raw21.csv"), index=False)

    top = fi_df.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(top["feature"], top["importance"], color=WARNA["primer"], edgecolor="white")
    ax.set_title("Top Feature Importance — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("Importance")
    max_imp = max(top["importance"].max(), 1e-6)
    for i, v in enumerate(top["importance"]):
        ax.text(v + max_imp * 0.015, i, f"{v:.3f}", va="center", fontweight="bold", fontsize=8)
    fig.tight_layout()
    simpan_plot(fig, "10_feature_importance_raw21.png")

    return fi_df


def make_shap_outputs(model, X_test: pd.DataFrame, y_test: pd.Series, prob_test, pred_test, cat_features: List[str]) -> pd.DataFrame:
    sep("BAGIAN SHAP — INTERPRETASI RAW 21 VARIABEL")

    pool = Pool(X_test, y_test, cat_features=cat_features)
    shap_raw = np.asarray(model.get_feature_importance(pool, type="ShapValues"))

    if shap_raw.ndim == 2:
        shap_values = shap_raw[:, :-1]
        base_values = shap_raw[:, -1]
    elif shap_raw.ndim == 3:
        # Untuk binary classification pada beberapa versi CatBoost.
        # Ambil class 1 jika tersedia.
        if shap_raw.shape[1] > 1:
            shap_values = shap_raw[:, 1, :-1]
            base_values = shap_raw[:, 1, -1]
        else:
            shap_values = shap_raw[:, 0, :-1]
            base_values = shap_raw[:, 0, -1]
    else:
        raise RuntimeError(f"Bentuk SHAP tidak dikenali: {shap_raw.shape}")

    shap_df = pd.DataFrame(shap_values, columns=RAW_21_FEATURES)
    shap_df["y_true"] = list(y_test.values)
    shap_df["pred"] = list(pred_test)
    shap_df["prob_layak"] = list(prob_test)
    shap_df["base_value"] = list(base_values)
    shap_df.to_csv(os.path.join(OUTPUT_DIR, "S0_shap_values_test_raw21.csv"), index=False)

    global_rows = []
    for col in RAW_21_FEATURES:
        vals = shap_df[col].astype(float)
        global_rows.append({
            "feature": col,
            "mean_abs_shap": float(np.mean(np.abs(vals))),
            "mean_shap": float(np.mean(vals)),
            "std_shap": float(np.std(vals, ddof=1)),
        })

    global_df = pd.DataFrame(global_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    total = global_df["mean_abs_shap"].sum()
    global_df["importance_pct"] = global_df["mean_abs_shap"] / total * 100 if total > 0 else 0
    global_df["rank"] = np.arange(1, len(global_df) + 1)
    global_df.to_csv(os.path.join(OUTPUT_DIR, "S1_shap_global_importance_raw21.csv"), index=False)

    top = global_df.head(15).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(top["feature"], top["mean_abs_shap"], color=WARNA["sekunder"], edgecolor="white")
    ax.set_title("SHAP Global Importance — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    max_v = max(top["mean_abs_shap"].max(), 1e-6)
    for i, v in enumerate(top["mean_abs_shap"]):
        ax.text(v + max_v * 0.015, i, f"{v:.3f}", va="center", fontweight="bold", fontsize=8)
    fig.tight_layout()
    simpan_plot(fig, "S1_shap_global_bar_raw21.png")

    # Summary distribution SHAP untuk top 12
    top_features = global_df.head(12)["feature"].tolist()
    fig, ax = plt.subplots(figsize=(11, 7))
    rng = np.random.default_rng(42)
    for i, feat in enumerate(reversed(top_features)):
        vals = shap_df[feat].astype(float).values
        jitter = rng.normal(0, 0.08, size=len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jitter, s=14, alpha=0.55)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(list(reversed(top_features)))
    ax.set_title("SHAP Summary Distribution — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("SHAP value terhadap kelas Layak")
    fig.tight_layout()
    simpan_plot(fig, "S2_shap_summary_distribution_raw21.png")

    def local_plot(row_idx: int, filename: str, title: str) -> None:
        vals = shap_values[row_idx]
        local = pd.DataFrame({
            "feature": RAW_21_FEATURES,
            "shap_value": vals,
            "abs_shap": np.abs(vals),
            "value": [str(X_test.iloc[row_idx][c]) for c in RAW_21_FEATURES],
        }).sort_values("abs_shap", ascending=False).head(12)
        local = local.sort_values("shap_value")

        fig, ax = plt.subplots(figsize=(11, 7))
        colors = [WARNA["layak"] if v > 0 else WARNA["tidak"] for v in local["shap_value"]]
        labels = [f"{f} = {val}" for f, val in zip(local["feature"], local["value"])]
        ax.barh(labels, local["shap_value"], color=colors, edgecolor="white")
        ax.axvline(0, color="black", linewidth=1)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("SHAP value terhadap kelas Layak")
        fig.tight_layout()
        simpan_plot(fig, filename)

    pred_arr = np.asarray(pred_test)
    layak_candidates = np.where(pred_arr == 1)[0]
    tidak_candidates = np.where(pred_arr == 0)[0]

    if len(layak_candidates) > 0:
        idx = int(layak_candidates[np.argmax(np.asarray(prob_test)[layak_candidates])])
        local_plot(idx, "S3_shap_local_prediksi_layak_raw21.png", "SHAP Lokal — Contoh Prediksi Layak Raw 21")

    if len(tidak_candidates) > 0:
        idx = int(tidak_candidates[np.argmin(np.asarray(prob_test)[tidak_candidates])])
        local_plot(idx, "S4_shap_local_prediksi_tidak_layak_raw21.png", "SHAP Lokal — Contoh Prediksi Tidak Layak Raw 21")

    return global_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — LOAD DATA RAW 22 KOLOM
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    start_all = time.time()

    sep("MULAI — TRAINING PEMBANDING RAW 22 KOLOM TANPA BUANG FITUR DAN TANPA SKORING")

    if not os.path.exists(FILE_PATH):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {FILE_PATH}\n"
            "Letakkan file Excel di folder yang sama dengan script ini."
        )

    df = pd.read_excel(FILE_PATH)
    n_rows_awal = len(df)
    n_cols_awal = df.shape[1]

    cek_kolom_wajib(df)

    print(f"\n  Dataset               : {FILE_PATH}")
    print(f"  Ukuran awal           : {n_rows_awal} baris × {n_cols_awal} kolom")
    print("  Mode eksperimen       : RAW 21 variabel + target")
    print("  Variabel dibuang      : Tidak ada")
    print("  Skoring komposit      : Tidak ada")

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    # Audit kategori aktual
    kategori_rows = []
    for col in RAW_21_FEATURES + [TARGET_COL]:
        if col in df.columns:
            for value, count in df[col].value_counts(dropna=False).items():
                kategori_rows.append({"kolom": col, "nilai": value, "jumlah": int(count)})
    pd.DataFrame(kategori_rows).to_csv(os.path.join(OUTPUT_DIR, "00_audit_kategori_raw22.csv"), index=False)

    # Missing value
    missing_df = df.isna().sum().reset_index()
    missing_df.columns = ["kolom", "jumlah_missing"]
    missing_df["persentase_missing"] = (missing_df["jumlah_missing"] / len(df) * 100).round(4)
    missing_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value_raw22.csv"), index=False)

    duplicate_count = int(df.duplicated().sum())
    df[df.duplicated()].to_csv(os.path.join(OUTPUT_DIR, "02_data_duplikat_raw22.csv"), index=False)

    if REMOVE_DUPLICATES and duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    n_rows_after_dup = len(df)

    constant_rows = []
    for col in RAW_21_FEATURES:
        nunique = df[col].nunique(dropna=False)
        if nunique <= 1:
            constant_rows.append({
                "kolom": col,
                "jumlah_nilai_unik": int(nunique),
                "nilai_unik": ", ".join(map(str, df[col].dropna().unique().tolist())),
                "status": "konstan",
                "catatan": "Tetap dipakai dalam model raw untuk perbandingan",
            })
    constant_df = pd.DataFrame(constant_rows)
    constant_df.to_csv(os.path.join(OUTPUT_DIR, "03_kolom_konstan_tetap_dipakai_raw22.csv"), index=False)

    cleaning_summary = pd.DataFrame([{
        "n_rows_awal": n_rows_awal,
        "n_cols_awal": n_cols_awal,
        "duplicate_count": duplicate_count,
        "remove_duplicates": REMOVE_DUPLICATES,
        "n_rows_modeling": n_rows_after_dup,
        "removed_feature_cols": "Tidak ada",
        "n_features_model": len(RAW_21_FEATURES),
        "target_col": TARGET_COL,
        "catatan": "Model pembanding raw memakai 21 variabel mentah tanpa feature dropping dan tanpa scoring.",
    }])
    cleaning_summary.to_csv(os.path.join(OUTPUT_DIR, "00_summary_raw22.csv"), index=False)

    save_simple_table_image(
        pd.DataFrame([
            ["Data awal", f"{n_rows_awal} baris", f"{n_cols_awal} kolom"],
            ["Duplikasi terdeteksi", f"{duplicate_count} baris", "Dihapus jika REMOVE_DUPLICATES=True"],
            ["Data modeling", f"{n_rows_after_dup} baris", "Setelah perlakuan duplikasi"],
            ["Variabel input", "21 variabel", "Tidak ada fitur yang dibuang"],
            ["Target", TARGET_COL, "Layak/Tidak Layak"],
            ["Skoring", "Tidak ada", "CatBoost membaca fitur mentah"],
        ], columns=["Tahap", "Jumlah/Isi", "Keterangan"]),
        "02_ringkasan_data_raw22.png",
        "Ringkasan Data Model Pembanding Raw 22",
    )

    # Target
    df["target"] = df[TARGET_COL].map(LABEL_MAP)
    if df["target"].isna().any():
        raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(df[TARGET_COL].unique().tolist()))

    X, cat_features, num_features = prepare_raw_features(df)
    y = df["target"].copy()

    fitur_df = pd.DataFrame({
        "urutan": range(1, len(RAW_21_FEATURES) + 1),
        "feature": RAW_21_FEATURES,
        "tipe": ["kategorikal" if c in cat_features else "numerik" for c in RAW_21_FEATURES],
        "dipakai_model": "ya",
        "catatan": ["termasuk gaji/leakage" if c == "gaji" else "fitur mentah raw" for c in RAW_21_FEATURES],
    })
    fitur_df.to_csv(os.path.join(OUTPUT_DIR, "04_fitur_raw21_dipakai_model.csv"), index=False)

    save_simple_table_image(
        pd.DataFrame([
            ["Fitur mentah", len(RAW_21_FEATURES), "Semua dipakai"],
            ["Fitur kategorikal", len(cat_features), ", ".join(cat_features[:8]) + (" ..." if len(cat_features) > 8 else "")],
            ["Fitur numerik", len(num_features), ", ".join(num_features) if num_features else "-"],
            ["Fitur leakage/proxy", "gaji", "Sengaja tetap dipakai untuk pembanding awal"],
            ["Kolom konstan", len(constant_rows), "Tetap dipakai untuk menunjukkan kelemahan pendekatan awal"],
        ], columns=["Bagian", "Jumlah/Isi", "Keterangan"]),
        "03_ringkasan_fitur_raw21.png",
        "Ringkasan Fitur Model Raw 21 Variabel",
        figsize=(14, 4.8),
        font_size=7,
    )

    plot_target_distribution(y, "01_distribusi_target_raw22.png")

    # Split data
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

    split_info = pd.DataFrame([
        {"split": "total", "n_data": len(y), "n_layak": int((y == 1).sum()), "n_tidak": int((y == 0).sum()), "pct_layak": round((y == 1).mean()*100, 4), "pct_tidak": round((y == 0).mean()*100, 4)},
        {"split": "train_full", "n_data": len(y_train), "n_layak": int((y_train == 1).sum()), "n_tidak": int((y_train == 0).sum()), "pct_layak": round((y_train == 1).mean()*100, 4), "pct_tidak": round((y_train == 0).mean()*100, 4)},
        {"split": "train_internal", "n_data": len(y_tr), "n_layak": int((y_tr == 1).sum()), "n_tidak": int((y_tr == 0).sum()), "pct_layak": round((y_tr == 1).mean()*100, 4), "pct_tidak": round((y_tr == 0).mean()*100, 4)},
        {"split": "validasi_internal", "n_data": len(y_val), "n_layak": int((y_val == 1).sum()), "n_tidak": int((y_val == 0).sum()), "pct_layak": round((y_val == 1).mean()*100, 4), "pct_tidak": round((y_val == 0).mean()*100, 4)},
        {"split": "test_holdout", "n_data": len(y_test), "n_layak": int((y_test == 1).sum()), "n_tidak": int((y_test == 0).sum()), "pct_layak": round((y_test == 1).mean()*100, 4), "pct_tidak": round((y_test == 0).mean()*100, 4)},
    ])
    split_info.to_csv(os.path.join(OUTPUT_DIR, "10_info_split_data_raw22.csv"), index=False)

    split_plot = split_info[split_info["split"].isin(["train_internal", "validasi_internal", "test_holdout"])].copy()
    split_plot["label"] = split_plot["split"].map({
        "train_internal": "Train Internal",
        "validasi_internal": "Validasi Internal",
        "test_holdout": "Test Hold-out",
    })
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(split_plot["label"], split_plot["n_data"],
                  color=[WARNA["primer"], WARNA["oranye"], WARNA["sekunder"]],
                  edgecolor="white")
    ax.set_title("Pembagian Data Train, Validasi, dan Test — Raw 21", fontweight="bold")
    ax.set_ylabel("Jumlah Data")
    for bar, (_, row) in zip(bars, split_plot.iterrows()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(split_plot["n_data"])*0.02,
                f"{int(row['n_data'])}\nLayak {int(row['n_layak'])} | Tidak {int(row['n_tidak'])}",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, "05_pembagian_data_train_test_validasi_raw21.png")

    # Training utama
    sep("BAGIAN TRAINING — CATBOOST RAW 21 VARIABEL")
    print(f"\n  Fitur model           : {len(RAW_21_FEATURES)} variabel mentah")
    print(f"  Fitur kategorikal     : {cat_features}")
    print(f"  Fitur numerik         : {num_features if num_features else '-'}")
    print("  Catatan               : gaji tetap dipakai untuk pembanding awal.")

    start_train = time.time()
    result = train_catboost_raw(
        X_train,
        y_train,
        X_test,
        y_test,
        cat_features=cat_features,
        random_state=RANDOM_STATE,
        verbose=True,
    )
    training_time = time.time() - start_train

    model = result["model"]
    best_threshold = result["threshold"]
    best_val_f1_tidak = result["best_val_f1_tidak"]
    threshold_df = result["threshold_df"]
    prob_train = result["prob_train"]
    prob_test = result["prob_test"]
    pred_train_tuned = result["pred_train"]
    pred_test_tuned = result["pred_test"]
    train_metrics_tuned = result["train_metrics"]
    test_metrics_tuned = result["test_metrics"]
    best_iteration = result["best_iteration"]
    best_score = result["best_score"]

    threshold_df.to_csv(os.path.join(OUTPUT_DIR, "11_threshold_tuning_validasi_raw21.csv"), index=False)
    plot_threshold(threshold_df, best_threshold, best_val_f1_tidak)

    # Kurva training
    try:
        evals = model.get_evals_result()
        val_f1 = evals.get("validation", {}).get("F1", [])
        train_f1 = evals.get("learn", {}).get("F1", [])
        if val_f1:
            fig, ax = plt.subplots(figsize=(12, 5))
            x_iter = np.arange(1, len(val_f1) + 1)
            if train_f1:
                ax.plot(x_iter, train_f1, label="F1 Train", linewidth=2, color=WARNA["primer"])
            ax.plot(x_iter, val_f1, label="F1 Validasi", linewidth=2, color=WARNA["layak"])
            if best_iteration is not None and best_iteration >= 0:
                ax.axvline(best_iteration + 1, linestyle="--", linewidth=1.5, color=WARNA["tidak"],
                           label=f"Best iter = {best_iteration + 1}")
            ax.set_title("Kurva Training CatBoost — Raw 21 Variabel", fontweight="bold")
            ax.set_xlabel("Iterasi")
            ax.set_ylabel("F1")
            ax.legend()
            fig.tight_layout()
            simpan_plot(fig, "06_kurva_training_f1_raw21.png")
    except Exception as e:
        print(f"  [INFO] Kurva training dilewati: {e}")

    pred_train_default = pred_from_threshold(prob_train, 0.50)
    pred_test_default = pred_from_threshold(prob_test, 0.50)

    train_metrics_default = hitung_metrik(y_train, pred_train_default, prob_train)
    test_metrics_default = hitung_metrik(y_test, pred_test_default, prob_test)

    metrics_rows = []
    for split_name, mode_name, metrics in [
        ("train", "default_0.50", train_metrics_default),
        ("test", "default_0.50", test_metrics_default),
        ("train", f"tuned_{best_threshold:.2f}", train_metrics_tuned),
        ("test", f"tuned_{best_threshold:.2f}", test_metrics_tuned),
    ]:
        row = {"split": split_name, "prediction_mode": mode_name}
        row.update(metrics)
        metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "12_metrik_holdout_raw21.csv"), index=False)

    cm = confusion_matrix(y_test, pred_test_tuned, labels=[0, 1])
    plot_confusion(cm)
    plot_roc(y_test, prob_test)

    report_text = classification_report(
        y_test,
        pred_test_tuned,
        target_names=["Tidak Layak", "Layak"],
        digits=4,
        zero_division=0,
    )
    with open(os.path.join(OUTPUT_DIR, "13_classification_report_test_raw21.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    pool_test = Pool(X_test, y_test, cat_features=cat_features)
    fi_df = plot_feature_importance(model, pool_test, RAW_21_FEATURES)

    # K-Fold
    sep("BAGIAN VALIDASI — K-FOLD DAN MULTI-RANDOM-STATE RAW 21")
    skf = StratifiedKFold(n_splits=K_FOLD, shuffle=True, random_state=RANDOM_STATE)
    kfold_rows = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train_fold = X.iloc[train_idx].copy()
        X_test_fold = X.iloc[test_idx].copy()
        y_train_fold = y.iloc[train_idx].copy()
        y_test_fold = y.iloc[test_idx].copy()

        res_fold = train_catboost_raw(
            X_train_fold,
            y_train_fold,
            X_test_fold,
            y_test_fold,
            cat_features=cat_features,
            random_state=RANDOM_STATE + fold,
            verbose=False,
        )
        row = {
            "fold": fold,
            "threshold": res_fold["threshold"],
            "best_val_f1_tidak": res_fold["best_val_f1_tidak"],
        }
        row.update(res_fold["test_metrics"])
        kfold_rows.append(row)

    kfold_df = pd.DataFrame(kfold_rows)
    kfold_df.to_csv(os.path.join(OUTPUT_DIR, "18_kfold_validation_detail_raw21.csv"), index=False)

    kfold_summary = pd.DataFrame([
        {"metric": "accuracy", "mean": kfold_df["accuracy"].mean(), "std": kfold_df["accuracy"].std(ddof=1), "min": kfold_df["accuracy"].min(), "max": kfold_df["accuracy"].max()},
        {"metric": "f1_tidak", "mean": kfold_df["f1_tidak"].mean(), "std": kfold_df["f1_tidak"].std(ddof=1), "min": kfold_df["f1_tidak"].min(), "max": kfold_df["f1_tidak"].max()},
        {"metric": "roc_auc", "mean": kfold_df["roc_auc"].mean(), "std": kfold_df["roc_auc"].std(ddof=1), "min": kfold_df["roc_auc"].min(), "max": kfold_df["roc_auc"].max()},
    ])
    kfold_summary.to_csv(os.path.join(OUTPUT_DIR, "19_kfold_validation_summary_raw21.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    x_pos = np.arange(len(kfold_df))
    width = 0.25
    ax.bar(x_pos - width, kfold_df["accuracy"], width, label="Accuracy", color=WARNA["primer"], edgecolor="white")
    ax.bar(x_pos, kfold_df["f1_tidak"], width, label="F1 Tidak Layak", color=WARNA["oranye"], edgecolor="white")
    ax.bar(x_pos + width, kfold_df["roc_auc"], width, label="ROC-AUC", color=WARNA["layak"], edgecolor="white")
    ax.set_title("K-Fold Validation Metrics — Raw 21", fontweight="bold")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Nilai")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Fold {i}" for i in kfold_df["fold"]])
    ax.set_ylim(0, 1.08)
    ax.legend()
    fig.tight_layout()
    simpan_plot(fig, "11_kfold_validation_metrics_raw21.png")

    # Multi-RS
    multi_rows = []
    for rs in MULTI_RS:
        X_train_rs, X_test_rs, y_train_rs, y_test_rs = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=rs,
            stratify=y,
        )
        res_rs = train_catboost_raw(
            X_train_rs,
            y_train_rs,
            X_test_rs,
            y_test_rs,
            cat_features=cat_features,
            random_state=rs,
            verbose=False,
        )
        row = {
            "random_state": rs,
            "threshold": res_rs["threshold"],
            "best_val_f1_tidak": res_rs["best_val_f1_tidak"],
        }
        row.update(res_rs["test_metrics"])
        multi_rows.append(row)

    multi_df = pd.DataFrame(multi_rows)
    multi_df.to_csv(os.path.join(OUTPUT_DIR, "20_multi_random_state_detail_raw21.csv"), index=False)

    multi_summary = pd.DataFrame([
        {"metric": "accuracy", "mean": multi_df["accuracy"].mean(), "std": multi_df["accuracy"].std(ddof=1), "min": multi_df["accuracy"].min(), "max": multi_df["accuracy"].max()},
        {"metric": "f1_tidak", "mean": multi_df["f1_tidak"].mean(), "std": multi_df["f1_tidak"].std(ddof=1), "min": multi_df["f1_tidak"].min(), "max": multi_df["f1_tidak"].max()},
        {"metric": "roc_auc", "mean": multi_df["roc_auc"].mean(), "std": multi_df["roc_auc"].std(ddof=1), "min": multi_df["roc_auc"].min(), "max": multi_df["roc_auc"].max()},
    ])
    multi_summary.to_csv(os.path.join(OUTPUT_DIR, "21_multi_random_state_summary_raw21.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    box_data = [multi_df["accuracy"].dropna(), multi_df["f1_tidak"].dropna(), multi_df["roc_auc"].dropna()]
    bp = ax.boxplot(box_data, labels=["Accuracy", "F1 Tidak Layak", "ROC-AUC"], patch_artist=True)
    colors = [WARNA["primer"], WARNA["oranye"], WARNA["layak"]]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2)
    ax.set_title("Distribusi Performa Multi-Random-State — Raw 21", fontweight="bold")
    ax.set_ylabel("Nilai Metrik")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.25)
    for i, vals in enumerate(box_data, start=1):
        ax.text(i, min(vals.mean() + 0.05, 1.04),
                f"mean={vals.mean():.3f}\nstd={vals.std(ddof=1):.3f}",
                ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, "12_multi_random_state_distribution_raw21.png")

    # Train-test gap
    gap_rows = []
    for metric in ["accuracy", "precision_tidak", "recall_tidak", "f1_tidak", "roc_auc"]:
        train_val = train_metrics_tuned.get(metric, np.nan)
        test_val = test_metrics_tuned.get(metric, np.nan)
        gap = abs(train_val - test_val) if not (pd.isna(train_val) or pd.isna(test_val)) else np.nan
        if pd.isna(gap):
            status = "Tidak tersedia"
        elif gap <= 0.02:
            status = "Sangat kecil"
        elif gap <= 0.05:
            status = "Kecil"
        elif gap <= 0.10:
            status = "Sedang"
        else:
            status = "Besar"
        gap_rows.append({
            "metric": metric,
            "train_score": train_val,
            "test_score": test_val,
            "gap_abs": gap,
            "status_gap": status,
        })

    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(os.path.join(OUTPUT_DIR, "22_train_test_gap_analysis_raw21.csv"), index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    x_gap = np.arange(len(gap_df))
    width = 0.35
    ax.bar(x_gap - width/2, gap_df["train_score"], width, label="Train", color=WARNA["primer"], edgecolor="white")
    ax.bar(x_gap + width/2, gap_df["test_score"], width, label="Test", color=WARNA["oranye"], edgecolor="white")
    ax.set_title("Train-Test Gap Analysis — Raw 21", fontweight="bold")
    ax.set_ylabel("Nilai Metrik")
    ax.set_xticks(x_gap)
    ax.set_xticklabels(gap_df["metric"], rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.legend()
    for i, row in gap_df.iterrows():
        y_pos = max(row["train_score"], row["test_score"]) + 0.025
        ax.text(i, min(y_pos, 1.04), f"gap={row['gap_abs']:.3f}\n{row['status_gap']}",
                ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, "13_train_test_gap_analysis_raw21.png")

    # SHAP
    shap_global_df = make_shap_outputs(model, X_test, y_test, prob_test, pred_test_tuned, cat_features)

    # Simpan model dan metadata terpisah agar tidak menimpa model final 4 skor.
    model_path = os.path.join(MODEL_DIR, "catboost_raw21_pembanding.cbm")
    model.save_model(model_path)

    meta = {
        "model_variant": "CatBoost RAW 21 Variabel Pembanding Awal",
        "purpose": "Perbandingan dengan model final 4 skor. Model ini sengaja tidak membuang fitur dan tidak memakai scoring.",
        "dataset_file": FILE_PATH,
        "target_col": TARGET_COL,
        "label_map": LABEL_MAP,
        "label_inv": LABEL_INV,
        "remove_duplicates": REMOVE_DUPLICATES,
        "raw_21_features": RAW_21_FEATURES,
        "feature_cols": RAW_21_FEATURES,
        "cat_features": cat_features,
        "num_features": num_features,
        "no_feature_drop": True,
        "no_scoring": True,
        "leakage_warning": "Fitur gaji tetap dipakai pada model raw sehingga model berisiko memiliki performa terlalu tinggi akibat leakage/proxy.",
        "constant_feature_warning": "Kolom gaji untuk makan dan anggota keluarga penerima beasiswa tetap dipakai walaupun dapat bersifat konstan/tidak informatif.",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "val_size_from_train": VAL_SIZE_FROM_TRAIN,
        "cb_params": CB_PARAMS,
        "best_iteration": best_iteration,
        "selected_threshold": best_threshold,
        "best_validation_f1_tidak_threshold": best_val_f1_tidak,
        "training_time_sec": round(training_time, 4),
        "n_rows_awal": n_rows_awal,
        "n_cols_awal": n_cols_awal,
        "duplicate_count": duplicate_count,
        "n_rows_modeling": n_rows_after_dup,
        "test_metrics_tuned": test_metrics_tuned,
        "train_metrics_tuned": train_metrics_tuned,
        "test_confusion_matrix_labels_0_1": cm.tolist(),
        "feature_importance_csv": os.path.join(OUTPUT_DIR, "14_feature_importance_raw21.csv"),
        "shap_global_csv": os.path.join(OUTPUT_DIR, "S1_shap_global_importance_raw21.csv"),
    }

    joblib.dump(meta, os.path.join(MODEL_DIR, "model_metadata_raw21_pembanding.pkl"))
    joblib.dump(meta, os.path.join(OUTPUT_DIR, "pipeline_meta_raw21_pembanding.pkl"))

    with open(os.path.join(OUTPUT_DIR, "16_metadata_ringkas_raw21.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4, default=str)

    # Ringkasan akhir
    summary_lines = []
    summary_lines.append("RINGKASAN TRAINING PEMBANDING RAW 21 VARIABEL")
    summary_lines.append("=" * 96)
    summary_lines.append("")
    summary_lines.append("A. TUJUAN")
    summary_lines.append("-" * 96)
    summary_lines.append("Model ini dibuat sebagai pembanding pendekatan awal.")
    summary_lines.append("Model memakai 21 variabel mentah secara langsung tanpa membuang fitur dan tanpa scoring 4 skor.")
    summary_lines.append("Model ini BUKAN model final, karena masih mengandung fitur yang berisiko leakage/proxy seperti gaji.")
    summary_lines.append("")
    summary_lines.append("B. ALUR DATA")
    summary_lines.append("-" * 96)
    summary_lines.append(f"Dataset awal                    : {n_rows_awal} baris × {n_cols_awal} kolom")
    summary_lines.append("Struktur awal                   : 21 variabel + 1 target")
    summary_lines.append(f"Duplikasi terdeteksi             : {duplicate_count} baris")
    summary_lines.append(f"REMOVE_DUPLICATES               : {REMOVE_DUPLICATES}")
    summary_lines.append(f"Data modeling                   : {n_rows_after_dup} baris")
    summary_lines.append("Variabel dibuang                : tidak ada")
    summary_lines.append("Skoring komposit                : tidak ada")
    summary_lines.append("Fitur model                     : 21 variabel mentah")
    summary_lines.append("")
    summary_lines.append("C. FITUR MODEL RAW")
    summary_lines.append("-" * 96)
    for col in RAW_21_FEATURES:
        note = "  <-- leakage/proxy" if col == "gaji" else ""
        summary_lines.append(f"- {col}{note}")
    summary_lines.append("")
    summary_lines.append("D. HASIL TRAINING")
    summary_lines.append("-" * 96)
    summary_lines.append(f"Best iteration                  : {best_iteration}")
    summary_lines.append(f"Selected threshold              : {best_threshold:.2f}")
    summary_lines.append(f"Best validation F1 Tidak        : {best_val_f1_tidak:.4f}")
    summary_lines.append("")
    summary_lines.append("E. METRIK TEST SET TUNED")
    summary_lines.append("-" * 96)
    for k, v in test_metrics_tuned.items():
        summary_lines.append(f"{k:<28}: {v:.4f}")
    summary_lines.append("")
    summary_lines.append("F. FEATURE IMPORTANCE TOP 10")
    summary_lines.append("-" * 96)
    for _, row in fi_df.head(10).iterrows():
        summary_lines.append(f"{int(row['rank'])}. {row['feature']:<36} importance={row['importance']:.4f} | pct={row['importance_pct']:.2f}%")
    summary_lines.append("")
    summary_lines.append("G. SHAP GLOBAL TOP 10")
    summary_lines.append("-" * 96)
    for _, row in shap_global_df.head(10).iterrows():
        summary_lines.append(f"{int(row['rank'])}. {row['feature']:<36} mean_abs_shap={row['mean_abs_shap']:.4f} | pct={row['importance_pct']:.2f}%")
    summary_lines.append("")
    summary_lines.append("H. K-FOLD DAN MULTI-RS")
    summary_lines.append("-" * 96)
    for _, row in kfold_summary.iterrows():
        summary_lines.append(f"KFold {row['metric']:<12}: mean={row['mean']:.4f} | std={row['std']:.4f}")
    for _, row in multi_summary.iterrows():
        summary_lines.append(f"MultiRS {row['metric']:<11}: mean={row['mean']:.4f} | std={row['std']:.4f}")
    summary_lines.append("")
    summary_lines.append("I. CATATAN METODOLOGIS")
    summary_lines.append("-" * 96)
    summary_lines.append("Model raw 21 variabel dapat menghasilkan performa tinggi, tetapi hasil tersebut harus dibaca hati-hati.")
    summary_lines.append("Fitur gaji tetap dipakai sehingga model berisiko belajar dari proxy ekonomi yang terlalu langsung terhadap target.")
    summary_lines.append("Kolom konstan tetap dipakai sehingga pendekatan ini kurang bersih secara metodologis.")
    summary_lines.append("Model final 4 skor lebih layak digunakan karena menghapus gaji, membuang kolom konstan, dan menghindari double reading.")
    summary_lines.append("")
    summary_lines.append("J. OUTPUT UTAMA")
    summary_lines.append("-" * 96)
    summary_lines.append("- models_perbandingan_raw22/catboost_raw21_pembanding.cbm")
    summary_lines.append("- models_perbandingan_raw22/model_metadata_raw21_pembanding.pkl")
    summary_lines.append("- outputs/perbandingan_raw22/Z_RINGKASAN_TRAINING_RAW21_PEMBANDING.txt")
    summary_lines.append("- outputs/perbandingan_raw22/S1_shap_global_bar_raw21.png")
    summary_lines.append("- outputs/perbandingan_raw22/S2_shap_summary_distribution_raw21.png")
    summary_lines.append("- outputs/perbandingan_raw22/S3_shap_local_prediksi_layak_raw21.png")
    summary_lines.append("- outputs/perbandingan_raw22/S4_shap_local_prediksi_tidak_layak_raw21.png")

    summary_text = "\n".join(summary_lines)
    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_TRAINING_RAW21_PEMBANDING.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)

    sep("SELESAI — TRAINING PEMBANDING RAW 21")
    print(f"  Model pembanding : {model_path}")
    print(f"  Output           : {OUTPUT_DIR}")
    print(f"  Durasi total     : {time.time() - start_all:.2f} detik")


if __name__ == "__main__":
    main()
