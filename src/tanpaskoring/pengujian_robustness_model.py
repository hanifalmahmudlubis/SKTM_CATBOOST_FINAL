
"""
pengujian_robustness_model_RAW22_PEMBANDING.py
==============================================

Pengujian robustness model pembanding awal SKTM.

Model yang diuji:
    CatBoost RAW 21 variabel mentah langsung
    dari dataset 22 kolom:
        21 variabel administrasi + 1 target

Tujuan:
    Membandingkan pendekatan awal dengan model final 4 skor.

Karakter model awal:
    - Tidak membuang gaji
    - Tidak membuang gaji untuk makan
    - Tidak membuang anggota keluarga penerima beasiswa
    - Tidak membuat 4 skor komposit
    - Tidak memakai skor total
    - CatBoost membaca 21 variabel mentah secara langsung
    - Fitur kategorikal ditangani langsung oleh CatBoost

PENTING:
    Ini model pembanding, bukan model final.
    Jika performanya sangat tinggi, hasil tersebut harus dibaca hati-hati
    karena model masih memakai gaji sebagai fitur yang berisiko leakage/proxy.

Output:
    C:\\Users\\MSIGAMING\\Documents\\POLMED\\SKRIPSI\\PROGRAM\\SKTM_CATBOOST_FINAL\\outputs\\model\\awal

Jalankan:
    python pengujian_robustness_model_RAW22_PEMBANDING.py
"""

from __future__ import annotations

import os
import json
import time
import warnings
from math import sqrt
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

try:
    from scipy.stats import chi2_contingency
except Exception:
    chi2_contingency = None

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"

# Output sesuai permintaan user.
OUTPUT_DIR = r"C:\Users\MSIGAMING\Documents\POLMED\SKRIPSI\PROGRAM\SKTM_CATBOOST_FINAL\outputs\model\awal"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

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

LEAKAGE_RISK_FEATURES = ["gaji"]
CONSTANT_RISK_FEATURES = ["gaji untuk makan", "anggota keluarga penerima beasiswa"]

RANDOM_STATE_BASELINE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20
TARGET_METRIK = 0.85

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

CHECKPOINT_RS = [1, 5, 10, 20, 50, 70, 100]
RANDOM_STATES = list(range(1, max(CHECKPOINT_RS) + 1))

LEARNING_CURVE_SIZES = [0.20, 0.40, 0.60, 0.80, 1.00]

CB_PARAMS = {
    "iterations": 900,
    "learning_rate": 0.04,
    "depth": 3,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 80,
    "l2_leaf_reg": 10,
    "random_strength": 2,
    "rsm": 1.0,
    "verbose": False,
}

C = {
    "biru": "#2980b9",
    "hijau": "#27ae60",
    "merah": "#e74c3c",
    "oranye": "#e67e22",
    "ungu": "#8e44ad",
    "abu": "#7f8c8d",
    "gelap": "#2c3e50",
    "terang": "#ecf0f1",
    "kuning": "#f39c12",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ══════════════════════════════════════════════════════════════════════════════
# UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

def sep(teks: str, lebar: int = 96) -> None:
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)


def sub(teks: str, lebar: int = 88) -> None:
    print("\n" + "─" * lebar)
    print(f"  {teks}")
    print("─" * lebar)


def simpan_plot(fig, nama_file: str) -> str:
    path = os.path.join(OUTPUT_DIR, nama_file)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] -> {path}")
    return path


def simpan_csv(df: pd.DataFrame, nama_file: str) -> str:
    path = os.path.join(OUTPUT_DIR, nama_file)
    df.to_csv(path, index=False)
    print(f"  [CSV]  -> {path}")
    return path


def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def safe_roc_auc(y_true, y_prob) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)


def hitung_metrik(y_true, y_pred, y_prob_layak) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    y_prob_layak = np.asarray(y_prob_layak).astype(float).ravel()

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_tidak": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_tidak": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_tidak": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "precision_layak": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_layak": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_layak": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(safe_roc_auc(y_true, y_prob_layak)), 4),
    }


def tune_threshold_f1_tidak(y_true, prob_layak) -> Tuple[float, float, pd.DataFrame]:
    rows = []
    best_thr = 0.50
    best_f1 = -1.0

    for thr in THRESHOLDS:
        pred = pred_from_threshold(prob_layak, thr)
        m = hitung_metrik(y_true, pred, prob_layak)
        row = {"threshold": float(thr)}
        row.update(m)
        rows.append(row)

        if m["f1_tidak"] > best_f1:
            best_f1 = m["f1_tidak"]
            best_thr = float(thr)

    return best_thr, best_f1, pd.DataFrame(rows)


def status_gap(nilai_gap: float) -> str:
    nilai_gap = abs(nilai_gap)
    if nilai_gap <= 0.03:
        return "Sangat kecil"
    if nilai_gap <= 0.07:
        return "Masih wajar"
    if nilai_gap <= 0.10:
        return "Perlu dicermati"
    return "Tinggi"


def status_std(acc_std, f1_std, auc_std) -> str:
    if acc_std <= 0.015 and f1_std <= 0.050 and auc_std <= 0.020:
        return "STABIL"
    if acc_std <= 0.030 and f1_std <= 0.080 and auc_std <= 0.040:
        return "CUKUP STABIL"
    return "PERLU REVIEW"


def status_robust(row: pd.Series) -> str:
    stabil = status_std(row["accuracy_std"], row["f1_tidak_std"], row["roc_auc_std"])
    gap_maks = max(
        abs(row["gap_accuracy_mean"]),
        abs(row["gap_f1_tidak_mean"]),
        abs(row["gap_roc_auc_mean"]),
    )

    metrik_lulus = (
        row["accuracy_mean"] >= TARGET_METRIK
        and row["f1_tidak_mean"] >= TARGET_METRIK
        and row["roc_auc_mean"] >= TARGET_METRIK
    )

    if stabil == "STABIL" and gap_maks <= 0.07 and metrik_lulus:
        return "ROBUST"
    if stabil in ["STABIL", "CUKUP STABIL"] and gap_maks <= 0.10:
        return "CUKUP ROBUST"
    return "BELUM ROBUST"


def cramers_v(x, y) -> float:
    if chi2_contingency is None:
        return np.nan

    table = pd.crosstab(x.astype(str), y.astype(str))
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0

    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    denom = n * (min(k - 1, r - 1))
    if denom == 0:
        return 0.0
    return sqrt(chi2 / denom)


def make_pool(X: pd.DataFrame, y=None, cat_features: List[str] = None) -> Pool:
    if cat_features is None:
        cat_features = []
    cat_idx = [list(X.columns).index(c) for c in cat_features if c in X.columns]
    return Pool(X, y, cat_features=cat_idx)


# ══════════════════════════════════════════════════════════════════════════════
# DATA RAW 21
# ══════════════════════════════════════════════════════════════════════════════

def prepare_raw_dataset() -> Tuple[pd.DataFrame, pd.Series, List[str], List[str], pd.DataFrame]:
    sep("BAGIAN 1 — AUDIT PIPELINE RAW 21 VARIABEL")

    if not os.path.exists(FILE_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {FILE_PATH}")

    df_raw = pd.read_excel(FILE_PATH)
    n_awal = len(df_raw)
    n_cols_awal = df_raw.shape[1]

    wajib = RAW_21_FEATURES + [TARGET_COL]
    missing_cols = [c for c in wajib if c not in df_raw.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing_cols))

    for col in df_raw.select_dtypes(include=["object"]).columns:
        df_raw[col] = df_raw[col].apply(normalisasi_teks)

    kategori_rows = []
    for col in wajib:
        for value, count in df_raw[col].value_counts(dropna=False).items():
            kategori_rows.append({
                "kolom": col,
                "nilai": value,
                "jumlah": int(count),
            })
    simpan_csv(pd.DataFrame(kategori_rows), "R0_audit_kategori_raw21.csv")

    missing_df = df_raw.isna().sum().reset_index()
    missing_df.columns = ["kolom", "jumlah_missing"]
    missing_df["pct_missing"] = (missing_df["jumlah_missing"] / len(df_raw) * 100).round(4)
    simpan_csv(missing_df, "R0_missing_value_raw21.csv")

    duplicate_count = int(df_raw.duplicated().sum())
    df_raw[df_raw.duplicated()].to_csv(os.path.join(OUTPUT_DIR, "R0_data_duplikat_dihapus_raw21.csv"), index=False)

    # Agar fair dibanding model final, duplikasi tetap dihapus.
    # Yang tidak dilakukan: buang fitur dan scoring 4 skor.
    if duplicate_count > 0:
        df_raw = df_raw.drop_duplicates().reset_index(drop=True)

    constant_rows = []
    for col in RAW_21_FEATURES:
        nunique = df_raw[col].nunique(dropna=False)
        if nunique <= 1:
            constant_rows.append({
                "kolom": col,
                "n_unique": int(nunique),
                "nilai_unik": ", ".join(map(str, df_raw[col].dropna().unique().tolist())),
                "catatan": "Tetap dipakai pada model raw pembanding",
            })
    constant_df = pd.DataFrame(constant_rows)
    simpan_csv(constant_df, "R0_kolom_konstan_tetap_dipakai_raw21.csv")

    y = df_raw[TARGET_COL].map(LABEL_MAP)
    if y.isna().any():
        raise ValueError("Target mengandung nilai tidak dikenal: " + str(df_raw[TARGET_COL].unique().tolist()))

    X = df_raw[RAW_21_FEATURES].copy()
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

    simpan_csv(X, "R0_dataset_raw21_input_model.csv")
    df_raw[RAW_21_FEATURES + [TARGET_COL]].to_csv(
        os.path.join(OUTPUT_DIR, "R0_dataset_raw21_dengan_target.csv"),
        index=False,
    )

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
    simpan_csv(fitur_df, "R0_fitur_raw21_dipakai_model.csv")

    pipeline_audit = pd.DataFrame([{
        "n_rows_awal": n_awal,
        "n_cols_awal": n_cols_awal,
        "duplicate_count_removed": duplicate_count,
        "n_rows_after_duplicate_removal": len(df_raw),
        "n_feature_model": len(RAW_21_FEATURES),
        "removed_feature_cols": "Tidak ada",
        "scoring_4_skor": "Tidak ada",
        "cat_features": ", ".join(cat_features),
        "num_features": ", ".join(num_features),
        "leakage_warning": "gaji tetap dipakai",
        "constant_warning": "gaji untuk makan dan anggota keluarga penerima beasiswa tetap dipakai",
        "purpose": "pembanding model awal",
    }])
    simpan_csv(pipeline_audit, "R0_pipeline_audit_raw21.csv")

    print(f"\n  Dataset awal                   : {n_awal} baris × {n_cols_awal} kolom")
    print(f"  Duplikasi dihapus              : {duplicate_count}")
    print(f"  Data setelah hapus duplikasi   : {len(df_raw)}")
    print(f"  Fitur model                    : {len(RAW_21_FEATURES)} variabel mentah")
    print("  Fitur dibuang                  : Tidak ada")
    print("  Scoring 4 skor                 : Tidak ada")
    print(f"  Fitur kategorikal              : {len(cat_features)}")
    print(f"  Fitur numerik                  : {len(num_features)}")
    print("  Catatan                        : gaji tetap dipakai, jadi hasil raw harus dibaca hati-hati.")

    return X, y.astype(int), cat_features, num_features, pipeline_audit


# ══════════════════════════════════════════════════════════════════════════════
# AUDIT LEAKAGE RAW
# ══════════════════════════════════════════════════════════════════════════════

def korelasi_fitur_target(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        s = X[col]
        nunique = s.nunique(dropna=False)
        dtype = str(s.dtype)

        if pd.api.types.is_numeric_dtype(s):
            corr_type = "pearson_abs"
            val = abs(pd.Series(s).corr(pd.Series(y)))
        else:
            corr_type = "cramers_v"
            val = cramers_v(s, pd.Series(y))

        rows.append({
            "fitur": col,
            "dtype": dtype,
            "n_unique": int(nunique),
            "corr_type": corr_type,
            "target_association": round(float(val), 4) if pd.notna(val) else np.nan,
            "risk_leakage_proxy": col in LEAKAGE_RISK_FEATURES,
            "risk_constant": col in CONSTANT_RISK_FEATURES,
        })

    return pd.DataFrame(rows).sort_values("target_association", ascending=False)


def one_node_leakage_detection(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    rows = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE_BASELINE)

    for col in X.columns:
        s = X[col]

        if pd.api.types.is_numeric_dtype(s):
            X_one = pd.to_numeric(s, errors="coerce").fillna(-999999).to_numpy().reshape(-1, 1)
        else:
            X_one = pd.get_dummies(s.astype(str).fillna("MISSING"), dummy_na=False).to_numpy()

        accs, f1s, aucs = [], [], []
        cms = []

        for tr_idx, te_idx in skf.split(X_one, y):
            tree = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=RANDOM_STATE_BASELINE)
            tree.fit(X_one[tr_idx], y.iloc[tr_idx])
            pred = tree.predict(X_one[te_idx])

            if hasattr(tree, "predict_proba"):
                prob = tree.predict_proba(X_one[te_idx])
                if prob.shape[1] == 2:
                    prob1 = prob[:, 1]
                else:
                    prob1 = np.zeros(len(te_idx))
            else:
                prob1 = pred

            accs.append(accuracy_score(y.iloc[te_idx], pred))
            f1s.append(f1_score(y.iloc[te_idx], pred, pos_label=0, zero_division=0))
            aucs.append(safe_roc_auc(y.iloc[te_idx], prob1))
            cms.append(confusion_matrix(y.iloc[te_idx], pred, labels=[0, 1]))

        cm_sum = np.sum(cms, axis=0)
        TN, FP = int(cm_sum[0, 0]), int(cm_sum[0, 1])
        FN, TP = int(cm_sum[1, 0]), int(cm_sum[1, 1])

        rows.append({
            "fitur": col,
            "dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=False)),
            "one_node_acc_mean": round(float(np.nanmean(accs)), 4),
            "one_node_acc_std": round(float(np.nanstd(accs, ddof=1)), 4),
            "one_node_f1_tidak_mean": round(float(np.nanmean(f1s)), 4),
            "one_node_f1_tidak_std": round(float(np.nanstd(f1s, ddof=1)), 4),
            "one_node_auc_mean": round(float(np.nanmean(aucs)), 4),
            "one_node_auc_std": round(float(np.nanstd(aucs, ddof=1)), 4),
            "TN": TN,
            "FP": FP,
            "FN": FN,
            "TP": TP,
            "risk_leakage_proxy": col in LEAKAGE_RISK_FEATURES,
            "risk_constant": col in CONSTANT_RISK_FEATURES,
        })

    out = pd.DataFrame(rows).sort_values("one_node_acc_mean", ascending=False)
    out["indikasi"] = np.select(
        [
            out["one_node_acc_mean"] >= 0.98,
            out["one_node_acc_mean"] >= 0.95,
            out["one_node_acc_mean"] >= 0.90,
        ],
        ["SANGAT KUAT", "KUAT", "SEDANG"],
        default="RENDAH",
    )
    return out


def bagian_audit_leakage_raw(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 2 — AUDIT LEAKAGE RAW 21")

    df_corr = korelasi_fitur_target(X, y)
    simpan_csv(df_corr, "R1_korelasi_fitur_target_raw21.csv")

    df_one = one_node_leakage_detection(X, y, n_splits=5)
    simpan_csv(df_one, "R2_one_node_leakage_detection_raw21.csv")

    suspect = df_one[
        (df_one["one_node_acc_mean"] >= 0.95)
        | (df_one["risk_leakage_proxy"])
    ].copy()
    simpan_csv(suspect, "R2_suspect_leakage_features_raw21.csv")

    print("\n  Top asosiasi target:")
    print(df_corr.head(12).to_string(index=False))
    print("\n  Top one-node leakage:")
    print(df_one.head(12).to_string(index=False))

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30)

    top_corr = df_corr.head(12).sort_values("target_association")
    ax1 = fig.add_subplot(gs[0, 0])
    colors = [
        C["merah"] if f in LEAKAGE_RISK_FEATURES else C["oranye"] if f in CONSTANT_RISK_FEATURES else C["biru"]
        for f in top_corr["fitur"]
    ]
    ax1.barh(top_corr["fitur"], top_corr["target_association"], color=colors, edgecolor="white")
    ax1.axvline(0.80, color=C["oranye"], linestyle="--", linewidth=1.4, label="Asosiasi sangat tinggi")
    ax1.set_xlabel("Nilai asosiasi terhadap target")
    ax1.set_title("Top Korelasi/Asosiasi Fitur terhadap Target — Raw 21", fontweight="bold")
    ax1.legend(fontsize=8)

    top_one = df_one.head(12).sort_values("one_node_acc_mean")
    ax2 = fig.add_subplot(gs[0, 1])
    colors = [
        C["merah"] if f in LEAKAGE_RISK_FEATURES else C["oranye"] if f in CONSTANT_RISK_FEATURES else C["hijau"]
        for f in top_one["fitur"]
    ]
    ax2.barh(top_one["fitur"], top_one["one_node_acc_mean"], color=colors, edgecolor="white")
    ax2.axvline(0.95, color=C["oranye"], linestyle="--", linewidth=1.4, label="Indikasi kuat")
    ax2.set_xlabel("Mean Accuracy 1-node tree")
    ax2.set_title("Top One-node Decision Tree Accuracy — Raw 21", fontweight="bold")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    point_colors = [
        C["merah"] if f in LEAKAGE_RISK_FEATURES else C["oranye"] if f in CONSTANT_RISK_FEATURES else C["biru"]
        for f in df_one["fitur"]
    ]
    ax3.scatter(df_one["one_node_acc_mean"], df_one["one_node_f1_tidak_mean"],
                s=70, color=point_colors, alpha=0.75, edgecolor="white")
    for _, r in df_one[df_one["fitur"].isin(LEAKAGE_RISK_FEATURES + CONSTANT_RISK_FEATURES)].iterrows():
        ax3.annotate(r["fitur"], (r["one_node_acc_mean"], r["one_node_f1_tidak_mean"]), fontsize=8)
    ax3.axvline(0.95, color=C["abu"], linestyle="--", linewidth=1)
    ax3.axhline(0.85, color=C["abu"], linestyle="--", linewidth=1)
    ax3.set_xlabel("Accuracy 1-node")
    ax3.set_ylabel("F1 Tidak Layak 1-node")
    ax3.set_title("Leakage Scatter Raw: Accuracy vs F1 Minoritas", fontweight="bold")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    text = (
        "RINGKASAN AUDIT RAW 21\n"
        "──────────────────────────────\n\n"
        f"Total fitur raw        : {len(RAW_21_FEATURES)}\n"
        "Fitur dibuang          : Tidak ada\n"
        "Scoring 4 skor         : Tidak ada\n"
        f"Fitur risiko leakage   : {', '.join(LEAKAGE_RISK_FEATURES)}\n"
        f"Kolom konstan risiko   : {', '.join(CONSTANT_RISK_FEATURES)}\n\n"
        "Catatan:\n"
        "  Jika gaji muncul sebagai fitur dominan,\n"
        "  itu menjadi bukti bahwa pendekatan awal\n"
        "  berisiko leakage/proxy.\n\n"
        "  Model ini dipakai untuk pembanding,\n"
        "  bukan untuk model final."
    )
    ax4.text(0.03, 0.95, text, transform=ax4.transAxes, va="top", fontsize=10,
             fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.7", facecolor=C["terang"], edgecolor=C["gelap"], linewidth=1.5))

    fig.suptitle("Audit Data Leakage — Model Pembanding Raw 21", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R1_visualisasi_audit_leakage_raw21.png")

    return df_corr, df_one


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN MODEL RAW
# ══════════════════════════════════════════════════════════════════════════════

def train_model_raw(X_train, y_train, X_test, y_test, cat_features: List[str], random_state: int):
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE,
        random_state=random_state,
        stratify=y_train,
    )

    params = CB_PARAMS.copy()
    params["random_seed"] = random_state

    model = CatBoostClassifier(**params)
    model.fit(
        make_pool(X_tr, y_tr, cat_features),
        eval_set=make_pool(X_val, y_val, cat_features),
        plot=False,
    )

    prob_val = model.predict_proba(make_pool(X_val, y_val, cat_features))[:, 1]
    best_threshold, best_val_f1_tidak, threshold_df = tune_threshold_f1_tidak(y_val, prob_val)

    prob_train = model.predict_proba(make_pool(X_train, y_train, cat_features))[:, 1]
    prob_test = model.predict_proba(make_pool(X_test, y_test, cat_features))[:, 1]

    pred_train = pred_from_threshold(prob_train, best_threshold)
    pred_test = pred_from_threshold(prob_test, best_threshold)

    m_train = hitung_metrik(y_train, pred_train, prob_train)
    m_test = hitung_metrik(y_test, pred_test, prob_test)

    best_score = model.get_best_score()
    best_val_f1_catboost = np.nan
    if isinstance(best_score, dict):
        best_val_f1_catboost = best_score.get("validation", {}).get("F1", np.nan)

    fi = model.get_feature_importance(make_pool(X_test, y_test, cat_features), type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "feature": list(X_test.columns),
        "importance": fi,
    })
    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0.0

    return {
        "model": model,
        "best_iteration": model.get_best_iteration(),
        "best_val_f1_catboost": round(float(best_val_f1_catboost), 4) if pd.notna(best_val_f1_catboost) else np.nan,
        "best_threshold": best_threshold,
        "best_val_f1_tidak": best_val_f1_tidak,
        "threshold_df": threshold_df,
        "feature_importance": fi_df,
        "train_accuracy": m_train["accuracy"],
        "train_precision_tidak": m_train["precision_tidak"],
        "train_recall_tidak": m_train["recall_tidak"],
        "train_f1_tidak": m_train["f1_tidak"],
        "train_roc_auc": m_train["roc_auc"],
        "test_accuracy": m_test["accuracy"],
        "test_precision_tidak": m_test["precision_tidak"],
        "test_recall_tidak": m_test["recall_tidak"],
        "test_f1_tidak": m_test["f1_tidak"],
        "test_roc_auc": m_test["roc_auc"],
        "gap_accuracy": round(m_train["accuracy"] - m_test["accuracy"], 4),
        "gap_f1_tidak": round(m_train["f1_tidak"] - m_test["f1_tidak"], 4),
        "gap_roc_auc": round(m_train["roc_auc"] - m_test["roc_auc"], 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# BASELINE TRAIN-TEST GAP
# ══════════════════════════════════════════════════════════════════════════════

def bagian_baseline_train_test_gap_raw(X, y, cat_features):
    sep("BAGIAN 3 — BASELINE ROBUSTNESS RAW: TRAIN VS TEST GAP")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE_BASELINE,
        stratify=y,
    )

    hasil = train_model_raw(X_train, y_train, X_test, y_test, cat_features, random_state=RANDOM_STATE_BASELINE)

    rows = []
    for metric, label in [
        ("accuracy", "Accuracy"),
        ("f1_tidak", "F1-score Tidak Layak"),
        ("roc_auc", "ROC-AUC"),
    ]:
        rows.append({
            "metrik": label,
            "train_score": hasil[f"train_{metric}"],
            "test_score": hasil[f"test_{metric}"],
            "train_vs_test_gap": hasil[f"gap_{metric}"],
            "status_gap": status_gap(hasil[f"gap_{metric}"]),
            "random_state": RANDOM_STATE_BASELINE,
            "threshold": hasil["best_threshold"],
            "best_iteration": hasil["best_iteration"],
            "best_val_f1_tidak": hasil["best_val_f1_tidak"],
            "best_val_f1_catboost": hasil["best_val_f1_catboost"],
        })

    df_gap = pd.DataFrame(rows)
    print("\n" + df_gap.to_string(index=False))
    simpan_csv(df_gap, "R4_baseline_train_test_gap_raw21.csv")
    hasil["threshold_df"].to_csv(os.path.join(OUTPUT_DIR, "R4_threshold_tuning_baseline_raw21.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(df_gap))
    width = 0.35
    ax.bar(x - width / 2, df_gap["train_score"], width, label="Train", color=C["biru"], edgecolor="white")
    ax.bar(x + width / 2, df_gap["test_score"], width, label="Test", color=C["hijau"], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(df_gap["metrik"], rotation=0)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Skor")
    ax.set_title("Train vs Test Gap — Baseline RS=42 Raw 21", fontweight="bold")
    ax.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.3, label=f"Target {TARGET_METRIK:.2f}")
    ax.legend()
    for i, r in df_gap.iterrows():
        ax.text(i, max(r["train_score"], r["test_score"]) + 0.025,
                f"gap={r['train_vs_test_gap']:+.4f}",
                ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, "R2_train_vs_test_gap_baseline_raw21.png")

    return df_gap, hasil


# ══════════════════════════════════════════════════════════════════════════════
# LEARNING CURVE
# ══════════════════════════════════════════════════════════════════════════════

def bagian_learning_curve_raw(X, y, cat_features):
    sep("BAGIAN 4 — LEARNING CURVE & OVERFITTING CHECK RAW 21")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE_BASELINE,
        stratify=y,
    )

    rows = []
    print(f"\n  {'Train Size':>10} {'n_train':>8} {'Acc Tr':>8} {'Acc Te':>8} {'F1 Tr':>8} {'F1 Te':>8} {'AUC Tr':>8} {'AUC Te':>8} {'Gap F1':>8} {'Thr':>5}")
    print("  " + "-" * 100)

    for ratio in LEARNING_CURVE_SIZES:
        if ratio < 1.0:
            X_sub, _, y_sub, _ = train_test_split(
                X_train_full,
                y_train_full,
                train_size=ratio,
                random_state=RANDOM_STATE_BASELINE,
                stratify=y_train_full,
            )
        else:
            X_sub, y_sub = X_train_full.copy(), y_train_full.copy()

        hasil = train_model_raw(X_sub, y_sub, X_test, y_test, cat_features, random_state=RANDOM_STATE_BASELINE)

        row = {
            "train_size_ratio": ratio,
            "n_train": len(X_sub),
            "threshold": hasil["best_threshold"],
            "train_accuracy": hasil["train_accuracy"],
            "test_accuracy": hasil["test_accuracy"],
            "gap_accuracy": hasil["gap_accuracy"],
            "train_f1_tidak": hasil["train_f1_tidak"],
            "test_f1_tidak": hasil["test_f1_tidak"],
            "gap_f1_tidak": hasil["gap_f1_tidak"],
            "train_roc_auc": hasil["train_roc_auc"],
            "test_roc_auc": hasil["test_roc_auc"],
            "gap_roc_auc": hasil["gap_roc_auc"],
            "best_iteration": hasil["best_iteration"],
            "best_val_f1_tidak": hasil["best_val_f1_tidak"],
            "best_val_f1_catboost": hasil["best_val_f1_catboost"],
        }
        rows.append(row)

        print(
            f"  {ratio:>10.0%} {len(X_sub):>8} "
            f"{hasil['train_accuracy']:>8.4f} {hasil['test_accuracy']:>8.4f} "
            f"{hasil['train_f1_tidak']:>8.4f} {hasil['test_f1_tidak']:>8.4f} "
            f"{hasil['train_roc_auc']:>8.4f} {hasil['test_roc_auc']:>8.4f} "
            f"{hasil['gap_f1_tidak']:>+8.4f} {hasil['best_threshold']:>5.2f}"
        )

    df_lc = pd.DataFrame(rows)
    simpan_csv(df_lc, "R5_learning_curve_raw21.csv")

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df_lc["n_train"], df_lc["train_accuracy"], marker="o", label="Train Accuracy", color=C["biru"])
    ax1.plot(df_lc["n_train"], df_lc["test_accuracy"], marker="o", label="Test Accuracy", color=C["hijau"])
    ax1.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax1.set_title("Learning Curve — Accuracy Raw 21", fontweight="bold")
    ax1.set_xlabel("Jumlah Data Training")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.08)
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_lc["n_train"], df_lc["train_f1_tidak"], marker="o", label="Train F1 Tidak Layak", color=C["biru"])
    ax2.plot(df_lc["n_train"], df_lc["test_f1_tidak"], marker="o", label="Test F1 Tidak Layak", color=C["merah"])
    ax2.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax2.set_title("Learning Curve — F1 Tidak Layak Raw 21", fontweight="bold")
    ax2.set_xlabel("Jumlah Data Training")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.08)
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df_lc["n_train"], df_lc["train_roc_auc"], marker="o", label="Train ROC-AUC", color=C["biru"])
    ax3.plot(df_lc["n_train"], df_lc["test_roc_auc"], marker="o", label="Test ROC-AUC", color=C["ungu"])
    ax3.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax3.set_title("Learning Curve — ROC-AUC Raw 21", fontweight="bold")
    ax3.set_xlabel("Jumlah Data Training")
    ax3.set_ylabel("Score")
    ax3.set_ylim(0, 1.08)
    ax3.legend()

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(df_lc["n_train"], df_lc["gap_accuracy"].abs(), marker="o", label="|Gap Accuracy|", color=C["hijau"])
    ax4.plot(df_lc["n_train"], df_lc["gap_f1_tidak"].abs(), marker="o", label="|Gap F1 Tidak|", color=C["merah"])
    ax4.plot(df_lc["n_train"], df_lc["gap_roc_auc"].abs(), marker="o", label="|Gap ROC-AUC|", color=C["ungu"])
    ax4.axhline(0.07, color=C["abu"], linestyle="--", linewidth=1.2, label="Gap 0.07")
    ax4.set_title("Pemeriksaan Overfitting — Absolute Gap Raw 21", fontweight="bold")
    ax4.set_xlabel("Jumlah Data Training")
    ax4.set_ylabel("Absolute Train-Test Gap")
    ax4.legend(fontsize=8)

    fig.suptitle("Learning Curve dan Pemeriksaan Overfitting — Raw 21 Variabel", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R3_learning_curve_overfitting_raw21.png")

    return df_lc


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-RANDOM-STATE
# ══════════════════════════════════════════════════════════════════════════════

def bagian_stability_multi_rs_raw(X, y, cat_features):
    sep("BAGIAN 5 — STABILITY TEST MULTI-RANDOM-STATE RAW 21")

    print(f"""
  Konfigurasi:
    Random state individual : {RANDOM_STATES[0]} sampai {RANDOM_STATES[-1]}
    Checkpoint agregasi     : {CHECKPOINT_RS}
    Split                   : Stratified train-test 80:20
    Validasi internal       : 20% dari train
    Threshold tuning        : validasi internal, optimasi F1 Tidak Layak
    Fitur model             : 21 variabel mentah langsung
    Peringatan              : gaji tetap dipakai
""")

    records = []
    fi_records = []
    start = time.time()

    print(f"  {'RS':>4} {'Thr':>5} {'Acc':>8} {'F1 Tdk':>8} {'AUC':>8} {'Gap Acc':>9} {'Gap F1':>9} {'Gap AUC':>9} {'BestIt':>7}")
    print("  " + "-" * 86)

    for rs in RANDOM_STATES:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=rs,
            stratify=y,
        )

        hasil = train_model_raw(X_train, y_train, X_test, y_test, cat_features, random_state=rs)

        rec = {
            "random_state": rs,
            "threshold": hasil["best_threshold"],
            "best_val_f1_tidak": hasil["best_val_f1_tidak"],
            "best_val_f1_catboost": hasil["best_val_f1_catboost"],
            "best_iteration": hasil["best_iteration"],
            "train_accuracy": hasil["train_accuracy"],
            "train_precision_tidak": hasil["train_precision_tidak"],
            "train_recall_tidak": hasil["train_recall_tidak"],
            "train_f1_tidak": hasil["train_f1_tidak"],
            "train_roc_auc": hasil["train_roc_auc"],
            "test_accuracy": hasil["test_accuracy"],
            "test_precision_tidak": hasil["test_precision_tidak"],
            "test_recall_tidak": hasil["test_recall_tidak"],
            "test_f1_tidak": hasil["test_f1_tidak"],
            "test_roc_auc": hasil["test_roc_auc"],
            "gap_accuracy": hasil["gap_accuracy"],
            "gap_f1_tidak": hasil["gap_f1_tidak"],
            "gap_roc_auc": hasil["gap_roc_auc"],
        }
        records.append(rec)

        fi_temp = hasil["feature_importance"].copy()
        fi_temp["random_state"] = rs
        fi_records.append(fi_temp)

        print(
            f"  {rs:>4} {hasil['best_threshold']:>5.2f} "
            f"{hasil['test_accuracy']:>8.4f} {hasil['test_f1_tidak']:>8.4f} {hasil['test_roc_auc']:>8.4f} "
            f"{hasil['gap_accuracy']:>+9.4f} {hasil['gap_f1_tidak']:>+9.4f} {hasil['gap_roc_auc']:>+9.4f} "
            f"{hasil['best_iteration']:>7}"
        )

    durasi = time.time() - start

    df_rs = pd.DataFrame(records)
    df_rs["runtime_total_sec"] = round(durasi, 2)
    simpan_csv(df_rs, "R6_multi_random_state_individual_raw21.csv")

    df_fi_rs = pd.concat(fi_records, ignore_index=True)
    df_fi_rs["risk_leakage_proxy"] = df_fi_rs["feature"].isin(LEAKAGE_RISK_FEATURES)
    df_fi_rs["risk_constant"] = df_fi_rs["feature"].isin(CONSTANT_RISK_FEATURES)
    simpan_csv(df_fi_rs, "R6_feature_importance_per_random_state_raw21.csv")

    print(f"\n  Stability test selesai dalam {durasi:.2f} detik.")
    return df_rs, df_fi_rs


def agregasi_checkpoint(df_rs: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for n_rs in CHECKPOINT_RS:
        part = df_rs[df_rs["random_state"] <= n_rs].copy()

        row = {
            "checkpoint": f"{n_rs}x RS",
            "n_random_state": n_rs,
            "rs_min": int(part["random_state"].min()),
            "rs_max": int(part["random_state"].max()),
        }

        for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
            vals = part[f"test_{metric}"]
            row[f"{metric}_mean"] = round(float(vals.mean()), 4)
            row[f"{metric}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
            row[f"{metric}_min"] = round(float(vals.min()), 4)
            row[f"{metric}_max"] = round(float(vals.max()), 4)

        for metric in ["accuracy", "f1_tidak", "roc_auc"]:
            vals = part[f"gap_{metric}"]
            row[f"gap_{metric}_mean"] = round(float(vals.mean()), 4)
            row[f"gap_{metric}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
            row[f"gap_{metric}_max_abs"] = round(float(vals.abs().max()), 4)

        row["threshold_mean"] = round(float(part["threshold"].mean()), 4)
        row["threshold_std"] = round(float(part["threshold"].std(ddof=1)), 4) if len(part) > 1 else 0.0

        row["stability_status"] = status_std(row["accuracy_std"], row["f1_tidak_std"], row["roc_auc_std"])
        row["robustness_status"] = status_robust(row)

        rows.append(row)

    out = pd.DataFrame(rows)

    for metric in ["accuracy", "f1_tidak", "roc_auc"]:
        out[f"delta_{metric}_std"] = out[f"{metric}_std"].diff().round(4)
        out[f"trend_{metric}_std"] = np.select(
            [
                out[f"delta_{metric}_std"] < -0.001,
                out[f"delta_{metric}_std"].between(-0.001, 0.001, inclusive="both"),
                out[f"delta_{metric}_std"] > 0.001,
            ],
            ["menurun", "relatif sama", "meningkat"],
            default="baseline",
        )

    out.loc[out.index[0], ["trend_accuracy_std", "trend_f1_tidak_std", "trend_roc_auc_std"]] = "baseline"
    return out


def bagian_tren_stabilitas_raw(df_rs: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 6 — ANALISIS TREN STABILITAS RAW 21")

    df_checkpoint = agregasi_checkpoint(df_rs)

    kolom_tampil = [
        "checkpoint",
        "accuracy_mean",
        "accuracy_std",
        "f1_tidak_mean",
        "f1_tidak_std",
        "roc_auc_mean",
        "roc_auc_std",
        "gap_accuracy_mean",
        "gap_f1_tidak_mean",
        "gap_roc_auc_mean",
        "stability_status",
        "robustness_status",
    ]

    print("\n  Ringkasan checkpoint RS:")
    print(df_checkpoint[kolom_tampil].to_string(index=False))

    simpan_csv(df_checkpoint, "R7_checkpoint_summary_raw21.csv")

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df_checkpoint["n_random_state"], df_checkpoint["accuracy_mean"], marker="o", label="Mean Accuracy", color=C["hijau"])
    ax1.plot(df_checkpoint["n_random_state"], df_checkpoint["f1_tidak_mean"], marker="o", label="Mean F1 Tidak Layak", color=C["merah"])
    ax1.plot(df_checkpoint["n_random_state"], df_checkpoint["roc_auc_mean"], marker="o", label="Mean ROC-AUC", color=C["biru"])
    ax1.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax1.set_title("Perkembangan Mean Performa dari RS Kecil ke RS Besar", fontweight="bold")
    ax1.set_xlabel("Jumlah Random State dalam Agregasi")
    ax1.set_ylabel("Mean Score")
    ax1.set_ylim(0, 1.08)
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_checkpoint["n_random_state"], df_checkpoint["accuracy_std"], marker="o", label="Std Accuracy", color=C["hijau"])
    ax2.plot(df_checkpoint["n_random_state"], df_checkpoint["f1_tidak_std"], marker="o", label="Std F1 Tidak Layak", color=C["merah"])
    ax2.plot(df_checkpoint["n_random_state"], df_checkpoint["roc_auc_std"], marker="o", label="Std ROC-AUC", color=C["biru"])
    ax2.set_title("Perubahan Standar Deviasi seiring Jumlah RS", fontweight="bold")
    ax2.set_xlabel("Jumlah Random State dalam Agregasi")
    ax2.set_ylabel("Standar Deviasi")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df_checkpoint["n_random_state"], df_checkpoint["gap_accuracy_mean"].abs(), marker="o", label="|Mean Gap Accuracy|", color=C["hijau"])
    ax3.plot(df_checkpoint["n_random_state"], df_checkpoint["gap_f1_tidak_mean"].abs(), marker="o", label="|Mean Gap F1 Tidak|", color=C["merah"])
    ax3.plot(df_checkpoint["n_random_state"], df_checkpoint["gap_roc_auc_mean"].abs(), marker="o", label="|Mean Gap ROC-AUC|", color=C["biru"])
    ax3.axhline(0.07, color=C["abu"], linestyle="--", linewidth=1.2, label="Gap 0.07")
    ax3.set_title("Konsistensi Generalisasi: Mean Absolute Train-Test Gap", fontweight="bold")
    ax3.set_xlabel("Jumlah Random State dalam Agregasi")
    ax3.set_ylabel("Mean Absolute Gap")
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    status_color = {"ROBUST": C["hijau"], "CUKUP ROBUST": C["oranye"], "BELUM ROBUST": C["merah"]}
    colors = [status_color.get(s, C["abu"]) for s in df_checkpoint["robustness_status"]]
    bars = ax4.bar(df_checkpoint["checkpoint"], df_checkpoint["f1_tidak_mean"], color=colors, edgecolor="white")
    ax4.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax4.set_title("Ringkasan Robustness pada Setiap Checkpoint RS", fontweight="bold")
    ax4.set_xlabel("Checkpoint")
    ax4.set_ylabel("Mean F1 Tidak Layak")
    ax4.set_ylim(0, 1.08)
    for bar, status in zip(bars, df_checkpoint["robustness_status"]):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                 status, ha="center", fontsize=7, rotation=15, fontweight="bold")
    ax4.legend(fontsize=8)

    fig.suptitle("Analisis Tren Stabilitas Performa Model — Multi-Random-State Raw 21", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R4_tren_stabilitas_multi_rs_raw21.png")

    fig2, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    metric_info = [
        ("test_accuracy", "Accuracy", C["hijau"]),
        ("test_f1_tidak", "F1 Tidak Layak", C["merah"]),
        ("test_roc_auc", "ROC-AUC", C["biru"]),
    ]

    for ax, (col, title, color) in zip(axes, metric_info):
        ax.plot(df_rs["random_state"], df_rs[col], marker="o", markersize=3, linewidth=1.2, color=color)
        ax.axhline(df_rs[col].mean(), color="black", linestyle="--", linewidth=1.2, label=f"Mean={df_rs[col].mean():.4f}")
        ax.axhline(TARGET_METRIK, color=C["abu"], linestyle=":", linewidth=1.2, label=f"Target={TARGET_METRIK:.2f}")
        ax.set_title(f"Distribusi Individual RS — {title}", fontweight="bold")
        ax.set_xlabel("Random State")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.08)
        ax.legend(fontsize=8)

    fig2.tight_layout()
    simpan_plot(fig2, "R5_distribusi_performa_individual_rs_raw21.png")

    return df_checkpoint


def bagian_feature_importance_stability_raw(df_fi_rs: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 7 — STABILITAS FEATURE IMPORTANCE RAW 21")

    rows = []
    for feature, grp in df_fi_rs.groupby("feature"):
        rows.append({
            "feature": feature,
            "importance_mean": round(float(grp["importance"].mean()), 4),
            "importance_std": round(float(grp["importance"].std(ddof=1)), 4),
            "importance_min": round(float(grp["importance"].min()), 4),
            "importance_max": round(float(grp["importance"].max()), 4),
            "importance_pct_mean": round(float(grp["importance_pct"].mean()), 4),
            "importance_pct_std": round(float(grp["importance_pct"].std(ddof=1)), 4),
            "risk_leakage_proxy": feature in LEAKAGE_RISK_FEATURES,
            "risk_constant": feature in CONSTANT_RISK_FEATURES,
        })

    out = pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    out["rank_mean_importance"] = np.arange(1, len(out) + 1)
    simpan_csv(out, "R8_feature_importance_stability_raw21.csv")

    print("\n  Feature importance stability top 15:")
    print(out.head(15).to_string(index=False))

    top = out.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = [
        C["merah"] if f in LEAKAGE_RISK_FEATURES else C["oranye"] if f in CONSTANT_RISK_FEATURES else C["biru"]
        for f in top["feature"]
    ]
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=colors, edgecolor="white", capsize=4)
    ax.set_title("Stabilitas Feature Importance antar Random State — Raw 21", fontweight="bold")
    ax.set_xlabel("Mean Importance ± Std")
    max_v = max(top["importance_mean"].max(), 1e-6)
    for i, r in enumerate(top.itertuples()):
        ax.text(r.importance_mean + max_v * 0.015, i, f"{r.importance_pct_mean:.1f}%", va="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, "R8_feature_importance_stability_raw21.png")

    return out


# ══════════════════════════════════════════════════════════════════════════════
# RINGKASAN
# ══════════════════════════════════════════════════════════════════════════════

def bagian_ringkasan_robustness_raw(
    pipeline_audit: pd.DataFrame,
    df_corr: pd.DataFrame,
    df_one: pd.DataFrame,
    df_gap: pd.DataFrame,
    hasil_baseline: Dict[str, Any],
    df_lc: pd.DataFrame,
    df_rs: pd.DataFrame,
    df_checkpoint: pd.DataFrame,
    fi_stability: pd.DataFrame,
) -> None:
    sep("BAGIAN 8 — RINGKASAN ROBUSTNESS RAW 21")

    final_row = df_checkpoint.iloc[-1]

    baseline_status = {
        "accuracy": status_gap(hasil_baseline["gap_accuracy"]),
        "f1_tidak": status_gap(hasil_baseline["gap_f1_tidak"]),
        "roc_auc": status_gap(hasil_baseline["gap_roc_auc"]),
    }

    leakage_top = df_corr.head(10)["fitur"].tolist()
    one_node_top = df_one.head(10)["fitur"].tolist()
    gaji_top_corr = "gaji" in leakage_top
    gaji_top_one = "gaji" in one_node_top
    gaji_top_fi = "gaji" in fi_stability.head(10)["feature"].tolist()

    if final_row["robustness_status"] == "ROBUST":
        kesimpulan = "ROBUST SECARA METRIK, TETAPI RAW MODEL BERISIKO LEAKAGE/PROXY"
    elif final_row["robustness_status"] == "CUKUP ROBUST":
        kesimpulan = "CUKUP ROBUST SECARA METRIK, TETAPI RAW MODEL BERISIKO LEAKAGE/PROXY"
    else:
        kesimpulan = "BELUM ROBUST DAN RAW MODEL BERISIKO LEAKAGE/PROXY"

    summary = {
        "model_variant": "CatBoost RAW 21 Variabel Pembanding Awal",
        "output_dir": OUTPUT_DIR,
        "n_features": len(RAW_21_FEATURES),
        "removed_features": "Tidak ada",
        "scoring_4_skor": "Tidak ada",
        "uses_gaji": True,
        "uses_constant_columns": True,
        "baseline_train_test_gap": {
            "gap_accuracy": hasil_baseline["gap_accuracy"],
            "gap_f1_tidak": hasil_baseline["gap_f1_tidak"],
            "gap_roc_auc": hasil_baseline["gap_roc_auc"],
            "status_accuracy": baseline_status["accuracy"],
            "status_f1_tidak": baseline_status["f1_tidak"],
            "status_roc_auc": baseline_status["roc_auc"],
        },
        "final_checkpoint": final_row.to_dict(),
        "gaji_top10_correlation": gaji_top_corr,
        "gaji_top10_one_node": gaji_top_one,
        "gaji_top10_feature_importance": gaji_top_fi,
        "final_conclusion": kesimpulan,
    }

    with open(os.path.join(OUTPUT_DIR, "R_laporan_analisis_robustness_raw21.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False, default=str)

    lines = []
    lines.append("LAPORAN ANALISIS ROBUSTNESS MODEL PEMBANDING RAW 21 VARIABEL")
    lines.append("=" * 96)
    lines.append("")
    lines.append("A. DESKRIPSI MODEL")
    lines.append("-" * 96)
    lines.append("Model ini merupakan model pembanding awal yang memakai 21 variabel mentah secara langsung.")
    lines.append("Tidak ada fitur yang dibuang dan tidak ada pembentukan 4 skor komposit.")
    lines.append("Fitur gaji, gaji untuk makan, dan anggota keluarga penerima beasiswa tetap dipakai.")
    lines.append("Model ini bukan model final karena berisiko mengalami leakage/proxy ekonomi.")
    lines.append("")
    lines.append("B. AUDIT PIPELINE")
    lines.append("-" * 96)
    for k, v in pipeline_audit.iloc[0].items():
        lines.append(f"{k:<38}: {v}")
    lines.append("")
    lines.append("C. BASELINE TRAIN-TEST GAP")
    lines.append("-" * 96)
    lines.append(f"Accuracy train-test gap          : {hasil_baseline['gap_accuracy']:+.4f} ({baseline_status['accuracy']})")
    lines.append(f"F1 Tidak Layak train-test gap    : {hasil_baseline['gap_f1_tidak']:+.4f} ({baseline_status['f1_tidak']})")
    lines.append(f"ROC-AUC train-test gap           : {hasil_baseline['gap_roc_auc']:+.4f} ({baseline_status['roc_auc']})")
    lines.append(f"Threshold baseline               : {hasil_baseline['best_threshold']:.2f}")
    lines.append(f"Best iteration baseline          : {hasil_baseline['best_iteration']}")
    lines.append("")
    lines.append("D. MULTI-RANDOM-STATE FINAL CHECKPOINT")
    lines.append("-" * 96)
    lines.append(f"Checkpoint                       : {final_row['checkpoint']}")
    lines.append(f"Accuracy mean ± std              : {final_row['accuracy_mean']:.4f} ± {final_row['accuracy_std']:.4f}")
    lines.append(f"F1 Tidak Layak mean ± std        : {final_row['f1_tidak_mean']:.4f} ± {final_row['f1_tidak_std']:.4f}")
    lines.append(f"ROC-AUC mean ± std               : {final_row['roc_auc_mean']:.4f} ± {final_row['roc_auc_std']:.4f}")
    lines.append(f"Mean gap accuracy                : {final_row['gap_accuracy_mean']:+.4f}")
    lines.append(f"Mean gap F1 Tidak                : {final_row['gap_f1_tidak_mean']:+.4f}")
    lines.append(f"Mean gap ROC-AUC                 : {final_row['gap_roc_auc_mean']:+.4f}")
    lines.append(f"Stability status                 : {final_row['stability_status']}")
    lines.append(f"Robustness status                : {final_row['robustness_status']}")
    lines.append("")
    lines.append("E. AUDIT LEAKAGE / PROXY")
    lines.append("-" * 96)
    lines.append(f"Gaji masuk top-10 korelasi target        : {'YA' if gaji_top_corr else 'TIDAK'}")
    lines.append(f"Gaji masuk top-10 one-node leakage       : {'YA' if gaji_top_one else 'TIDAK'}")
    lines.append(f"Gaji masuk top-10 feature importance     : {'YA' if gaji_top_fi else 'TIDAK'}")
    lines.append("")
    lines.append("Top 10 korelasi/asosiasi target:")
    for _, r in df_corr.head(10).iterrows():
        risk = " <-- risiko leakage/proxy" if r["fitur"] in LEAKAGE_RISK_FEATURES else ""
        lines.append(f"- {r['fitur']:<38} assoc={r['target_association']:.4f}{risk}")
    lines.append("")
    lines.append("Top 10 one-node leakage detection:")
    for _, r in df_one.head(10).iterrows():
        risk = " <-- risiko leakage/proxy" if r["fitur"] in LEAKAGE_RISK_FEATURES else ""
        lines.append(f"- {r['fitur']:<38} acc={r['one_node_acc_mean']:.4f} | f1_tidak={r['one_node_f1_tidak_mean']:.4f}{risk}")
    lines.append("")
    lines.append("Top 10 feature importance stability:")
    for _, r in fi_stability.head(10).iterrows():
        risk = " <-- risiko leakage/proxy" if r["feature"] in LEAKAGE_RISK_FEATURES else ""
        lines.append(f"- {r['feature']:<38} mean={r['importance_mean']:.4f} | pct_mean={r['importance_pct_mean']:.2f}%{risk}")
    lines.append("")
    lines.append("F. KESIMPULAN")
    lines.append("-" * 96)
    lines.append(kesimpulan)
    lines.append("")
    lines.append("Catatan interpretasi:")
    lines.append("Jika model raw 21 terlihat sangat bagus, hasil itu tidak otomatis berarti model awal lebih baik.")
    lines.append("Karena model raw masih memakai gaji dan kolom konstan/tidak informatif, performa perlu dibaca")
    lines.append("sebagai pembanding metodologis. Model final 4 skor tetap lebih bersih karena menghapus")
    lines.append("gaji, membuang kolom konstan, dan menghindari pembacaan fitur mentah secara langsung.")
    lines.append("")
    lines.append("G. OUTPUT")
    lines.append("-" * 96)
    lines.append(f"Folder output: {OUTPUT_DIR}")
    lines.append("- R0_pipeline_audit_raw21.csv")
    lines.append("- R1_korelasi_fitur_target_raw21.csv")
    lines.append("- R2_one_node_leakage_detection_raw21.csv")
    lines.append("- R4_baseline_train_test_gap_raw21.csv")
    lines.append("- R5_learning_curve_raw21.csv")
    lines.append("- R6_multi_random_state_individual_raw21.csv")
    lines.append("- R7_checkpoint_summary_raw21.csv")
    lines.append("- R8_feature_importance_stability_raw21.csv")
    lines.append("- R_laporan_analisis_robustness_raw21.txt")

    text = "\n".join(lines)
    with open(os.path.join(OUTPUT_DIR, "R_laporan_analisis_robustness_raw21.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    print("\n" + text)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    start_all = time.time()

    sep("MULAI — ROBUSTNESS MODEL PEMBANDING RAW 21 VARIABEL")
    print(f"  Output akan disimpan ke: {OUTPUT_DIR}")

    X, y, cat_features, num_features, pipeline_audit = prepare_raw_dataset()

    df_corr, df_one = bagian_audit_leakage_raw(X, y)

    df_gap, hasil_baseline = bagian_baseline_train_test_gap_raw(X, y, cat_features)

    df_lc = bagian_learning_curve_raw(X, y, cat_features)

    df_rs, df_fi_rs = bagian_stability_multi_rs_raw(X, y, cat_features)

    df_checkpoint = bagian_tren_stabilitas_raw(df_rs)

    fi_stability = bagian_feature_importance_stability_raw(df_fi_rs)

    bagian_ringkasan_robustness_raw(
        pipeline_audit=pipeline_audit,
        df_corr=df_corr,
        df_one=df_one,
        df_gap=df_gap,
        hasil_baseline=hasil_baseline,
        df_lc=df_lc,
        df_rs=df_rs,
        df_checkpoint=df_checkpoint,
        fi_stability=fi_stability,
    )

    sep("SELESAI — ROBUSTNESS RAW 21")
    print(f"  Output           : {OUTPUT_DIR}")
    print(f"  Durasi total     : {time.time() - start_all:.2f} detik")
    print("  Catatan          : ini model pembanding awal, bukan model final.")


if __name__ == "__main__":
    main()
