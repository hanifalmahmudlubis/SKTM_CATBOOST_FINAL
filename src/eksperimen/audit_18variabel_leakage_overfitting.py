"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          audit_18variabel_leakage_overfitting.py                            ║
║  Audit 18 Variabel Aktif Sebelum Eksperimen Bobot Skor Diratakan            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Tujuan:                                                                     ║
║  1. Mengecek data leakage pada 18 variabel aktif.                            ║
║  2. Mengecek apakah model berbasis 18 variabel mentah mengalami overfitting. ║
║  3. Menguji fitur yang terlalu dekat dengan target sebelum membuat bobot      ║
║     4 skor baru yang lebih merata.                                           ║
║  4. Menyediakan output CSV, grafik, dan ringkasan untuk bimbingan.           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Variabel tidak digunakan:                                                   ║
║  - gaji                             : dikeluarkan karena risiko leakage.     ║
║  - gaji untuk makan                 : dikeluarkan karena konstan.            ║
║  - anggota keluarga penerima beasiswa: dikeluarkan karena konstan.           ║
║                                                                            ║
║  Variabel yang diaudit = 18 variabel aktif non-gaji dan non-konstan.         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan dari root project:                                                 ║
║      python src/audit_18variabel_leakage_overfitting.py                      ║
║                                                                            ║
║  Output:                                                                     ║
║      outputs/audit_18variabel_leakage_overfitting/                           ║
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


# ── Direktori project ────────────────────────────────────────────────────────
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

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "audit_18variabel_leakage_overfitting")
MODEL_DIR = os.path.join(OUTPUT_DIR, "candidate_model")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Dataset dan target ───────────────────────────────────────────────────────
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
N_SPLITS_KFOLD = 5
MULTI_RS = list(range(1, 31))   # ubah menjadi range(1, 101) jika mau 100 RS


# ── Variabel awal administrasi ───────────────────────────────────────────────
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

# Variabel yang tidak diaudit sebagai fitur aktif.
REMOVED_FEATURES = [
    "gaji",
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

# 18 variabel aktif untuk diaudit.
ACTIVE_18_FEATURES = [
    "pekerjaan",
    "tempat tinggal",
    "atap",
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
    "mampu beli baju 2x setahun",
    "bahan bakar memasak sehari hari",
]

# gaji tetap bisa muncul di audit referensi untuk membuktikan kenapa dia dibuang.
REFERENCE_LEAKAGE_FEATURES = ["gaji"]


# ── Parameter CatBoost untuk model 18 variabel mentah ────────────────────────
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


# ── Warna plot ───────────────────────────────────────────────────────────────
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

def sep(title: str, width: int = 84) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 78) -> None:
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
    """
    Encode aman untuk audit statistik sederhana.
    Untuk fitur kategorikal, kategori diubah menjadi kode angka.
    Ini bukan untuk training final, hanya untuk audit.
    """
    if str(s.dtype) in ("object", "string", "category"):
        return s.astype(str).fillna("__missing__").astype("category").cat.codes
    return pd.to_numeric(s, errors="coerce").fillna(-999)


def safe_roc_auc(y_true, y_prob) -> float:
    try:
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


def fmt4(v: Any) -> str:
    try:
        if pd.isna(v):
            return "-"
        return f"{float(v):.4f}"
    except Exception:
        return "-"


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


def detect_constant_columns(df: pd.DataFrame, cols: List[str]) -> List[str]:
    constants = []
    for col in cols:
        if col not in df.columns:
            continue
        if df[col].nunique(dropna=False) <= 1:
            constants.append(col)
    return constants


def get_cat_features(df: pd.DataFrame, features: List[str]) -> List[str]:
    return [
        c for c in features
        if c in df.columns and str(df[c].dtype) in ("object", "string", "category", "str")
    ]


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — LOAD DATA DAN CLEANING AWAL
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean_data() -> pd.DataFrame:
    sep("BAGIAN 1 — LOAD DATA DAN CLEANING AWAL")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    print(f"  Ukuran awal: {df.shape[0]} baris × {df.shape[1]} kolom")

    required = ADMIN_FEATURES + [TARGET_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    # Missing value
    mv = df.isna().sum()
    mv_df = mv[mv > 0].reset_index()
    if not mv_df.empty:
        mv_df.columns = ["kolom", "jumlah_missing"]
    else:
        mv_df = pd.DataFrame(columns=["kolom", "jumlah_missing"])
    mv_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

    if mv.sum() == 0:
        print("  Missing value: tidak ada.")
    else:
        print(f"  Missing value: {int(mv.sum())} nilai. Detail -> 01_missing_value.csv")

    # Duplikasi
    dup = int(df.duplicated().sum())
    pd.DataFrame([{"jumlah_duplikasi": dup}]).to_csv(
        os.path.join(OUTPUT_DIR, "02_duplikasi.csv"),
        index=False,
    )
    print(f"  Duplikasi baris: {dup}")

    # Konstan
    constants = detect_constant_columns(df, ADMIN_FEATURES)
    constant_rows = []
    print("\n  Cek kolom konstan:")
    if constants:
        for col in constants:
            vals = df[col].dropna().unique().tolist()
            print(f"    - {col}: {vals}")
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, vals)),
                "status": "konstan",
            })
    else:
        print("    Tidak ada kolom konstan.")

    pd.DataFrame(constant_rows).to_csv(
        os.path.join(OUTPUT_DIR, "03_kolom_konstan.csv"),
        index=False,
    )

    # Encode target
    df["target"] = df[TARGET_COL].map(LABEL_MAP)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Nilai target tidak sesuai LABEL_MAP: {bad}")

    # Validasi jumlah 18 fitur
    active_missing = [c for c in ACTIVE_18_FEATURES if c not in df.columns]
    if active_missing:
        raise ValueError("ACTIVE_18_FEATURES tidak ditemukan: " + str(active_missing))

    print(f"\n  Variabel aktif untuk audit: {len(ACTIVE_18_FEATURES)}")
    for i, col in enumerate(ACTIVE_18_FEATURES, 1):
        print(f"    {i:>2}. {col}")

    # Simpan info fitur
    feature_info = []
    for col in ACTIVE_18_FEATURES:
        feature_info.append({
            "fitur": col,
            "dtype": str(df[col].dtype),
            "n_unique": df[col].nunique(dropna=False),
            "contoh_nilai": ", ".join(map(str, df[col].dropna().unique().tolist()[:20])),
        })
    pd.DataFrame(feature_info).to_csv(
        os.path.join(OUTPUT_DIR, "04_info_18_variabel_aktif.csv"),
        index=False,
    )

    return df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — AUDIT LEAKAGE: ONE-NODE, KORELASI, MUTUAL INFO
# ══════════════════════════════════════════════════════════════════════════════

def one_node_tree_audit(df: pd.DataFrame, audit_features: List[str]) -> pd.DataFrame:
    y = df["target"].copy()
    rows = []

    for col in audit_features:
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
            "source": "active_18" if col in ACTIVE_18_FEATURES else "reference_removed",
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


def correlation_mutual_info_audit(df: pd.DataFrame, audit_features: List[str]) -> pd.DataFrame:
    y = df["target"].copy()

    X_enc = pd.DataFrame({
        col: encode_series_for_audit(df[col])
        for col in audit_features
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
            "source": "active_18" if col in ACTIVE_18_FEATURES else "reference_removed",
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


def run_leakage_audit(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 2 — AUDIT DATA LEAKAGE 18 VARIABEL")

    audit_features = ACTIVE_18_FEATURES + REFERENCE_LEAKAGE_FEATURES

    sub("2.1 One-node Decision Tree Audit")
    tree_df = one_node_tree_audit(df, audit_features)
    tree_df.to_csv(os.path.join(OUTPUT_DIR, "05_leakage_one_node_tree.csv"), index=False)
    print(tree_df.round(4).to_string(index=False))

    sub("2.2 Spearman Correlation dan Mutual Information")
    corr_df = correlation_mutual_info_audit(df, audit_features)
    corr_df.to_csv(os.path.join(OUTPUT_DIR, "06_leakage_correlation_mutual_info.csv"), index=False)
    print(corr_df.round(4).to_string(index=False))

    # Plot one-node top
    top = tree_df.sort_values("one_node_accuracy", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    colors = [
        WARNA["tidak"] if s == "reference_removed" else WARNA["primer"]
        for s in top["source"]
    ]
    ax.barh(top["feature"], top["one_node_accuracy"], color=colors, edgecolor="white")
    ax.axvline(0.95, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Sangat tinggi >= 0.95")
    ax.axvline(0.90, linestyle="--", linewidth=1.5, color=WARNA["oranye"], label="Tinggi >= 0.90")
    ax.axvline(0.85, linestyle="--", linewidth=1.5, color=WARNA["abu"], label="Sedang >= 0.85")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Accuracy Decision Tree 1 Node")
    ax.set_title("Leakage Audit 18 Variabel — One-node Decision Tree", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "05_leakage_one_node_tree.png")

    # Plot korelasi
    top_corr = corr_df.sort_values("spearman_abs", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    colors = [
        WARNA["tidak"] if s == "reference_removed" else WARNA["sekunder"]
        for s in top_corr["source"]
    ]
    ax.barh(top_corr["feature"], top_corr["spearman_abs"], color=colors, edgecolor="white")
    ax.axvline(0.90, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Sangat tinggi >= 0.90")
    ax.axvline(0.75, linestyle="--", linewidth=1.5, color=WARNA["oranye"], label="Tinggi >= 0.75")
    ax.axvline(0.60, linestyle="--", linewidth=1.5, color=WARNA["abu"], label="Sedang >= 0.60")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("|Spearman correlation| terhadap target")
    ax.set_title("Leakage Audit 18 Variabel — Korelasi terhadap Target", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "06_leakage_correlation.png")

    return tree_df, corr_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — SINGLE-FEATURE MODEL AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def train_single_feature_model(df: pd.DataFrame, feature: str) -> Dict[str, Any]:
    X = df[[feature]].copy()
    y = df["target"].copy()

    cat_features = [feature] if feature in get_cat_features(df, [feature]) else []

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    params = CB_PARAMS.copy()
    params["verbose"] = False
    params["depth"] = 2
    params["rsm"] = 1.0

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

    return {
        "feature": feature,
        "n_unique": df[feature].nunique(dropna=False),
        "is_categorical": feature in cat_features,
        "test_accuracy": test_m["accuracy"],
        "test_f1_tidak": test_m["f1_tidak"],
        "test_roc_auc": test_m["roc_auc"],
        "test_precision_tidak": test_m["precision_tidak"],
        "test_recall_tidak": test_m["recall_tidak"],
        "train_accuracy": train_m["accuracy"],
        "train_f1_tidak": train_m["f1_tidak"],
        "train_roc_auc": train_m["roc_auc"],
        "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
        "best_iteration": model.get_best_iteration(),
    }


def run_single_feature_model_audit(df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 3 — SINGLE-FEATURE MODEL AUDIT")

    rows = []
    for i, feature in enumerate(ACTIVE_18_FEATURES, start=1):
        row = train_single_feature_model(df, feature)
        rows.append(row)

        print(
            f"  [{i:>2}/{len(ACTIVE_18_FEATURES)}] {feature:<35} "
            f"Acc={row['test_accuracy']:.4f} | "
            f"F1 Tidak={row['test_f1_tidak']:.4f} | "
            f"AUC={row['test_roc_auc']:.4f}"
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

    out.to_csv(os.path.join(OUTPUT_DIR, "07_single_feature_model_audit.csv"), index=False)

    # Plot
    top = out.sort_values("test_accuracy")
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.barh(top["feature"], top["test_accuracy"], edgecolor="white")
    ax.axvline(0.95, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Sangat tinggi >= 0.95")
    ax.axvline(0.90, linestyle="--", linewidth=1.5, color=WARNA["oranye"], label="Tinggi >= 0.90")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Accuracy Single-Feature CatBoost")
    ax.set_title("Single-Feature Model Audit — 18 Variabel", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "07_single_feature_model_audit.png")

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — MODEL 18 VARIABEL: TRAINING DAN OVERFITTING CHECK
# ══════════════════════════════════════════════════════════════════════════════

def train_full_18_model(df: pd.DataFrame, random_state: int = RANDOM_STATE, verbose: bool = False) -> Dict[str, Any]:
    X = df[ACTIVE_18_FEATURES].copy()
    y = df["target"].copy()

    cat_features = get_cat_features(df, ACTIVE_18_FEATURES)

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

    return {
        "model": model,
        "cat_features": cat_features,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_metrics": train_m,
        "test_metrics": test_m,
        "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "best_iteration": model.get_best_iteration(),
        "tree_count": getattr(model, "tree_count_", None),
    }


def run_full_model_overfitting_audit(df: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 4 — MODEL 18 VARIABEL DAN OVERFITTING CHECK")

    result = train_full_18_model(df, RANDOM_STATE, verbose=True)

    m = result["test_metrics"]
    cm = result["confusion"]

    print("\n  Hasil Test Set Model 18 Variabel:")
    print(f"  Accuracy        : {m['accuracy']:.4f}")
    print(f"  F1 Tidak Layak  : {m['f1_tidak']:.4f}")
    print(f"  ROC-AUC         : {m['roc_auc']:.4f}")
    print(f"  Precision Tidak : {m['precision_tidak']:.4f}")
    print(f"  Recall Tidak    : {m['recall_tidak']:.4f}")
    print(f"  Confusion Matrix: TN={cm['TN']} | FP={cm['FP']} | FN={cm['FN']} | TP={cm['TP']}")

    # Report
    test_pool = Pool(result["X_test"], result["y_test"], cat_features=result["cat_features"])
    y_pred = result["model"].predict(test_pool)

    report = classification_report(
        result["y_test"],
        y_pred,
        target_names=["Tidak Layak", "Layak"],
        digits=4,
        zero_division=0,
    )
    with open(os.path.join(OUTPUT_DIR, "08_classification_report_18variabel.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # Metrik dan gap
    metric_row = {
        **{f"train_{k}": v for k, v in result["train_metrics"].items()},
        **{f"test_{k}": v for k, v in result["test_metrics"].items()},
        "gap_accuracy": abs(result["train_metrics"]["accuracy"] - result["test_metrics"]["accuracy"]),
        "gap_f1_tidak": abs(result["train_metrics"]["f1_tidak"] - result["test_metrics"]["f1_tidak"]),
        "gap_roc_auc": abs(result["train_metrics"]["roc_auc"] - result["test_metrics"]["roc_auc"]),
        **result["confusion"],
        "best_iteration": result["best_iteration"],
        "tree_count": result["tree_count"],
    }
    pd.DataFrame([metric_row]).to_csv(os.path.join(OUTPUT_DIR, "09_metrik_holdout_18variabel.csv"), index=False)

    gap_rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        train_v = result["train_metrics"][metric]
        test_v = result["test_metrics"][metric]
        gap = abs(train_v - test_v)
        gap_rows.append({
            "metric": metric,
            "train": train_v,
            "test": test_v,
            "gap_abs": gap,
            "status": (
                "AMAN" if gap <= 0.05 else
                "WASPADA" if gap <= 0.10 else
                "INDIKASI OVERFITTING"
            ),
        })

    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(os.path.join(OUTPUT_DIR, "10_train_test_gap_18variabel.csv"), index=False)

    print("\n  Train vs Test Gap:")
    print(gap_df.round(4).to_string(index=False))

    # Plot gap
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(gap_df))
    w = 0.35
    ax.bar(x - w/2, gap_df["train"], width=w, label="Train", edgecolor="white")
    ax.bar(x + w/2, gap_df["test"], width=w, label="Test", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(gap_df["metric"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Train vs Test Gap — Model 18 Variabel", fontweight="bold")
    ax.legend()

    for i, row in gap_df.iterrows():
        ax.text(i, max(row["train"], row["test"]) + 0.02, f"gap={row['gap_abs']:.3f}",
                ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "10_train_test_gap_18variabel.png")

    # Confusion matrix plot
    tn, fp, fn, tp = result["confusion"]["TN"], result["confusion"]["FP"], result["confusion"]["FN"], result["confusion"]["TP"]
    fig, ax = plt.subplots(figsize=(6, 5))
    mat = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Tidak", "Pred Layak"])
    ax.set_yticklabels(["Aktual Tidak", "Aktual Layak"])
    ax.set_title("Confusion Matrix — Model 18 Variabel", fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    save_fig(fig, "09_confusion_matrix_18variabel.png")

    # Feature importance
    fi = result["model"].get_feature_importance(
        Pool(result["X_test"], result["y_test"], cat_features=result["cat_features"]),
        type="PredictionValuesChange",
    )
    fi_df = pd.DataFrame({
        "feature": ACTIVE_18_FEATURES,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "11_feature_importance_18variabel.csv"), index=False)

    # Plot FI
    top = fi_df.head(18).sort_values("importance")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["feature"], top["importance"], edgecolor="white")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Feature Importance — Model 18 Variabel", fontweight="bold")
    max_v = max(top["importance"].max(), 1e-6)
    for y, v in enumerate(top["importance"]):
        ax.text(v + max_v*0.01, y, f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "11_feature_importance_18variabel.png")

    return result, gap_df, fi_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — K-FOLD DAN MULTI-RANDOM-STATE
# ══════════════════════════════════════════════════════════════════════════════

def run_kfold_18_model(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 5 — K-FOLD MODEL 18 VARIABEL")

    X = df[ACTIVE_18_FEATURES].copy()
    y = df["target"].copy()
    cat_features = get_cat_features(df, ACTIVE_18_FEATURES)

    skf = StratifiedKFold(n_splits=N_SPLITS_KFOLD, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train,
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

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        row = {
            "fold": fold,
            **metrics,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "best_iteration": model.get_best_iteration(),
        }
        rows.append(row)

        print(
            f"  Fold {fold}: "
            f"Acc={metrics['accuracy']:.4f} | "
            f"F1 Tidak={metrics['f1_tidak']:.4f} | "
            f"AUC={metrics['roc_auc']:.4f}"
        )

    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(OUTPUT_DIR, "12_kfold_detail_18variabel.csv"), index=False)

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
    agg.to_csv(os.path.join(OUTPUT_DIR, "13_kfold_agregat_18variabel.csv"), index=False)

    print("\n  Ringkasan K-Fold:")
    print(agg.round(4).to_string(index=False))

    return detail, agg


def train_eval_rs_18_model(df: pd.DataFrame, random_state: int) -> Dict[str, Any]:
    result = train_full_18_model(df, random_state=random_state, verbose=False)
    train_m = result["train_metrics"]
    test_m = result["test_metrics"]

    return {
        "random_state": random_state,
        **test_m,
        "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
        "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
        "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
        **result["confusion"],
        "best_iteration": result["best_iteration"],
    }


def run_multi_random_state_18_model(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 6 — MULTI-RANDOM-STATE MODEL 18 VARIABEL")

    rows = []

    for i, rs in enumerate(MULTI_RS, start=1):
        row = train_eval_rs_18_model(df, rs)
        rows.append(row)

        print(
            f"  [{i:>2}/{len(MULTI_RS)}] RS={rs:<3} "
            f"Acc={row['accuracy']:.4f} | "
            f"F1 Tidak={row['f1_tidak']:.4f} | "
            f"AUC={row['roc_auc']:.4f} | "
            f"Gap F1={row['gap_f1_tidak']:.4f}"
        )

    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(OUTPUT_DIR, "14_multi_random_state_detail_18variabel.csv"), index=False)

    agg_rows = []
    for metric in [
        "accuracy", "f1_tidak", "roc_auc",
        "precision_tidak", "recall_tidak",
        "gap_accuracy", "gap_f1_tidak", "gap_roc_auc",
    ]:
        agg_rows.append({
            "metric": metric,
            "mean": detail[metric].mean(),
            "std": detail[metric].std(),
            "min": detail[metric].min(),
            "max": detail[metric].max(),
        })

    agg = pd.DataFrame(agg_rows)
    agg.to_csv(os.path.join(OUTPUT_DIR, "15_multi_random_state_agregat_18variabel.csv"), index=False)

    print("\n  Ringkasan Multi-Random-State:")
    print(agg.round(4).to_string(index=False))

    # Plot trend
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(detail["random_state"], detail["accuracy"], marker="o", label="Accuracy")
    ax.plot(detail["random_state"], detail["f1_tidak"], marker="o", label="F1 Tidak Layak")
    ax.plot(detail["random_state"], detail["roc_auc"], marker="o", label="ROC-AUC")
    ax.axhline(0.85, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Target 0.85")
    ax.set_xlabel("Random State")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Robustness Multi-Random-State — Model 18 Variabel", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "15_trend_multi_random_state_18variabel.png")

    return detail, agg


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — PERMUTATION IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def run_permutation_importance_18_model(train_result: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 7 — PERMUTATION IMPORTANCE MODEL 18 VARIABEL")

    model = train_result["model"]
    X_test = train_result["X_test"]
    y_test = train_result["y_test"]
    cat_features = train_result["cat_features"]

    class CatBoostWrapper:
        def __init__(self, cb_model, cat_features):
            self.cb_model = cb_model
            self.cat_features = cat_features

        def predict(self, X):
            return self.cb_model.predict(Pool(X, cat_features=self.cat_features))

        def score(self, X, y):
            pred = self.predict(X)
            return f1_score(y, pred, pos_label=0, zero_division=0)

    wrapper = CatBoostWrapper(model, cat_features)

    result = permutation_importance(
        wrapper,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
    )

    pi_df = pd.DataFrame({
        "feature": ACTIVE_18_FEATURES,
        "importance_mean_f1_tidak_drop": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean_f1_tidak_drop", ascending=False).reset_index(drop=True)

    pi_df.to_csv(os.path.join(OUTPUT_DIR, "16_permutation_importance_18variabel.csv"), index=False)

    print(pi_df.round(4).to_string(index=False))

    top = pi_df.sort_values("importance_mean_f1_tidak_drop")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(
        top["feature"],
        top["importance_mean_f1_tidak_drop"],
        xerr=top["importance_std"],
        edgecolor="white",
    )
    ax.set_xlabel("Rata-rata penurunan F1 Tidak Layak")
    ax.set_title("Permutation Importance — Model 18 Variabel", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "16_permutation_importance_18variabel.png")

    return pi_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════

def write_final_summary(
    leakage_tree: pd.DataFrame,
    leakage_corr: pd.DataFrame,
    single_feature: pd.DataFrame,
    train_result: Dict[str, Any],
    gap_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    kfold_agg: pd.DataFrame,
    rs_agg: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 8 — RINGKASAN AKHIR AUDIT 18 VARIABEL")

    m = train_result["test_metrics"]
    cm = train_result["confusion"]

    top_tree_active = leakage_tree[leakage_tree["source"] == "active_18"].iloc[0]
    top_corr_active = leakage_corr[leakage_corr["source"] == "active_18"].iloc[0]
    top_single = single_feature.iloc[0]
    top_fi = fi_df.iloc[0]
    top_perm = perm_df.iloc[0]
    f1_gap = gap_df[gap_df["metric"] == "f1_tidak"].iloc[0]
    f1_kfold = kfold_agg[kfold_agg["metric"] == "f1_tidak"].iloc[0]
    f1_rs = rs_agg[rs_agg["metric"] == "f1_tidak"].iloc[0]

    lines = []
    lines.append("RINGKASAN AKHIR — AUDIT 18 VARIABEL AKTIF")
    lines.append("=" * 84)
    lines.append("")
    lines.append("A. VARIABEL YANG DIAUDIT")
    lines.append("-" * 84)
    lines.append("18 variabel aktif:")
    for i, col in enumerate(ACTIVE_18_FEATURES, 1):
        lines.append(f"{i:>2}. {col}")
    lines.append("")
    lines.append("Variabel yang tidak dipakai sebagai fitur aktif:")
    for col in REMOVED_FEATURES:
        lines.append(f"- {col}")
    lines.append("")
    lines.append("B. AUDIT LEAKAGE")
    lines.append("-" * 84)
    lines.append(f"One-node tertinggi aktif : {top_tree_active['feature']}")
    lines.append(f"One-node accuracy        : {top_tree_active['one_node_accuracy']:.4f}")
    lines.append(f"One-node risk            : {top_tree_active['risk_level']}")
    lines.append(f"Korelasi tertinggi aktif : {top_corr_active['feature']}")
    lines.append(f"|Spearman|               : {top_corr_active['spearman_abs']:.4f}")
    lines.append(f"Correlation risk         : {top_corr_active['risk_level']}")
    lines.append("")
    lines.append("C. SINGLE-FEATURE MODEL")
    lines.append("-" * 84)
    lines.append(f"Fitur tunggal terkuat    : {top_single['feature']}")
    lines.append(f"Accuracy                 : {top_single['test_accuracy']:.4f}")
    lines.append(f"F1 Tidak Layak           : {top_single['test_f1_tidak']:.4f}")
    lines.append(f"ROC-AUC                  : {top_single['test_roc_auc']:.4f}")
    lines.append(f"Risk                     : {top_single['risk_level']}")
    lines.append("")
    lines.append("D. MODEL 18 VARIABEL")
    lines.append("-" * 84)
    lines.append(f"Accuracy test            : {m['accuracy']:.4f}")
    lines.append(f"F1 Tidak Layak test      : {m['f1_tidak']:.4f}")
    lines.append(f"ROC-AUC test             : {m['roc_auc']:.4f}")
    lines.append(f"Precision Tidak          : {m['precision_tidak']:.4f}")
    lines.append(f"Recall Tidak             : {m['recall_tidak']:.4f}")
    lines.append(f"Confusion Matrix         : TN={cm['TN']} | FP={cm['FP']} | FN={cm['FN']} | TP={cm['TP']}")
    lines.append(f"Gap F1 Tidak Layak       : {f1_gap['gap_abs']:.4f} ({f1_gap['status']})")
    lines.append("")
    lines.append("E. FEATURE IMPORTANCE MODEL 18 VARIABEL")
    lines.append("-" * 84)
    lines.append(f"Feature importance top   : {top_fi['feature']}")
    lines.append(f"Importance               : {top_fi['importance']:.4f}")
    lines.append(f"Importance pct           : {top_fi['importance_pct']:.2f}%")
    lines.append(f"Permutation top          : {top_perm['feature']}")
    lines.append(f"Permutation F1 drop      : {top_perm['importance_mean_f1_tidak_drop']:.4f}")
    lines.append("")
    lines.append("F. VALIDASI STABILITAS")
    lines.append("-" * 84)
    lines.append(f"K-Fold F1 Tidak          : {f1_kfold['mean']:.4f} ± {f1_kfold['std']:.4f}")
    lines.append(f"Multi-RS F1 Tidak        : {f1_rs['mean']:.4f} ± {f1_rs['std']:.4f}")
    lines.append(f"Multi-RS F1 min-max      : {f1_rs['min']:.4f} - {f1_rs['max']:.4f}")
    lines.append("")
    lines.append("G. INTERPRETASI KRITIS")
    lines.append("-" * 84)
    lines.append("1. Jika satu variabel aktif memiliki one-node accuracy >= 0.90, variabel tersebut")
    lines.append("   perlu dicurigai sebagai target-proxy kuat.")
    lines.append("2. Jika gap train-test kecil tetapi performa single-feature sangat tinggi, masalah")
    lines.append("   bukan overfitting, tetapi kemungkinan variabel terlalu dekat dengan aturan target.")
    lines.append("3. Hasil audit ini menjadi dasar sebelum bobot skor diratakan.")
    lines.append("4. Bobot skor jangan diratakan hanya berdasarkan keinginan grafik terlihat cantik.")
    lines.append("   Bobot harus mempertimbangkan risiko leakage, kontribusi domain, dan stabilitas model.")
    lines.append("")
    lines.append("H. FILE OUTPUT PENTING")
    lines.append("-" * 84)
    lines.append("- 05_leakage_one_node_tree.csv")
    lines.append("- 06_leakage_correlation_mutual_info.csv")
    lines.append("- 07_single_feature_model_audit.csv")
    lines.append("- 09_metrik_holdout_18variabel.csv")
    lines.append("- 10_train_test_gap_18variabel.csv")
    lines.append("- 11_feature_importance_18variabel.csv")
    lines.append("- 13_kfold_agregat_18variabel.csv")
    lines.append("- 15_multi_random_state_agregat_18variabel.csv")
    lines.append("- 16_permutation_importance_18variabel.csv")
    lines.append("")

    summary = "\n".join(lines)
    print(summary)

    path = os.path.join(OUTPUT_DIR, "Z_RINGKASAN_AUDIT_18_VARIABEL.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"\n  [TXT] {path}")


def save_candidate_model(train_result: Dict[str, Any]) -> None:
    model_path = os.path.join(MODEL_DIR, "catboost_audit_18variabel.cbm")
    meta_path = os.path.join(MODEL_DIR, "metadata_audit_18variabel.pkl")

    train_result["model"].save_model(model_path)

    meta = {
        "model_variant": "Audit 18 Variabel Mentah",
        "feature_cols": ACTIVE_18_FEATURES,
        "cat_features": train_result["cat_features"],
        "target_col": TARGET_COL,
        "label_map": LABEL_MAP,
        "label_inv": LABEL_INV,
        "removed_features": REMOVED_FEATURES,
        "cb_params": CB_PARAMS,
        "test_metrics": train_result["test_metrics"],
        "train_metrics": train_result["train_metrics"],
        "confusion": train_result["confusion"],
        "note": "Model ini hanya untuk audit leakage/overfitting, bukan otomatis model final.",
    }

    joblib.dump(meta, meta_path)

    print(f"  [MODEL] {model_path}")
    print(f"  [META] {meta_path}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI AUDIT 18 VARIABEL — LEAKAGE DAN OVERFITTING")

    df = load_and_clean_data()

    leakage_tree, leakage_corr = run_leakage_audit(df)
    single_feature = run_single_feature_model_audit(df)

    train_result, gap_df, fi_df = run_full_model_overfitting_audit(df)

    kfold_detail, kfold_agg = run_kfold_18_model(df)
    rs_detail, rs_agg = run_multi_random_state_18_model(df)

    perm_df = run_permutation_importance_18_model(train_result)

    save_candidate_model(train_result)

    write_final_summary(
        leakage_tree=leakage_tree,
        leakage_corr=leakage_corr,
        single_feature=single_feature,
        train_result=train_result,
        gap_df=gap_df,
        fi_df=fi_df,
        kfold_agg=kfold_agg,
        rs_agg=rs_agg,
        perm_df=perm_df,
    )

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File pertama yang perlu dibaca:")
    print("  - Z_RINGKASAN_AUDIT_18_VARIABEL.txt")
    print("  - 05_leakage_one_node_tree.csv")
    print("  - 06_leakage_correlation_mutual_info.csv")
    print("  - 07_single_feature_model_audit.csv")
    print("  - 10_train_test_gap_18variabel.csv")
    print("  - 15_multi_random_state_agregat_18variabel.csv")


if __name__ == "__main__":
    main()
