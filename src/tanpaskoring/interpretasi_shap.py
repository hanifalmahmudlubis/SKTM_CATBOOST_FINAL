
"""
interpretasi_shap_RAW22_PEMBANDING_OUTPUT_MODELAWAL.py
======================================================

Interpretasi SHAP untuk model pembanding awal SKTM.

Model yang diinterpretasi:
    CatBoost RAW 21 variabel mentah langsung
    dari dataset 22 kolom:
        21 variabel administrasi + 1 target

Tujuan:
    Membuat interpretasi SHAP sebagai pembanding terhadap model final 4 skor.

Karakter model awal:
    - Tidak membuang gaji
    - Tidak membuang gaji untuk makan
    - Tidak membuang anggota keluarga penerima beasiswa
    - Tidak membuat 4 skor komposit
    - Tidak memakai skor total
    - CatBoost membaca 21 variabel mentah secara langsung
    - SHAP dihitung langsung pada 21 variabel mentah

Output:
    C:\\Users\\MSIGAMING\\Documents\\POLMED\\SKRIPSI\\PROGRAM\\SKTM_CATBOOST_FINAL\\outputs\\modelawal

Jalankan:
    python interpretasi_shap_RAW22_PEMBANDING_OUTPUT_MODELAWAL.py

Catatan:
    Ini model pembanding, bukan model final.
    Jika gaji muncul dominan pada SHAP, itu menjadi bukti risiko leakage/proxy,
    bukan bukti bahwa model awal lebih sehat.
"""

from __future__ import annotations

import os
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — PATH DAN KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name.lower() == "src":
    BASE_DIR = SCRIPT_DIR.parent
else:
    BASE_DIR = SCRIPT_DIR

# Output sesuai permintaan user.
OUTPUT_DIR = Path(r"C:\Users\MSIGAMING\Documents\POLMED\SKRIPSI\PROGRAM\SKTM_CATBOOST_FINAL\outputs\modelawal")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH_CANDIDATES = [
    BASE_DIR / "data" / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    BASE_DIR / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    Path.cwd() / "data" / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    Path.cwd() / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
]

MODEL_PATH_CANDIDATES = [
    BASE_DIR / "models_perbandingan_raw22" / "catboost_raw21_pembanding.cbm",
    BASE_DIR / "catboost_raw21_pembanding.cbm",
    BASE_DIR / "outputs" / "perbandingan_raw22" / "catboost_raw21_pembanding.cbm",
    Path.cwd() / "models_perbandingan_raw22" / "catboost_raw21_pembanding.cbm",
    Path.cwd() / "catboost_raw21_pembanding.cbm",
]

METADATA_PATH_CANDIDATES = [
    BASE_DIR / "models_perbandingan_raw22" / "model_metadata_raw21_pembanding.pkl",
    BASE_DIR / "outputs" / "perbandingan_raw22" / "pipeline_meta_raw21_pembanding.pkl",
    BASE_DIR / "model_metadata_raw21_pembanding.pkl",
    Path.cwd() / "models_perbandingan_raw22" / "model_metadata_raw21_pembanding.pkl",
    Path.cwd() / "outputs" / "perbandingan_raw22" / "pipeline_meta_raw21_pembanding.pkl",
]

TARGET_COL = "status kelayakan"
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

LEAKAGE_RISK_FEATURES = ["gaji"]
CONSTANT_RISK_FEATURES = ["gaji untuk makan", "anggota keluarga penerima beasiswa"]

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
N_SAMPLE_SHAP = 100
MAX_DISPLAY = 15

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
    "grid.alpha": 0.25,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ══════════════════════════════════════════════════════════════════════════════
# UTILITAS UMUM
# ══════════════════════════════════════════════════════════════════════════════

def sep(teks: str, lebar: int = 96) -> None:
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)


def sub(teks: str, lebar: int = 88) -> None:
    print("\n" + "─" * lebar)
    print(f"  {teks}")
    print("─" * lebar)


def cari_file(candidates, nama: str, required: bool = True):
    for path in candidates:
        path = Path(path)
        if path.exists():
            return path

    if required:
        daftar = "\n".join([f"    - {p}" for p in candidates])
        raise FileNotFoundError(f"{nama} tidak ditemukan. Lokasi yang dicari:\n{daftar}")

    return None


def simpan_fig(fig, nama_file: str) -> str:
    path = OUTPUT_DIR / nama_file
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return str(path)


def simpan_df(df: pd.DataFrame, nama_file: str) -> str:
    path = OUTPUT_DIR / nama_file
    df.to_csv(path, index=False)
    print(f"  [CSV]  {path}")
    return str(path)


def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)


def safe_roc_auc(y_true, prob_layak) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, prob_layak)
    except Exception:
        return np.nan


def hitung_metrik_ringkas(y_test, y_pred, y_prob):
    m = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_tidak_layak": float(f1_score(y_test, y_pred, pos_label=0, zero_division=0)),
        "roc_auc": float(safe_roc_auc(y_test, y_prob)),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    m.update({
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    })
    return m


def tune_threshold_f1_tidak(y_true, prob_layak) -> Tuple[float, float, pd.DataFrame]:
    rows = []
    best_thr = 0.50
    best_f1 = -1.0

    for thr in THRESHOLDS:
        pred = pred_from_threshold(prob_layak, thr)
        f0 = f1_score(y_true, pred, pos_label=0, zero_division=0)
        rows.append({
            "threshold": float(thr),
            "f1_tidak": float(f0),
        })

        if f0 > best_f1:
            best_f1 = float(f0)
            best_thr = float(thr)

    return best_thr, best_f1, pd.DataFrame(rows)


def load_metadata_aman(metadata_path):
    if metadata_path is None:
        return None

    try:
        meta = joblib.load(metadata_path)
        print(f"  [OK] Metadata berhasil dibaca -> {metadata_path}")
        return meta
    except Exception as e:
        print(f"  [WARNING] Metadata gagal dibaca: {e}")
        return None


def make_pool(X: pd.DataFrame, y=None, cat_features: Optional[List[str]] = None) -> Pool:
    if cat_features is None:
        cat_features = []
    cat_idx = [list(X.columns).index(c) for c in cat_features if c in X.columns]
    return Pool(X, y, cat_features=cat_idx)


def get_model_feature_names(model):
    try:
        names = list(model.feature_names_)
        if names and all(str(n).strip() != "" for n in names):
            return names
    except Exception:
        pass

    try:
        names = list(model.get_feature_names())
        if names and all(str(n).strip() != "" for n in names):
            return names
    except Exception:
        pass

    return None


def risk_note(feature: str) -> str:
    if feature in LEAKAGE_RISK_FEATURES:
        return "risiko_leakage_proxy"
    if feature in CONSTANT_RISK_FEATURES:
        return "kolom_konstan_tetap_dipakai"
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATASET RAW 21
# ══════════════════════════════════════════════════════════════════════════════

def load_raw_dataset(dataset_path: Path) -> Dict[str, Any]:
    sep("BAGIAN 2 — LOAD DATASET RAW 21 VARIABEL")

    df_raw = pd.read_excel(dataset_path)
    n_awal = len(df_raw)
    n_cols_awal = df_raw.shape[1]

    wajib = RAW_21_FEATURES + [TARGET_COL]
    missing = [c for c in wajib if c not in df_raw.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))

    for col in df_raw.select_dtypes(include=["object"]).columns:
        df_raw[col] = df_raw[col].apply(normalisasi_teks)

    kategori_rows = []
    for col in wajib:
        for value, count in df_raw[col].value_counts(dropna=False).items():
            kategori_rows.append({"kolom": col, "nilai": value, "jumlah": int(count)})
    simpan_df(pd.DataFrame(kategori_rows), "S0_audit_kategori_raw21.csv")

    duplicate_count = int(df_raw.duplicated().sum())
    df_raw[df_raw.duplicated()].to_csv(OUTPUT_DIR / "S0_data_duplikat_dihapus_raw21.csv", index=False)

    # Supaya pembanding fair dengan model final, duplikasi tetap dihapus.
    # Yang tidak dilakukan: buang fitur dan scoring.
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
    simpan_df(pd.DataFrame(constant_rows), "S0_kolom_konstan_tetap_dipakai_raw21.csv")

    y = df_raw[TARGET_COL].map(LABEL_MAP)
    if y.isna().any():
        bad = df_raw.loc[y.isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Ada nilai target yang tidak sesuai LABEL_MAP: {bad}")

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

    simpan_df(X, "S0_dataset_raw21_input_model.csv")
    simpan_df(df_raw[RAW_21_FEATURES + [TARGET_COL]], "S0_dataset_raw21_dengan_target.csv")

    fitur_df = pd.DataFrame({
        "urutan": range(1, len(RAW_21_FEATURES) + 1),
        "fitur": RAW_21_FEATURES,
        "jenis": ["kategorikal" if c in cat_features else "numerik" for c in RAW_21_FEATURES],
        "dipakai_model": "ya",
        "risk_note": [risk_note(c) for c in RAW_21_FEATURES],
    })
    simpan_df(fitur_df, "S0_daftar_fitur_model_shap_raw21.csv")

    audit = pd.DataFrame([{
        "n_rows_awal": n_awal,
        "n_cols_awal": n_cols_awal,
        "duplicate_count_removed": duplicate_count,
        "n_rows_after_duplicate_removal": len(df_raw),
        "n_features_model": len(RAW_21_FEATURES),
        "removed_features": "Tidak ada",
        "scoring_4_skor": "Tidak ada",
        "uses_gaji": True,
        "uses_constant_columns": True,
        "cat_features": ", ".join(cat_features),
        "num_features": ", ".join(num_features),
        "purpose": "SHAP pembanding model awal raw 21",
    }])
    simpan_df(audit, "S0_pipeline_audit_shap_raw21.csv")

    print(f"  Dataset awal              : {n_awal} baris × {n_cols_awal} kolom")
    print(f"  Duplikasi dihapus         : {duplicate_count}")
    print(f"  Data setelah duplikasi    : {len(df_raw)}")
    print(f"  Fitur model               : {len(RAW_21_FEATURES)} variabel mentah")
    print("  Fitur dibuang             : Tidak ada")
    print("  Scoring 4 skor            : Tidak ada")
    print(f"  Fitur kategorikal         : {len(cat_features)}")
    print(f"  Fitur numerik             : {len(num_features)}")
    print("  Catatan                   : gaji tetap dipakai.")

    return {
        "df_raw": df_raw,
        "X": X,
        "y": y.astype(int),
        "cat_features": cat_features,
        "num_features": num_features,
        "audit": audit,
    }


def split_raw_data(data: Dict[str, Any], meta=None) -> Dict[str, Any]:
    X = data["X"]
    y = data["y"]

    row_ids = pd.Series(np.arange(len(X)), index=X.index)

    selected_threshold = 0.50
    if meta is not None:
        try:
            selected_threshold = float(meta.get("selected_threshold", 0.50))
        except Exception:
            selected_threshold = 0.50

    X_train, X_test, y_train, y_test, row_train, row_test = train_test_split(
        X,
        y,
        row_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return {
        "X_train": X_train[RAW_21_FEATURES].copy(),
        "y_train": y_train.copy(),
        "X_test": X_test[RAW_21_FEATURES].copy(),
        "y_test": y_test.copy(),
        "row_test": row_test.copy(),
        "selected_threshold": selected_threshold,
        "feature_cols": RAW_21_FEATURES.copy(),
        "source": "excel_recreate_split_raw21",
    }


def train_raw_model_if_needed(data_test: Dict[str, Any], cat_features: List[str]) -> Tuple[CatBoostClassifier, float, str]:
    model_path = cari_file(MODEL_PATH_CANDIDATES, "Model raw pembanding .cbm", required=False)

    if model_path is not None:
        try:
            model = CatBoostClassifier()
            model.load_model(str(model_path))
            _ = model.predict_proba(make_pool(data_test["X_test"].head(3), None, cat_features))
            print(f"  [OK] Model raw pembanding berhasil dimuat -> {model_path}")
            return model, float(data_test["selected_threshold"]), str(model_path)
        except Exception as e:
            print(f"  [WARNING] Model ditemukan tetapi tidak kompatibel: {e}")

    print("  [INFO] Model raw belum tersedia/kompatibel. Melatih ulang model raw untuk SHAP.")

    X_train = data_test["X_train"]
    y_train = data_test["y_train"]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    model = CatBoostClassifier(**CB_PARAMS)
    model.fit(
        make_pool(X_tr, y_tr, cat_features),
        eval_set=make_pool(X_val, y_val, cat_features),
        plot=False,
    )

    prob_val = model.predict_proba(make_pool(X_val, y_val, cat_features))[:, 1]
    best_thr, best_f1, thr_df = tune_threshold_f1_tidak(y_val, prob_val)
    simpan_df(thr_df, "S0_threshold_tuning_validasi_raw21.csv")

    model_source = "retrained_in_shap_raw21"
    print(f"  Threshold hasil tuning ulang: {best_thr:.2f} | F1 Tidak validasi={best_f1:.4f}")
    return model, best_thr, model_source


# ══════════════════════════════════════════════════════════════════════════════
# SHAP CALCULATION
# ══════════════════════════════════════════════════════════════════════════════

def prediksi_model(model, X_data, cat_features: List[str], threshold: float = 0.50):
    prob_layak = model.predict_proba(make_pool(X_data, None, cat_features))[:, 1]
    pred = (prob_layak >= threshold).astype(int)
    return pred, prob_layak


def pilih_sample_test(X_test, y_test, row_test, n_sample=N_SAMPLE_SHAP):
    n = min(n_sample, len(X_test))

    if len(X_test) <= n:
        return X_test.copy(), y_test.copy(), row_test.copy()

    tmp = X_test.copy()
    tmp["_target_"] = y_test.values if hasattr(y_test, "values") else np.asarray(y_test)
    tmp["_row_source_"] = row_test.values if hasattr(row_test, "values") else np.asarray(row_test)

    sample = (
        tmp.groupby("_target_", group_keys=False)
           .apply(lambda d: d.sample(
               n=max(1, int(round(n * len(d) / len(tmp)))),
               random_state=RANDOM_STATE,
           ))
    )

    if len(sample) > n:
        sample = sample.sample(n=n, random_state=RANDOM_STATE)
    elif len(sample) < n:
        sisa = tmp.drop(index=sample.index)
        tambahan = sisa.sample(n=n - len(sample), random_state=RANDOM_STATE)
        sample = pd.concat([sample, tambahan], axis=0)

    sample = sample.sort_index()
    y_sample = sample["_target_"].copy()
    row_sample = sample["_row_source_"].copy()
    X_sample = sample.drop(columns=["_target_", "_row_source_"]).copy()

    return X_sample, y_sample, row_sample


def hitung_shap_native(model, X_data, cat_features: List[str]):
    pool = make_pool(X_data, None, cat_features)
    shap_raw = model.get_feature_importance(pool, type="ShapValues")
    shap_raw = np.asarray(shap_raw)

    if shap_raw.ndim == 2:
        shap_values = shap_raw[:, :-1]
        base_values = shap_raw[:, -1]
        return shap_values, base_values

    if shap_raw.ndim == 3:
        if shap_raw.shape[0] == len(X_data):
            class_idx = 1 if shap_raw.shape[1] > 1 else 0
            arr = shap_raw[:, class_idx, :]
        else:
            class_idx = 1 if shap_raw.shape[0] > 1 else 0
            arr = shap_raw[class_idx, :, :]

        shap_values = arr[:, :-1]
        base_values = arr[:, -1]
        return shap_values, base_values

    raise ValueError(f"Format SHAP CatBoost tidak dikenali: shape={shap_raw.shape}")


def buat_feature_importance(shap_values, feature_cols):
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_shap = shap_values.mean(axis=0)
    total = mean_abs.sum()

    df_imp = pd.DataFrame({
        "rank": np.arange(1, len(feature_cols) + 1),
        "fitur": feature_cols,
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_shap,
        "importance_pct": np.where(total > 0, mean_abs / total * 100, 0.0),
        "risk_note": [risk_note(c) for c in feature_cols],
    })

    df_imp = df_imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp["rank"] = np.arange(1, len(df_imp) + 1)
    df_imp["arah_rata_rata"] = np.where(
        df_imp["mean_shap"] > 0,
        "rata_rata_mendorong_layak",
        np.where(df_imp["mean_shap"] < 0, "rata_rata_mendorong_tidak_layak", "netral_rata_rata"),
    )
    return df_imp


def validasi_additivity(model, X_test, shap_values, base_values, cat_features):
    prob_model = model.predict_proba(make_pool(X_test, None, cat_features))[:, 1]
    raw_from_shap = base_values + shap_values.sum(axis=1)
    prob_from_shap = sigmoid(raw_from_shap)

    return pd.DataFrame({
        "prob_layak_model": prob_model,
        "prob_layak_dari_shap": prob_from_shap,
        "abs_diff": np.abs(prob_model - prob_from_shap),
    })


# ══════════════════════════════════════════════════════════════════════════════
# PLOT GLOBAL
# ══════════════════════════════════════════════════════════════════════════════

def plot_summary_bar(df_importance):
    top = df_importance.head(MAX_DISPLAY).sort_values("mean_abs_shap").copy()

    fig, ax = plt.subplots(figsize=(11, 7))
    colors = [
        C["merah"] if f in LEAKAGE_RISK_FEATURES else C["oranye"] if f in CONSTANT_RISK_FEATURES else C["biru"]
        for f in top["fitur"]
    ]
    bars = ax.barh(top["fitur"], top["mean_abs_shap"], color=colors, edgecolor="white")

    ax.set_title("SHAP Summary Bar Plot — Raw 21 Variabel", fontweight="bold")
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_ylabel("Fitur Mentah")

    max_val = max(top["mean_abs_shap"].max(), 1e-9)
    for bar, val, pct in zip(bars, top["mean_abs_shap"], top["importance_pct"]):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({pct:.1f}%)",
            va="center",
            fontsize=8,
            fontweight="bold",
        )

    ax.text(
        0.99, 0.02,
        "Merah = fitur risiko leakage/proxy | Oranye = kolom konstan/tidak informatif",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=C["abu"],
        style="italic",
    )

    return simpan_fig(fig, "S1_summary_bar_global_raw21.png")


def plot_summary_dot_manual(shap_values, X_sample, df_importance):
    top_features = df_importance.head(MAX_DISPLAY)["fitur"].tolist()

    fig, ax = plt.subplots(figsize=(11, 7))
    rng = np.random.default_rng(RANDOM_STATE)

    y_labels = []
    y_positions = []

    for pos, fitur in enumerate(reversed(top_features)):
        idx = list(X_sample.columns).index(fitur)
        vals = shap_values[:, idx]
        y = np.full(len(vals), pos, dtype=float)
        y = y + rng.normal(0, 0.08, size=len(vals))

        raw_col = X_sample[fitur]

        if pd.api.types.is_numeric_dtype(raw_col):
            color_vals = pd.to_numeric(raw_col, errors="coerce").astype(float).values
        else:
            # Untuk kategori, warna pakai kode numerik dari category.
            color_vals = pd.Categorical(raw_col.astype(str)).codes.astype(float)

        sc = ax.scatter(
            vals,
            y,
            c=color_vals,
            cmap="viridis",
            alpha=0.78,
            s=34,
            edgecolors="white",
            linewidths=0.25,
        )

        y_labels.append(fitur)
        y_positions.append(pos)

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("SHAP value: negatif → Tidak Layak, positif → Layak")
    ax.set_title("SHAP Summary Dot Plot — Raw 21 Variabel", fontweight="bold")

    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("Nilai/kode fitur")

    return simpan_fig(fig, "S2_summary_dot_global_raw21.png")


def plot_dependence_top_features(shap_values, X_sample, df_importance):
    paths = []
    top_features = df_importance.head(min(8, len(df_importance)))["fitur"].tolist()

    for i, feature_name in enumerate(top_features, start=1):
        idx = list(X_sample.columns).index(feature_name)
        y = shap_values[:, idx]

        fig, ax = plt.subplots(figsize=(10, 6))

        col = X_sample[feature_name]
        if pd.api.types.is_numeric_dtype(col):
            x = pd.to_numeric(col, errors="coerce").astype(float).values
            ax.scatter(x, y, alpha=0.75, s=36, edgecolors="white", linewidths=0.35, color=C["biru"])
            ax.set_xlabel(feature_name)
        else:
            cat = pd.Categorical(col.astype(str))
            x = cat.codes.astype(float)
            jitter = np.random.default_rng(RANDOM_STATE + i).normal(0, 0.05, size=len(x))
            ax.scatter(x + jitter, y, alpha=0.75, s=36, edgecolors="white", linewidths=0.35, color=C["biru"])
            ax.set_xticks(range(len(cat.categories)))
            labels = [str(v)[:18] for v in cat.categories]
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.set_xlabel(f"{feature_name} (kategori)")

        ax.axhline(0, color="black", linewidth=1, linestyle="--")
        ax.set_ylabel("SHAP value")
        ax.set_title(f"SHAP Dependence Plot — {feature_name}", fontweight="bold")

        dep_df = pd.DataFrame({
            "fitur": feature_name,
            "nilai_fitur": col.astype(str).values,
            "shap_value": y,
        })
        simpan_df(dep_df, f"S{2+i}_dependence_data_{i}_{feature_name}.csv".replace(" ", "_").replace("/", "_"))
        path = simpan_fig(fig, f"S{2+i}_dependence_{i}_{feature_name}.png".replace(" ", "_").replace("/", "_"))
        paths.append(path)

    return paths


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL EXPLANATION
# ══════════════════════════════════════════════════════════════════════════════

def pilih_indeks_lokal(y_test, y_pred, y_prob):
    y_arr = y_test.values if hasattr(y_test, "values") else np.asarray(y_test)

    idx_layak_candidates = np.where((y_pred == 1) & (y_arr == 1))[0]
    idx_tidak_candidates = np.where((y_pred == 0) & (y_arr == 0))[0]

    if len(idx_layak_candidates) == 0:
        idx_layak_candidates = np.where(y_pred == 1)[0]

    if len(idx_tidak_candidates) == 0:
        idx_tidak_candidates = np.where(y_pred == 0)[0]

    if len(idx_layak_candidates) > 0:
        idx_layak = int(idx_layak_candidates[np.argmax(y_prob[idx_layak_candidates])])
    else:
        idx_layak = int(np.argmax(y_prob))

    if len(idx_tidak_candidates) > 0:
        idx_tidak = int(idx_tidak_candidates[np.argmin(y_prob[idx_tidak_candidates])])
    else:
        idx_tidak = int(np.argmin(y_prob))

    return idx_layak, idx_tidak


def local_raw_shap_df(
    shap_values_full,
    base_values_full,
    X_test,
    y_test,
    y_pred,
    y_prob,
    row_test,
    idx,
):
    values = shap_values_full[idx]
    base = float(base_values_full[idx])
    raw_score = float(base + values.sum())
    prob_from_shap = float(sigmoid(raw_score))
    data_row = X_test.iloc[idx]
    y_true = int(y_test.iloc[idx] if hasattr(y_test, "iloc") else y_test[idx])
    pred = int(y_pred[idx])
    prob_layak = float(y_prob[idx])
    prob_tidak = float(1 - prob_layak)
    source_row_index = int(row_test.iloc[idx] if hasattr(row_test, "iloc") else row_test[idx])

    df_local = pd.DataFrame({
        "feature": RAW_21_FEATURES,
        "feature_value": [data_row[c] for c in RAW_21_FEATURES],
        "shap_value": values,
        "abs_shap": np.abs(values),
        "arah": np.where(values > 0, "mendorong_layak", "mendorong_tidak_layak"),
        "risk_note": [risk_note(c) for c in RAW_21_FEATURES],
        "source_row_index": source_row_index,
        "index_test_position": idx,
        "actual_label": LABEL_INV.get(y_true),
        "predicted_label": LABEL_INV.get(pred),
        "prediction_correct": bool(y_true == pred),
        "prob_layak_model": prob_layak,
        "prob_tidak_layak_model": prob_tidak,
        "prob_layak_from_shap": prob_from_shap,
        "base_value": base,
        "raw_score_base_plus_shap": raw_score,
    }).sort_values("abs_shap", ascending=False)

    return df_local


def plot_local_raw(local_df: pd.DataFrame, nama_file: str, judul: str) -> str:
    top = local_df.head(MAX_DISPLAY).sort_values("shap_value").copy()

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = [
        C["merah"] if f in LEAKAGE_RISK_FEATURES else C["oranye"] if f in CONSTANT_RISK_FEATURES else (C["hijau"] if v > 0 else C["biru"])
        for f, v in zip(top["feature"], top["shap_value"])
    ]

    labels = [f"{f} = {str(val)[:26]}" for f, val in zip(top["feature"], top["feature_value"])]
    bars = ax.barh(labels, top["shap_value"], color=colors, edgecolor="white")

    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("SHAP value: negatif → Tidak Layak, positif → Layak")
    ax.set_ylabel("Fitur mentah")
    ax.set_title(judul, fontweight="bold")

    max_abs = max(np.abs(top["shap_value"]).max(), 1e-9)
    for bar, (_, row) in zip(bars, top.iterrows()):
        val = row["shap_value"]
        ax.text(
            val + np.sign(val if val != 0 else 1) * max_abs * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
            fontweight="bold",
        )

    info = local_df.iloc[0]
    info_text = (
        f"Aktual: {info['actual_label']}\n"
        f"Prediksi: {info['predicted_label']}\n"
        f"P(Layak): {info['prob_layak_model']:.4f}\n"
        f"P(Tidak Layak): {info['prob_tidak_layak_model']:.4f}\n"
        f"Base value: {info['base_value']:.4f}"
    )
    ax.text(
        0.98,
        0.03,
        info_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=C["abu"]),
    )

    ax.text(
        0.01,
        0.01,
        "Merah: gaji/leakage proxy | Oranye: kolom konstan/tidak informatif",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color=C["abu"],
        style="italic",
    )

    return simpan_fig(fig, nama_file)


def build_dropdown_payload_raw(df_importance, local_examples):
    payload = {
        "note": "Payload untuk web dropdown/accordion model awal. SHAP asli dihitung langsung pada 21 variabel mentah.",
        "model_variant": "CatBoost RAW 21 Variabel Pembanding",
        "feature_order": RAW_21_FEATURES,
        "leakage_warning": "Model raw masih memakai gaji. Jika gaji dominan pada SHAP, itu menjadi bukti risiko leakage/proxy.",
        "global_importance": [],
        "local_examples": local_examples,
    }

    for _, row in df_importance.iterrows():
        payload["global_importance"].append({
            "feature": row["fitur"],
            "mean_abs_shap": float(row["mean_abs_shap"]),
            "mean_shap": float(row["mean_shap"]),
            "importance_pct": float(row["importance_pct"]),
            "risk_note": row["risk_note"],
            "arah_rata_rata": row["arah_rata_rata"],
        })

    return payload


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    sep("BAGIAN 1 — LOAD MODEL, METADATA, DAN DATASET RAW 21")

    print(f"  BASE_DIR   : {BASE_DIR}")
    print(f"  OUTPUT_DIR : {OUTPUT_DIR}")

    dataset_path = cari_file(DATASET_PATH_CANDIDATES, "Dataset Excel")
    metadata_path = cari_file(METADATA_PATH_CANDIDATES, "Metadata raw pembanding", required=False)

    print(f"\n  Dataset     : {dataset_path}")
    print(f"  Metadata    : {metadata_path if metadata_path else 'Tidak ditemukan'}")

    meta = load_metadata_aman(metadata_path)

    data = load_raw_dataset(dataset_path)
    data_test = split_raw_data(data, meta=meta)

    model, threshold, model_source = train_raw_model_if_needed(data_test, data["cat_features"])
    data_test["selected_threshold"] = threshold

    model_feature_names = get_model_feature_names(model)
    if model_feature_names:
        print(f"  Fitur dari model: {model_feature_names}")
        if list(model_feature_names) != RAW_21_FEATURES:
            print("  [WARNING] Feature names model tidak sama persis dengan RAW_21_FEATURES.")
            print("            Script tetap memakai urutan RAW_21_FEATURES untuk input dan SHAP.")
    else:
        print("  [INFO] Nama fitur tidak terbaca dari model. Script memakai urutan RAW_21_FEATURES.")

    X_test = data_test["X_test"].copy()
    y_test = data_test["y_test"].copy()
    row_test = data_test["row_test"].copy()
    cat_features = data["cat_features"]

    sep("BAGIAN 3 — VALIDASI DATA TEST DAN PIPELINE RAW")

    print(f"  Sumber data test : {data_test['source']}")
    print(f"  Jumlah test set  : {len(X_test)} baris")
    print(f"  Total fitur      : {len(RAW_21_FEATURES)}")
    print(f"  Threshold        : {threshold:.2f}")
    print("  Fitur dibuang    : Tidak ada")
    print("  Scoring 4 skor   : Tidak ada")
    print("  Gaji             : tetap digunakan")
    print(f"  Model source     : {model_source}")

    y_pred_test, y_prob_test = prediksi_model(model, X_test, cat_features, threshold=threshold)
    metrik = hitung_metrik_ringkas(y_test, y_pred_test, y_prob_test)

    report_text = classification_report(
        y_test,
        y_pred_test,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )
    (OUTPUT_DIR / "S0_classification_report_data_shap_raw21.txt").write_text(report_text, encoding="utf-8")

    print(f"\n  Metrik pada X_test yang diinterpretasi:")
    print(f"    Accuracy       : {metrik['accuracy']:.4f}")
    print(f"    F1 Tidak Layak : {metrik['f1_tidak_layak']:.4f}")
    print(f"    ROC-AUC        : {metrik['roc_auc']:.4f}")
    print(f"    CM             : TN={metrik['TN']} FP={metrik['FP']} FN={metrik['FN']} TP={metrik['TP']}")

    metrik_payload = {
        **metrik,
        "threshold": threshold,
        "model_source": model_source,
        "cat_features": cat_features,
        "num_features": data["num_features"],
        "warning": "Model raw memakai gaji dan kolom konstan, sehingga interpretasi digunakan sebagai pembanding.",
    }
    (OUTPUT_DIR / "S0_metrik_data_shap_raw21.json").write_text(
        json.dumps(metrik_payload, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    X_sample, y_sample, row_sample = pilih_sample_test(X_test, y_test, row_test, n_sample=N_SAMPLE_SHAP)

    print(f"\n  Sample SHAP      : {len(X_sample)} baris")
    print("  Distribusi sample:")
    print(y_sample.value_counts().rename(index=LABEL_INV).to_string())

    sep("BAGIAN 4 — HITUNG SHAP VALUES NATIVE CATBOOST RAW 21")

    print("""
  SHAP dihitung dengan CatBoost native:
      model.get_feature_importance(Pool(...), type="ShapValues")

  Arah interpretasi:
      SHAP positif  → mendorong prediksi ke kelas Layak (label=1)
      SHAP negatif  → mendorong prediksi ke kelas Tidak Layak (label=0)

  Catatan:
      SHAP pada script ini langsung berada pada level 21 variabel mentah.
      Tidak ada drill-down skor karena model awal tidak memakai 4 skor.
""")

    shap_values_sample, base_values_sample = hitung_shap_native(model, X_sample, cat_features)
    print(f"  Shape SHAP sample : {shap_values_sample.shape}")
    print(f"  Shape base values : {base_values_sample.shape}")

    sep("BAGIAN 5 — SHAP GLOBAL EXPLANATION RAW 21")

    df_importance = buat_feature_importance(shap_values_sample, RAW_21_FEATURES)
    importance_path = simpan_df(df_importance, "S1_shap_feature_importance_global_raw21.csv")

    print("\n  Urutan kepentingan global SHAP:")
    print(df_importance.head(21).to_string(index=False))

    bar_path = plot_summary_bar(df_importance)
    dot_path = plot_summary_dot_manual(shap_values_sample, X_sample, df_importance)

    sep("BAGIAN 6 — DEPENDENCE PLOT TOP FITUR RAW 21")

    dependence_paths = plot_dependence_top_features(shap_values_sample, X_sample, df_importance)

    sep("BAGIAN 7 — VALIDASI ADDITIVITY SHAP RAW 21")

    shap_values_full, base_values_full = hitung_shap_native(model, X_test, cat_features)
    df_add = validasi_additivity(model, X_test, shap_values_full, base_values_full, cat_features)
    add_summary = df_add.describe().T.reset_index()
    simpan_df(add_summary, "S8_additivity_check_summary_raw21.csv")

    print(f"  Rata-rata selisih probabilitas model vs SHAP: {df_add['abs_diff'].mean():.8f}")
    print(f"  Selisih maksimum: {df_add['abs_diff'].max():.8f}")

    sep("BAGIAN 8 — SHAP LOCAL EXPLANATION RAW 21")

    idx_layak, idx_tidak = pilih_indeks_lokal(y_test, y_pred_test, y_prob_test)

    local_examples_payload = []

    sub("8.1 — Contoh Prediksi LAYAK")
    local_layak_df = local_raw_shap_df(
        shap_values_full=shap_values_full,
        base_values_full=base_values_full,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred_test,
        y_prob=y_prob_test,
        row_test=row_test,
        idx=idx_layak,
    )

    layak_plot_path = plot_local_raw(
        local_layak_df,
        "S9_waterfall_prediksi_layak_raw21.png",
        "SHAP Local Explanation — Contoh Prediksi LAYAK Raw 21",
    )
    local_layak_path = simpan_df(local_layak_df, "S9_detail_shap_prediksi_layak_raw21.csv")

    print(local_layak_df[["feature", "feature_value", "shap_value", "arah", "risk_note"]].head(15).round(4).to_string(index=False))

    local_examples_payload.append({
        "example_type": "prediksi_layak",
        "csv": local_layak_path,
        "plot": layak_plot_path,
        "features": json.loads(local_layak_df.to_json(orient="records", force_ascii=False)),
    })

    sub("8.2 — Contoh Prediksi TIDAK LAYAK")
    local_tidak_df = local_raw_shap_df(
        shap_values_full=shap_values_full,
        base_values_full=base_values_full,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred_test,
        y_prob=y_prob_test,
        row_test=row_test,
        idx=idx_tidak,
    )

    tidak_plot_path = plot_local_raw(
        local_tidak_df,
        "S10_waterfall_prediksi_tidak_layak_raw21.png",
        "SHAP Local Explanation — Contoh Prediksi TIDAK LAYAK Raw 21",
    )
    local_tidak_path = simpan_df(local_tidak_df, "S10_detail_shap_prediksi_tidak_layak_raw21.csv")

    print(local_tidak_df[["feature", "feature_value", "shap_value", "arah", "risk_note"]].head(15).round(4).to_string(index=False))

    local_examples_payload.append({
        "example_type": "prediksi_tidak_layak",
        "csv": local_tidak_path,
        "plot": tidak_plot_path,
        "features": json.loads(local_tidak_df.to_json(orient="records", force_ascii=False)),
    })

    local_info = pd.DataFrame([
        {
            "example_type": "prediksi_layak",
            "index_test_position": int(local_layak_df["index_test_position"].iloc[0]),
            "source_row_index": int(local_layak_df["source_row_index"].iloc[0]),
            "actual_label": local_layak_df["actual_label"].iloc[0],
            "predicted_label": local_layak_df["predicted_label"].iloc[0],
            "prediction_correct": bool(local_layak_df["prediction_correct"].iloc[0]),
            "prob_layak_model": float(local_layak_df["prob_layak_model"].iloc[0]),
            "prob_tidak_layak_model": float(local_layak_df["prob_tidak_layak_model"].iloc[0]),
        },
        {
            "example_type": "prediksi_tidak_layak",
            "index_test_position": int(local_tidak_df["index_test_position"].iloc[0]),
            "source_row_index": int(local_tidak_df["source_row_index"].iloc[0]),
            "actual_label": local_tidak_df["actual_label"].iloc[0],
            "predicted_label": local_tidak_df["predicted_label"].iloc[0],
            "prediction_correct": bool(local_tidak_df["prediction_correct"].iloc[0]),
            "prob_layak_model": float(local_tidak_df["prob_layak_model"].iloc[0]),
            "prob_tidak_layak_model": float(local_tidak_df["prob_tidak_layak_model"].iloc[0]),
        },
    ])
    local_info_path = simpan_df(local_info, "S11_local_explanation_examples_raw21.csv")

    sep("BAGIAN 9 — JSON PAYLOAD UNTUK WEB DROPDOWN / ACCORDION RAW 21")

    payload = build_dropdown_payload_raw(df_importance, local_examples_payload)
    payload_path = OUTPUT_DIR / "S12_shap_dropdown_payload_raw21.json"
    payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=4, default=str), encoding="utf-8")
    print(f"  [JSON] {payload_path}")

    sep("BAGIAN 10 — RINGKASAN AKHIR SHAP RAW 21")

    top_feature = df_importance.iloc[0]["fitur"]
    top_pct = df_importance.iloc[0]["importance_pct"]
    gaji_rank = None
    gaji_pct = None
    hit_gaji = df_importance[df_importance["fitur"] == "gaji"]
    if not hit_gaji.empty:
        gaji_rank = int(hit_gaji.iloc[0]["rank"])
        gaji_pct = float(hit_gaji.iloc[0]["importance_pct"])

    ringkasan_lines = []
    ringkasan_lines.append("RINGKASAN INTERPRETASI SHAP — MODEL PEMBANDING RAW 21 VARIABEL")
    ringkasan_lines.append("=" * 96)
    ringkasan_lines.append("")
    ringkasan_lines.append("A. MODEL DAN DATA")
    ringkasan_lines.append("-" * 96)
    ringkasan_lines.append(f"Model source             : {model_source}")
    ringkasan_lines.append(f"Dataset                  : {dataset_path}")
    ringkasan_lines.append(f"Metadata                 : {metadata_path if metadata_path else '-'}")
    ringkasan_lines.append(f"Output                   : {OUTPUT_DIR}")
    ringkasan_lines.append(f"Sumber X_test            : {data_test['source']}")
    ringkasan_lines.append(f"Jumlah test set          : {len(X_test)}")
    ringkasan_lines.append(f"Jumlah sample SHAP       : {len(X_sample)}")
    ringkasan_lines.append(f"Jumlah fitur model       : {len(RAW_21_FEATURES)}")
    ringkasan_lines.append("Fitur dibuang            : tidak ada")
    ringkasan_lines.append("Scoring 4 skor           : tidak digunakan")
    ringkasan_lines.append("Gaji                     : digunakan")
    ringkasan_lines.append("Kolom konstan            : tetap digunakan")
    ringkasan_lines.append("")
    ringkasan_lines.append("B. METRIK PADA DATA TEST YANG DIINTERPRETASI")
    ringkasan_lines.append("-" * 96)
    ringkasan_lines.append(f"Threshold                : {threshold:.2f}")
    ringkasan_lines.append(f"Accuracy                 : {metrik['accuracy']:.4f}")
    ringkasan_lines.append(f"F1 Tidak Layak           : {metrik['f1_tidak_layak']:.4f}")
    ringkasan_lines.append(f"ROC-AUC                  : {metrik['roc_auc']:.4f}")
    ringkasan_lines.append(f"Confusion Matrix         : TN={metrik['TN']} FP={metrik['FP']} FN={metrik['FN']} TP={metrik['TP']}")
    ringkasan_lines.append("")
    ringkasan_lines.append("C. SHAP GLOBAL")
    ringkasan_lines.append("-" * 96)
    ringkasan_lines.append(f"Fitur paling dominan     : {top_feature} ({top_pct:.2f}%)")
    ringkasan_lines.append(f"Ranking gaji             : {gaji_rank if gaji_rank is not None else '-'}")
    ringkasan_lines.append(f"Importance gaji          : {gaji_pct:.2f}%" if gaji_pct is not None else "Importance gaji          : -")
    ringkasan_lines.append("")
    ringkasan_lines.append("Top feature berdasarkan mean |SHAP|:")
    for _, row in df_importance.head(15).iterrows():
        risk = " <-- risiko leakage/proxy" if row["fitur"] in LEAKAGE_RISK_FEATURES else ""
        const = " <-- kolom konstan" if row["fitur"] in CONSTANT_RISK_FEATURES else ""
        ringkasan_lines.append(
            f"{int(row['rank'])}. {row['fitur']:<42} "
            f"mean_abs_shap={row['mean_abs_shap']:.4f} | pct={row['importance_pct']:.2f}%{risk}{const}"
        )
    ringkasan_lines.append("")
    ringkasan_lines.append("D. VALIDASI ADDITIVITY")
    ringkasan_lines.append("-" * 96)
    ringkasan_lines.append(f"Mean abs diff model vs SHAP : {df_add['abs_diff'].mean():.8f}")
    ringkasan_lines.append(f"Max abs diff model vs SHAP  : {df_add['abs_diff'].max():.8f}")
    ringkasan_lines.append("")
    ringkasan_lines.append("E. CATATAN INTERPRETASI")
    ringkasan_lines.append("-" * 96)
    ringkasan_lines.append("SHAP pada model raw dihitung langsung pada 21 variabel mentah.")
    ringkasan_lines.append("Karena model raw masih memakai gaji, dominasi gaji pada SHAP harus dipahami sebagai risiko leakage/proxy.")
    ringkasan_lines.append("Model ini digunakan untuk pembanding metodologis terhadap model final 4 skor, bukan sebagai model utama.")
    ringkasan_lines.append("")
    ringkasan_lines.append("F. OUTPUT UTAMA")
    ringkasan_lines.append("-" * 96)
    output_files = [
        "S1_shap_feature_importance_global_raw21.csv",
        "S1_summary_bar_global_raw21.png",
        "S2_summary_dot_global_raw21.png",
        "S9_waterfall_prediksi_layak_raw21.png",
        "S10_waterfall_prediksi_tidak_layak_raw21.png",
        "S12_shap_dropdown_payload_raw21.json",
        "S_RINGKASAN_INTERPRETASI_SHAP_RAW21_PEMBANDING.txt",
    ]
    for item in output_files:
        ringkasan_lines.append(f"- {OUTPUT_DIR / item}")

    ringkasan_text = "\n".join(ringkasan_lines)
    (OUTPUT_DIR / "S_RINGKASAN_INTERPRETASI_SHAP_RAW21_PEMBANDING.txt").write_text(ringkasan_text, encoding="utf-8")

    summary_json = {
        "model_variant": "CatBoost RAW 21 Variabel Pembanding",
        "output_dir": str(OUTPUT_DIR),
        "model_source": model_source,
        "dataset": str(dataset_path),
        "threshold": threshold,
        "metrics": metrik_payload,
        "top_feature": top_feature,
        "top_feature_importance_pct": float(top_pct),
        "gaji_rank": gaji_rank,
        "gaji_importance_pct": gaji_pct,
        "additivity_mean_abs_diff": float(df_add["abs_diff"].mean()),
        "additivity_max_abs_diff": float(df_add["abs_diff"].max()),
        "warning": "Model raw memakai gaji. Interpretasi SHAP dipakai untuk pembanding, bukan model final.",
    }
    (OUTPUT_DIR / "S_RINGKASAN_INTERPRETASI_SHAP_RAW21_PEMBANDING.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=4, default=str),
        encoding="utf-8",
    )

    print("\n" + ringkasan_text)

    sep("SELESAI — SHAP RAW 21")
    print(f"  Output           : {OUTPUT_DIR}")
    print("  Catatan          : ini interpretasi model pembanding awal, bukan model final.")


if __name__ == "__main__":
    main()
