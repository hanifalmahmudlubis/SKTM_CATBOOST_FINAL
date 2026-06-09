"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     eksperimen_raw18_vs_4skor18.py                                          ║
║  Eksperimen: Data Mentah 18 Variabel vs 4 Skor Bobot Sama dari 18 Variabel  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Pertanyaan penelitian kecil:                                                ║
║  "Kalau bobot sama membuat variabel diringkas terlalu banyak, bagaimana      ║
║   kalau model langsung membaca data mentah 18 variabel saja?"               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Model yang dibandingkan:                                                    ║
║  1. RAW_18_TANPA_GAJI_KONSTAN                                                ║
║     - Memakai 18 variabel mentah.                                             ║
║     - Gaji dibuang.                                                           ║
║     - Dua kolom konstan dibuang.                                              ║
║     - Tidak ada 4 skor.                                                       ║
║     - Tidak ada double reading.                                               ║
║                                                                            ║
║  2. FOUR_SCORE_18_BOBOT_SAMA                                                 ║
║     - 18 variabel yang sama diringkas menjadi 4 skor.                         ║
║     - Model hanya membaca 4 skor.                                             ║
║     - Tidak ada fitur mentah yang masuk langsung.                             ║
║     - Tidak ada double reading.                                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  18 variabel mentah:                                                          ║
║  - Semua variabel administrasi kecuali:                                       ║
║      gaji                                                                     ║
║      gaji untuk makan                                                         ║
║      anggota keluarga penerima beasiswa                                       ║
║  - Target "status kelayakan" bukan fitur.                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Evaluasi:                                                                    ║
║  - Cleaning data                                                              ║
║  - Hold-out + threshold tuning pada validation set                            ║
║  - K-Fold validation                                                          ║
║  - Multi-random-state robustness                                              ║
║  - Feature importance                                                         ║
║  - Confusion matrix                                                           ║
║  - Keputusan otomatis model mana yang lebih layak                             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan dari root project:                                                  ║
║      python src/eksperimen/eksperimen_raw18_vs_4skor18.py                     ║
║                                                                            ║
║  Output:                                                                      ║
║      outputs/eksperimen_raw18_vs_4skor18/                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT DAN KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

import os
import re
import json
import time
import warnings
from typing import Any, Dict, List, Tuple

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

warnings.filterwarnings("ignore")


# ── Direktori ────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

if os.path.basename(SCRIPT_DIR).lower() in ["src", "eksperimen"]:
    BASE_DIR = SCRIPT_DIR
    while os.path.basename(BASE_DIR).lower() in ["src", "eksperimen"]:
        BASE_DIR = os.path.dirname(BASE_DIR)
else:
    BASE_DIR = SCRIPT_DIR

DATA_FILENAME = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"

DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "data", DATA_FILENAME),
    os.path.join(BASE_DIR, DATA_FILENAME),
    os.path.join(os.getcwd(), "data", DATA_FILENAME),
    os.path.join(os.getcwd(), DATA_FILENAME),
]

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "eksperimen_raw18_vs_4skor18")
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

# Kalau lama, ubah ke range(1, 11). Kalau untuk hasil kuat, range(1, 101).
MULTI_RS = list(range(1, 31))

# Untuk eksperimen bersih. Kalau mau menyamai eksperimen lama 500 data, ubah False.
DROP_DUPLICATES = True

# Threshold tuning untuk F1 kelas Tidak Layak.
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)


# ── Kolom dataset ────────────────────────────────────────────────────────────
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

REMOVED_FEATURES = [
    "gaji",
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

RAW_18_FEATURES = [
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

SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

MODEL_VARIANTS = {
    "RAW_18_TANPA_GAJI_KONSTAN": {
        "type": "raw18",
        "features": RAW_18_FEATURES,
    },
    "FOUR_SCORE_18_BOBOT_SAMA": {
        "type": "score4",
        "features": SCORE_FEATURES,
    },
}


CB_PARAMS = {
    "iterations": 900,
    "learning_rate": 0.04,
    "depth": 4,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 80,
    "random_seed": RANDOM_STATE,
    "l2_leaf_reg": 10,
    "random_strength": 2,
    "rsm": 0.85,
    "verbose": False,
}

CB_PARAMS_4SCORE = {
    **CB_PARAMS,
    "depth": 3,
    "rsm": 1.0,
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

def sep(title: str, width: int = 92) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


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


def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)


def tune_threshold_for_f1_tidak(y_val, prob_val) -> Tuple[float, float]:
    best_thr = 0.50
    best_f1 = -1.0

    for thr in THRESHOLDS:
        pred = pred_from_threshold(prob_val, thr)
        f1 = f1_score(y_val, pred, pos_label=0, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    return best_thr, best_f1


def encode_model_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    """
    Encode semua fitur mentah menjadi numerik agar aman dipakai CatBoost.
    Ini bukan target encoding. Tidak memakai label.
    """
    X_enc = X.copy()

    for col in X_enc.columns:
        if str(X_enc[col].dtype) in ("object", "string", "category"):
            X_enc[col] = X_enc[col].astype(str).fillna("__missing__").astype("category").cat.codes
        else:
            X_enc[col] = pd.to_numeric(X_enc[col], errors="coerce").fillna(-999)

    return X_enc


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — MAPPING 4 SKOR BOBOT SAMA DARI 18 VARIABEL
# ══════════════════════════════════════════════════════════════════════════════

def map_tempat_tinggal(v: Any) -> float:
    return {"milik sendiri": 0.0, "menyewa": 0.5, "menumpang": 1.0}.get(str(v).strip().lower(), 0.0)


def map_atap(v: Any) -> float:
    return {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
        "rumbia": 1.0,
        "asbes": 0.5,
        "genteng": 0.0,
    }.get(str(v).strip().lower(), 0.0)


def map_dinding(v: Any) -> float:
    return {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
        "papan": 1.0,
        "bambu": 1.0,
    }.get(str(v).strip().lower(), 0.0)


def map_dinding_keseluruhan(v: Any) -> float:
    return {"beton": 0.0, "plester": 1.0, "papan": 1.0, "bambu": 1.0}.get(str(v).strip().lower(), 0.0)


def map_lantai(v: Any) -> float:
    return {"keramik": 0.0, "semen": 1.0, "tanah": 1.0, "papan": 1.0}.get(str(v).strip().lower(), 0.0)


def map_bahan_bakar(v: Any) -> float:
    return {
        "gas 12 kg": 0.0,
        "lpg 12 kg": 0.0,
        "gas 5 kg": 0.25,
        "gas 3 kg": 0.5,
        "minyak tanah": 0.75,
        "kayu bakar": 1.0,
    }.get(str(v).strip().lower(), 0.5)


def map_listrik(v: Any) -> float:
    try:
        x = float(v)
    except Exception:
        return 0.0
    if x <= 450:
        return 1.0
    if x <= 900:
        return 0.5
    return 0.0


def map_yes_no_rentanan(v: Any) -> float:
    return {"iya": 0.0, "ya": 0.0, "tidak": 1.0, "tdk": 1.0}.get(str(v).strip().lower(), 0.0)


def map_frekuensi_makan(v: Any) -> float:
    try:
        x = int(float(v))
    except Exception:
        return 0.0
    if x >= 3:
        return 0.0
    if x <= 2:
        return 1.0
    return 0.0


def map_baju(v: Any) -> float:
    return map_yes_no_rentanan(v)


def map_punya_mobil(v: Any) -> float:
    return map_yes_no_rentanan(v)


def map_punya_motor(v: Any) -> float:
    return map_yes_no_rentanan(v)


def map_jumlah_kendaraan(v: Any) -> float:
    try:
        x = int(float(v))
    except Exception:
        return 0.0
    if x <= 0:
        return 1.0
    if x == 1:
        return 0.5
    return 0.0


def map_kegunaan_kendaraan(v: Any) -> float:
    return {
        "tidak punya kenderaan": 1.0,
        "tidak punya kendaraan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }.get(str(v).strip().lower(), 0.0)


def map_pendidikan(v: Any) -> float:
    return {"sd": 1.0, "smp": 0.667, "sma": 0.333, "smk": 0.333, "d3": 0.0, "s1": 0.0}.get(
        str(v).strip().lower(), 0.0
    )


def map_pekerjaan(v: Any) -> float:
    return {
        "pemulung": 1.0,
        "pekerja lepas": 1.0,
        "buruh": 0.667,
        "tukang": 0.667,
        "pengemudi": 0.667,
        "sektor agro": 0.667,
        "pekerja jasa": 0.333,
        "pedagang": 0.333,
        "keamanan": 0.333,
        "karyawan": 0.0,
        "mandor": 0.0,
    }.get(str(v).strip().lower(), 0.0)


SCORE_COMPONENTS_18 = {
    "skor_kondisi_hunian": [
        ("tempat tinggal", map_tempat_tinggal),
        ("atap", map_atap),
        ("dinding", map_dinding),
        ("dinding keseluruhan", map_dinding_keseluruhan),
        ("lantai", map_lantai),
        ("bahan bakar memasak sehari hari", map_bahan_bakar),
    ],
    "skor_kemampuan_dasar": [
        ("konsumsi listrik", map_listrik),
        ("mampu berobat", map_yes_no_rentanan),
        ("mampu menyekolahkan anak", map_yes_no_rentanan),
        ("frekuensi makan per hari", map_frekuensi_makan),
        ("mampu beli makan yang bergizi", map_yes_no_rentanan),
        ("mampu beli baju 2x setahun", map_baju),
    ],
    "skor_aset_kendaraan": [
        ("punya mobil", map_punya_mobil),
        ("punya motor", map_punya_motor),
        ("kegunaan kenderaan", map_kegunaan_kendaraan),
        ("jumlah kenderaan", map_jumlah_kendaraan),
    ],
    "skor_pendidikan_pekerjaan": [
        ("pendidikan tertinggi", map_pendidikan),
        ("pekerjaan", map_pekerjaan),
    ],
}


def add_4score_from_18(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df_input.copy()
    detail_rows = []

    for score_name, components in SCORE_COMPONENTS_18.items():
        score_values = []

        for row_pos, (idx, row) in enumerate(df.iterrows()):
            comp_scores = []

            for comp_name, func in components:
                value = row.get(comp_name)
                comp_score = float(func(value))
                comp_scores.append(comp_score)

                detail_rows.append({
                    "row_index": idx,
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "component": comp_name,
                    "input_value": value,
                    "component_score_0_1": comp_score,
                    "component_weight": 1 / len(components),
                    "n_components_in_score": len(components),
                })

            score_values.append(round(float(np.mean(comp_scores)) * 100, 4))

        df[score_name] = score_values
        df[f"{score_name}_n_components"] = len(components)

    return df, pd.DataFrame(detail_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LOAD DAN CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_data() -> pd.DataFrame:
    sep("BAGIAN 1 — LOAD DAN CLEANING DATA")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    n_awal = len(df)

    missing_cols = [c for c in ADMIN_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing_cols))

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    mv = df.isna().sum()
    mv_df = mv[mv > 0].reset_index()
    if not mv_df.empty:
        mv_df.columns = ["kolom", "jumlah_missing"]
    else:
        mv_df = pd.DataFrame(columns=["kolom", "jumlah_missing"])
    mv_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

    duplicate_count = int(df.duplicated().sum())
    if DROP_DUPLICATES:
        df = df.drop_duplicates().reset_index(drop=True)

    constant_rows = []
    for col in ADMIN_FEATURES:
        if df[col].nunique(dropna=False) <= 1:
            vals = df[col].dropna().unique().tolist()
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, vals)),
                "status": "konstan",
            })

    pd.DataFrame(constant_rows).to_csv(os.path.join(OUTPUT_DIR, "02_kolom_konstan.csv"), index=False)

    df["target"] = df[TARGET_COL].map(LABEL_MAP)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad))

    missing_18 = [c for c in RAW_18_FEATURES if c not in df.columns]
    if missing_18:
        raise ValueError("RAW_18_FEATURES tidak ditemukan: " + str(missing_18))

    summary = pd.DataFrame([{
        "n_awal": n_awal,
        "missing_total": int(mv.sum()),
        "duplicate_count": duplicate_count,
        "drop_duplicates": DROP_DUPLICATES,
        "n_setelah_cleaning": len(df),
        "removed_features": ", ".join(REMOVED_FEATURES),
        "raw_18_features": ", ".join(RAW_18_FEATURES),
        "target_col": TARGET_COL,
    }])
    summary.to_csv(os.path.join(OUTPUT_DIR, "00_cleaning_summary.csv"), index=False)

    print(f"  Data awal             : {n_awal}")
    print(f"  Missing total         : {int(mv.sum())}")
    print(f"  Duplikasi             : {duplicate_count}")
    print(f"  DROP_DUPLICATES       : {DROP_DUPLICATES}")
    print(f"  Data setelah cleaning : {len(df)}")
    print(f"  Variabel dibuang      : {REMOVED_FEATURES}")
    print(f"  Jumlah raw feature    : {len(RAW_18_FEATURES)}")

    return df


def prepare_datasets(df_base: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_score, detail_score = add_4score_from_18(df_base)

    df_base[RAW_18_FEATURES + [TARGET_COL, "target"]].to_csv(
        os.path.join(OUTPUT_DIR, "03_dataset_raw18.csv"),
        index=False,
    )
    df_score[SCORE_FEATURES + [TARGET_COL, "target"]].to_csv(
        os.path.join(OUTPUT_DIR, "04_dataset_4score18.csv"),
        index=False,
    )
    detail_score.to_csv(os.path.join(OUTPUT_DIR, "05_detail_komponen_4score18.csv"), index=False)

    mapping_rows = []
    for score, comps in SCORE_COMPONENTS_18.items():
        for comp_name, _ in comps:
            mapping_rows.append({
                "score_feature": score,
                "component": comp_name,
                "component_weight": 1 / len(comps),
                "n_components": len(comps),
                "direction": "0 = lebih mampu/baik, 1 = lebih rentan/buruk",
            })
    pd.DataFrame(mapping_rows).to_csv(os.path.join(OUTPUT_DIR, "06_mapping_4score18.csv"), index=False)

    return df_base, df_score, detail_score


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def get_variant_X_y(df_raw: pd.DataFrame, df_score: pd.DataFrame, variant: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    cfg = MODEL_VARIANTS[variant]

    if cfg["type"] == "raw18":
        features = cfg["features"]
        X = df_raw[features].copy()
        X = encode_model_dataframe(X)
        y = df_raw["target"].copy()
        return X, y, features

    if cfg["type"] == "score4":
        features = cfg["features"]
        X = df_score[features].copy()
        y = df_score["target"].copy()
        return X, y, features

    raise ValueError(f"Unknown variant type: {cfg['type']}")


def train_variant(df_raw: pd.DataFrame, df_score: pd.DataFrame, variant: str, random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    X, y, features = get_variant_X_y(df_raw, df_score, variant)
    model_type = MODEL_VARIANTS[variant]["type"]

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

    params = CB_PARAMS_4SCORE.copy() if model_type == "score4" else CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = False

    model = CatBoostClassifier(**params)
    model.fit(
        Pool(X_tr, y_tr),
        eval_set=Pool(X_val, y_val),
        plot=False,
    )

    prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
    best_thr, best_val_f1 = tune_threshold_for_f1_tidak(y_val, prob_val)

    prob_train = model.predict_proba(Pool(X_train, y_train))[:, 1]
    prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]

    pred_train_default = pred_from_threshold(prob_train, 0.50)
    pred_test_default = pred_from_threshold(prob_test, 0.50)

    pred_train_tuned = pred_from_threshold(prob_train, best_thr)
    pred_test_tuned = pred_from_threshold(prob_test, best_thr)

    train_default_m = compute_metrics(y_train, pred_train_default, prob_train)
    test_default_m = compute_metrics(y_test, pred_test_default, prob_test)

    train_tuned_m = compute_metrics(y_train, pred_train_tuned, prob_train)
    test_tuned_m = compute_metrics(y_test, pred_test_tuned, prob_test)

    cm = confusion_matrix(y_test, pred_test_tuned, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fi = model.get_feature_importance(Pool(X_test, y_test), type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "variant": variant,
        "feature": features,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)

    model_path = os.path.join(MODEL_DIR, f"{variant}.cbm")
    model.save_model(model_path)

    return {
        "variant": variant,
        "model_type": model_type,
        "features": features,
        "model": model,
        "threshold": best_thr,
        "val_best_f1_tidak": best_val_f1,
        "X_test": X_test,
        "y_test": y_test,
        "prob_test": prob_test,
        "pred_test_tuned": pred_test_tuned,
        "train_default_metrics": train_default_m,
        "test_default_metrics": test_default_m,
        "train_tuned_metrics": train_tuned_m,
        "test_tuned_metrics": test_tuned_m,
        "confusion_tuned": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "feature_importance": fi_df,
        "best_iteration": model.get_best_iteration(),
    }


def holdout_all(df_raw: pd.DataFrame, df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    sep("BAGIAN 2 — HOLD-OUT COMPARISON")

    rows = []
    fi_list = []
    result_map = {}

    for variant in MODEL_VARIANTS:
        res = train_variant(df_raw, df_score, variant, RANDOM_STATE)
        result_map[variant] = res

        test_tuned = res["test_tuned_metrics"]
        test_default = res["test_default_metrics"]
        train_tuned = res["train_tuned_metrics"]
        cm = res["confusion_tuned"]
        top = res["feature_importance"].iloc[0]

        rows.append({
            "variant": variant,
            "model_type": res["model_type"],
            "n_features": len(res["features"]),
            "features": ", ".join(res["features"]),
            "threshold_tuned": res["threshold"],
            "val_best_f1_tidak": res["val_best_f1_tidak"],
            **{f"test_tuned_{k}": v for k, v in test_tuned.items()},
            **{f"test_default_{k}": v for k, v in test_default.items()},
            **{f"train_tuned_{k}": v for k, v in train_tuned.items()},
            "gap_tuned_accuracy": abs(train_tuned["accuracy"] - test_tuned["accuracy"]),
            "gap_tuned_f1_tidak": abs(train_tuned["f1_tidak"] - test_tuned["f1_tidak"]),
            "gap_tuned_roc_auc": abs(train_tuned["roc_auc"] - test_tuned["roc_auc"]),
            **cm,
            "best_iteration": res["best_iteration"],
            "top_feature": top["feature"],
            "top_feature_importance_pct": top["importance_pct"],
        })

        fi_list.append(res["feature_importance"])

        report = classification_report(
            res["y_test"],
            res["pred_test_tuned"],
            target_names=["Tidak Layak", "Layak"],
            digits=4,
            zero_division=0,
        )
        with open(os.path.join(OUTPUT_DIR, f"report_{variant}.txt"), "w", encoding="utf-8") as f:
            f.write(report)

        print(
            f"  {variant:<30} "
            f"F1 Tidak={test_tuned['f1_tidak']:.4f} | "
            f"Acc={test_tuned['accuracy']:.4f} | "
            f"AUC={test_tuned['roc_auc']:.4f} | "
            f"Thr={res['threshold']:.2f} | "
            f"Top={top['feature']} ({top['importance_pct']:.2f}%)"
        )

    holdout_df = pd.DataFrame(rows)
    fi_df = pd.concat(fi_list, ignore_index=True)

    holdout_df.to_csv(os.path.join(OUTPUT_DIR, "07_holdout_comparison.csv"), index=False)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "08_feature_importance_all_variants.csv"), index=False)

    # Delta
    base = holdout_df[holdout_df["variant"] == "FOUR_SCORE_18_BOBOT_SAMA"].iloc[0]
    delta_rows = []
    for _, row in holdout_df.iterrows():
        delta_rows.append({
            "variant": row["variant"],
            "delta_accuracy_vs_4score": row["test_tuned_accuracy"] - base["test_tuned_accuracy"],
            "delta_f1_tidak_vs_4score": row["test_tuned_f1_tidak"] - base["test_tuned_f1_tidak"],
            "delta_roc_auc_vs_4score": row["test_tuned_roc_auc"] - base["test_tuned_roc_auc"],
            "delta_recall_tidak_vs_4score": row["test_tuned_recall_tidak"] - base["test_tuned_recall_tidak"],
            "delta_precision_tidak_vs_4score": row["test_tuned_precision_tidak"] - base["test_tuned_precision_tidak"],
            "gap_f1_tidak": row["gap_tuned_f1_tidak"],
            "top_feature": row["top_feature"],
            "top_feature_importance_pct": row["top_feature_importance_pct"],
        })
    pd.DataFrame(delta_rows).to_csv(os.path.join(OUTPUT_DIR, "09_delta_vs_4score.csv"), index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(holdout_df))
    w = 0.25

    ax.bar(x - w, holdout_df["test_tuned_accuracy"], width=w, label="Accuracy", edgecolor="white")
    ax.bar(x, holdout_df["test_tuned_f1_tidak"], width=w, label="F1 Tidak Layak", edgecolor="white")
    ax.bar(x + w, holdout_df["test_tuned_roc_auc"], width=w, label="ROC-AUC", edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(holdout_df["variant"], rotation=18, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Hold-out: Raw 18 vs 4 Skor 18", fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "07_holdout_comparison.png")

    # Plot FI
    for variant in MODEL_VARIANTS:
        temp = fi_df[fi_df["variant"] == variant].head(20).sort_values("importance")
        fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(temp))))
        ax.barh(temp["feature"], temp["importance"], edgecolor="white")
        ax.set_title(f"Feature Importance — {variant}", fontweight="bold")
        ax.set_xlabel("Importance")
        max_v = max(temp["importance"].max(), 1e-6)
        for y_i, v in enumerate(temp["importance"]):
            ax.text(v + max_v * 0.01, y_i, f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
        fig.tight_layout()
        save_fig(fig, f"FI_{variant}.png")

    return holdout_df, fi_df, result_map


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — K-FOLD DAN MULTI-RS
# ══════════════════════════════════════════════════════════════════════════════

def kfold_variant(df_raw: pd.DataFrame, df_score: pd.DataFrame, variant: str) -> Dict[str, Any]:
    X, y, features = get_variant_X_y(df_raw, df_score, variant)
    model_type = MODEL_VARIANTS[variant]["type"]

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

        params = CB_PARAMS_4SCORE.copy() if model_type == "score4" else CB_PARAMS.copy()
        params["random_seed"] = RANDOM_STATE + fold
        params["verbose"] = False

        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr, y_tr),
            eval_set=Pool(X_val, y_val),
            plot=False,
        )

        prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
        best_thr, best_val_f1 = tune_threshold_for_f1_tidak(y_val, prob_val)

        prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]
        pred_test = pred_from_threshold(prob_test, best_thr)

        metrics = compute_metrics(y_test, pred_test, prob_test)

        rows.append({
            "variant": variant,
            "fold": fold,
            "threshold_tuned": best_thr,
            "val_best_f1_tidak": best_val_f1,
            **metrics,
            "best_iteration": model.get_best_iteration(),
        })

    detail = pd.DataFrame(rows)
    agg = {"variant": variant}

    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        agg[f"{metric}_mean"] = detail[metric].mean()
        agg[f"{metric}_std"] = detail[metric].std()
        agg[f"{metric}_min"] = detail[metric].min()
        agg[f"{metric}_max"] = detail[metric].max()

    agg["threshold_mean"] = detail["threshold_tuned"].mean()
    agg["threshold_std"] = detail["threshold_tuned"].std()

    return {"detail": detail, "agg": agg}


def kfold_all(df_raw: pd.DataFrame, df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 3 — K-FOLD VALIDATION")

    details = []
    aggs = []

    for variant in MODEL_VARIANTS:
        res = kfold_variant(df_raw, df_score, variant)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<30} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "10_kfold_detail.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "11_kfold_summary.csv"), index=False)

    return detail_df, agg_df


def multi_rs_variant(df_raw: pd.DataFrame, df_score: pd.DataFrame, variant: str) -> Dict[str, Any]:
    rows = []

    for rs in MULTI_RS:
        res = train_variant(df_raw, df_score, variant, random_state=rs)

        test_m = res["test_tuned_metrics"]
        train_m = res["train_tuned_metrics"]
        top = res["feature_importance"].iloc[0]

        rows.append({
            "variant": variant,
            "random_state": rs,
            "threshold_tuned": res["threshold"],
            **test_m,
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            **res["confusion_tuned"],
            "top_feature": top["feature"],
            "top_feature_importance_pct": top["importance_pct"],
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

    agg["threshold_mean"] = detail["threshold_tuned"].mean()
    agg["threshold_std"] = detail["threshold_tuned"].std()

    return {"detail": detail, "agg": agg}


def multi_rs_all(df_raw: pd.DataFrame, df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 4 — MULTI-RANDOM-STATE")

    details = []
    aggs = []

    for variant in MODEL_VARIANTS:
        res = multi_rs_variant(df_raw, df_score, variant)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<30} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f} | "
            f"Gap F1={res['agg']['gap_f1_tidak_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "12_multi_rs_detail.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "13_multi_rs_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(agg_df["variant"], agg_df["f1_tidak_mean"], yerr=agg_df["f1_tidak_std"], edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean F1 Tidak Layak")
    ax.set_title("Multi-RS F1 Tidak Layak: Raw 18 vs 4 Skor 18", fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "13_multi_rs_f1_mean.png")

    return detail_df, agg_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — KEPUTUSAN DAN RINGKASAN
# ══════════════════════════════════════════════════════════════════════════════

def make_decision(holdout_df: pd.DataFrame, kfold_df: pd.DataFrame, rs_df: pd.DataFrame) -> pd.DataFrame:
    raw = holdout_df[holdout_df["variant"] == "RAW_18_TANPA_GAJI_KONSTAN"].iloc[0]
    score = holdout_df[holdout_df["variant"] == "FOUR_SCORE_18_BOBOT_SAMA"].iloc[0]

    raw_k = kfold_df[kfold_df["variant"] == "RAW_18_TANPA_GAJI_KONSTAN"].iloc[0]
    score_k = kfold_df[kfold_df["variant"] == "FOUR_SCORE_18_BOBOT_SAMA"].iloc[0]

    raw_r = rs_df[rs_df["variant"] == "RAW_18_TANPA_GAJI_KONSTAN"].iloc[0]
    score_r = rs_df[rs_df["variant"] == "FOUR_SCORE_18_BOBOT_SAMA"].iloc[0]

    rows = []

    for variant in MODEL_VARIANTS:
        h = holdout_df[holdout_df["variant"] == variant].iloc[0]
        k = kfold_df[kfold_df["variant"] == variant].iloc[0]
        r = rs_df[rs_df["variant"] == variant].iloc[0]

        if variant == "RAW_18_TANPA_GAJI_KONSTAN":
            methodological_note = (
                "Tidak ada double reading karena tidak memakai skor. "
                "Keunggulan CatBoost pada data mentah/kategorikal lebih terpakai. "
                "Namun interpretasi indikator komposit lebih lemah."
            )
        else:
            methodological_note = (
                "Tidak ada double reading karena fitur mentah hanya menjadi skor. "
                "Interpretasi indikator lebih kuat. "
                "Namun informasi detail variabel bisa hilang karena diringkas."
            )

        selection_score = (
            0.35 * h["test_tuned_f1_tidak"] +
            0.25 * r["f1_tidak_mean"] +
            0.15 * k["f1_tidak_mean"] +
            0.15 * h["test_tuned_roc_auc"] +
            0.10 * r["roc_auc_mean"] -
            0.10 * h["gap_tuned_f1_tidak"]
        )

        rows.append({
            "variant": variant,
            "selection_score": selection_score,
            "holdout_f1_tidak": h["test_tuned_f1_tidak"],
            "kfold_f1_tidak_mean": k["f1_tidak_mean"],
            "multi_rs_f1_tidak_mean": r["f1_tidak_mean"],
            "holdout_auc": h["test_tuned_roc_auc"],
            "multi_rs_auc_mean": r["roc_auc_mean"],
            "gap_f1_tidak": h["gap_tuned_f1_tidak"],
            "top_feature": h["top_feature"],
            "top_feature_importance_pct": h["top_feature_importance_pct"],
            "methodological_note": methodological_note,
        })

    decision_df = pd.DataFrame(rows).sort_values("selection_score", ascending=False).reset_index(drop=True)
    decision_df["rank"] = range(1, len(decision_df) + 1)

    best = decision_df.iloc[0]["variant"]

    if best == "RAW_18_TANPA_GAJI_KONSTAN":
        final_recommendation = (
            "RAW_18_TANPA_GAJI_KONSTAN lebih kuat secara prediksi. "
            "Model ini dapat dipilih jika tujuan utama adalah memaksimalkan performa dan tetap menghindari double reading."
        )
    else:
        final_recommendation = (
            "FOUR_SCORE_18_BOBOT_SAMA lebih kuat sebagai model interpretatif. "
            "Model ini dapat dipilih jika tujuan utama adalah kesederhanaan indikator dan argumentasi metodologis."
        )

    decision_df["final_recommendation_note"] = final_recommendation
    decision_df.to_csv(os.path.join(OUTPUT_DIR, "14_keputusan_raw18_vs_4score18.csv"), index=False)

    return decision_df


def write_summary(
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    decision_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 5 — RINGKASAN AKHIR")

    best = decision_df.iloc[0]

    lines = []
    lines.append("RINGKASAN — EKSPERIMEN RAW 18 VARIABEL VS 4 SKOR DARI 18 VARIABEL")
    lines.append("=" * 92)
    lines.append("")
    lines.append("A. KONSEP")
    lines.append("-" * 92)
    lines.append("Eksperimen ini membandingkan dua cara bebas double reading:")
    lines.append("1. RAW_18_TANPA_GAJI_KONSTAN: model langsung membaca 18 variabel mentah.")
    lines.append("2. FOUR_SCORE_18_BOBOT_SAMA: 18 variabel diringkas menjadi 4 skor bobot sama.")
    lines.append("")
    lines.append("Variabel yang dibuang:")
    for col in REMOVED_FEATURES:
        lines.append(f"- {col}")
    lines.append("")
    lines.append("B. 18 VARIABEL MENTAH")
    lines.append("-" * 92)
    for col in RAW_18_FEATURES:
        lines.append(f"- {col}")
    lines.append("")
    lines.append("C. 4 SKOR DARI 18 VARIABEL")
    lines.append("-" * 92)
    for score, comps in SCORE_COMPONENTS_18.items():
        comp_names = [c[0] for c in comps]
        lines.append(f"{score}: {', '.join(comp_names)}")
    lines.append("")
    lines.append("D. HASIL HOLD-OUT TUNED")
    lines.append("-" * 92)
    for _, r in holdout_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['test_tuned_f1_tidak']:.4f}, "
            f"Acc={r['test_tuned_accuracy']:.4f}, AUC={r['test_tuned_roc_auc']:.4f}, "
            f"Thr={r['threshold_tuned']:.2f}, Top={r['top_feature']} ({r['top_feature_importance_pct']:.2f}%)"
        )
    lines.append("")
    lines.append("E. HASIL K-FOLD")
    lines.append("-" * 92)
    for _, r in kfold_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}"
        )
    lines.append("")
    lines.append("F. HASIL MULTI-RANDOM-STATE")
    lines.append("-" * 92)
    for _, r in rs_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}, Gap F1={r['gap_f1_tidak_mean']:.4f}"
        )
    lines.append("")
    lines.append("G. KEPUTUSAN MODEL")
    lines.append("-" * 92)
    for _, r in decision_df.iterrows():
        lines.append(f"Rank {int(r['rank'])}: {r['variant']}")
        lines.append(f"  Selection score : {r['selection_score']:.4f}")
        lines.append(f"  Holdout F1 Tidak: {r['holdout_f1_tidak']:.4f}")
        lines.append(f"  Multi-RS F1     : {r['multi_rs_f1_tidak_mean']:.4f}")
        lines.append(f"  Catatan         : {r['methodological_note']}")
        lines.append("")
    lines.append("H. REKOMENDASI FINAL SEMENTARA")
    lines.append("-" * 92)
    lines.append(str(best["final_recommendation_note"]))
    lines.append("")
    lines.append("I. FILE PENTING")
    lines.append("-" * 92)
    lines.append("- 07_holdout_comparison.csv")
    lines.append("- 08_feature_importance_all_variants.csv")
    lines.append("- 09_delta_vs_4score.csv")
    lines.append("- 11_kfold_summary.csv")
    lines.append("- 13_multi_rs_summary.csv")
    lines.append("- 14_keputusan_raw18_vs_4score18.csv")
    lines.append("- Z_RINGKASAN_RAW18_VS_4SCORE18.txt")

    summary = "\n".join(lines)
    print(summary)

    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_RAW18_VS_4SCORE18.txt"), "w", encoding="utf-8") as f:
        f.write(summary)


def save_metadata(decision_df: pd.DataFrame) -> None:
    meta = {
        "script": "eksperimen_raw18_vs_4skor18.py",
        "drop_duplicates": DROP_DUPLICATES,
        "removed_features": REMOVED_FEATURES,
        "raw_18_features": RAW_18_FEATURES,
        "score_features": SCORE_FEATURES,
        "score_components_18": {k: [x[0] for x in v] for k, v in SCORE_COMPONENTS_18.items()},
        "model_variants": MODEL_VARIANTS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "multi_rs": MULTI_RS,
        "thresholds": THRESHOLDS.tolist(),
        "cb_params_raw18": CB_PARAMS,
        "cb_params_4score": CB_PARAMS_4SCORE,
        "decision": decision_df.to_dict(orient="records"),
        "note": "Script eksperimen. Tidak menimpa model final.",
    }

    with open(os.path.join(OUTPUT_DIR, "metadata_raw18_vs_4score18.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4, default=str)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI EKSPERIMEN — RAW 18 VS 4 SKOR 18")

    df_raw = load_clean_data()
    df_raw, df_score, detail_score = prepare_datasets(df_raw)

    holdout_df, fi_df, result_map = holdout_all(df_raw, df_score)
    kfold_detail_df, kfold_summary_df = kfold_all(df_raw, df_score)
    multi_detail_df, multi_summary_df = multi_rs_all(df_raw, df_score)

    decision_df = make_decision(
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
    )

    write_summary(
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
        decision_df=decision_df,
    )

    save_metadata(decision_df)

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Model kandidat: {MODEL_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File pertama yang harus dibaca:")
    print("  - Z_RINGKASAN_RAW18_VS_4SCORE18.txt")
    print("  - 14_keputusan_raw18_vs_4score18.csv")
    print("  - 07_holdout_comparison.csv")
    print("  - 11_kfold_summary.csv")
    print("  - 13_multi_rs_summary.csv")
    print("  - 08_feature_importance_all_variants.csv")


if __name__ == "__main__":
    main()
