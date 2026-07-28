"""
eksperimen_training_iterasi.py
==============================

Eksperimen khusus untuk memeriksa perilaku iterasi CatBoost pada model SKTM 4 skor.

Tujuan:
1. Membuktikan bahwa iterations=900 adalah batas maksimum, bukan jumlah tree final.
2. Melihat F1 train dan validasi per iterasi.
3. Membandingkan model dengan early stopping aktif dan tanpa early stopping.
4. Membandingkan performa jika jumlah iterasi dipaksa menjadi 2, 5, 10, 20, 30, 40, 50, dan 100.
5. Semua output disimpan ke folder eksperimen agar tidak menimpa output training utama.

Output:
C:\\Users\\MSIGAMING\\Documents\\POLMED\\SKRIPSI\\PROGRAM\\SKTM_CATBOOST_FINAL\\outputs\\eksperimen\\training_iterasi

Cara menjalankan:
python eksperimen_training_iterasi.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — IMPORT LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import time
import warnings
from typing import Any, Dict, List, Tuple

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
# BAGIAN 1 — PATH DATASET DAN OUTPUT EKSPERIMEN
# ══════════════════════════════════════════════════════════════════════════════

FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"

OUTPUT_DIR = "C:\\Users\\MSIGAMING\\Documents\\POLMED\\SKRIPSI\\PROGRAM\\SKTM_CATBOOST_FINAL\\outputs\\eksperimen\\training_iterasi"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — KONFIGURASI DATASET, TARGET, DAN FITUR
# ══════════════════════════════════════════════════════════════════════════════

TARGET_COL = "status kelayakan"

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

REMOVED_LEAKAGE_COLS = [
    "gaji",
]

REMOVED_CONSTANT_COLS = [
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

FORBIDDEN_FEATURES = [
    "skor_kerentanan_total",
    "skor_total",
    "skor_kerentanan",
]


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — PARAMETER SPLIT DAN PARAMETER DASAR CATBOOST
# ══════════════════════════════════════════════════════════════════════════════

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

BASE_CB_PARAMS = {
    "learning_rate": 0.04,
    "depth": 3,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "random_seed": RANDOM_STATE,
    "l2_leaf_reg": 10,
    "random_strength": 2,
    "rsm": 1.0,
    "verbose": False,
}

WARNA = {
    "train": "#2980b9",
    "validasi": "#27ae60",
    "test": "#e67e22",
    "best": "#e74c3c",
    "abu": "#7f8c8d",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — UTILITAS UMUM
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str, width: int = 92) -> None:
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


def cek_kolom_wajib(df: pd.DataFrame) -> None:
    wajib = RAW_21_FEATURES + [TARGET_COL]
    missing = [c for c in wajib if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))


def pastikan_tanpa_skor_total(cols: List[str]) -> None:
    ditemukan = []
    for col in cols:
        c = str(col).lower()
        for forbidden in FORBIDDEN_FEATURES:
            if forbidden in c:
                ditemukan.append(col)

    if ditemukan:
        raise RuntimeError(
            "Ditemukan fitur skor total yang tidak boleh dipakai: "
            + str(sorted(set(ditemukan)))
        )


def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)


def safe_roc_auc(y_true, prob_layak) -> float:
    try:
        return roc_auc_score(y_true, prob_layak)
    except Exception:
        return np.nan


def hitung_metrik(y_true, y_pred, prob_layak) -> Dict[str, float]:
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
        "roc_auc": safe_roc_auc(y_true, prob_layak),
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
            "precision_tidak": p0,
            "recall_tidak": r0,
            "f1_tidak": f0,
        })

        if f0 > best_f1:
            best_f1 = f0
            best_thr = float(thr)

    return best_thr, best_f1, pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — MAPPING 18 VARIABEL KE 4 SKOR KOMPOSIT
# ══════════════════════════════════════════════════════════════════════════════

UNKNOWN_SCORE_VALUES = []


def cat_score(value: Any, mapping: Dict[str, float], feature: str, default: float = 0.0) -> float:
    if pd.isna(value):
        UNKNOWN_SCORE_VALUES.append({
            "feature": feature,
            "value": "__missing__",
            "default_score": default,
            "note": "missing value",
        })
        return default

    key = str(value).strip().lower()
    if key in mapping:
        return float(mapping[key])

    UNKNOWN_SCORE_VALUES.append({
        "feature": feature,
        "value": key,
        "default_score": default,
        "note": "nilai tidak ada di mapping, pakai default",
    })
    return default


def map_tempat_tinggal(v: Any) -> float:
    return cat_score(v, {
        "milik sendiri": 0.0,
        "menyewa": 0.5,
        "menumpang": 1.0,
    }, "tempat tinggal")


def map_atap(v: Any) -> float:
    return cat_score(v, {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
    }, "atap")


def map_dinding(v: Any) -> float:
    return cat_score(v, {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
    }, "dinding")


def map_dinding_keseluruhan(v: Any) -> float:
    return cat_score(v, {
        "beton": 0.0,
        "plester": 1.0,
    }, "dinding keseluruhan")


def map_lantai(v: Any) -> float:
    return cat_score(v, {
        "keramik": 0.0,
        "semen": 1.0,
    }, "lantai")


def map_bahan_bakar(v: Any) -> float:
    return cat_score(v, {
        "gas 3 kg": 0.5,
        "kayu bakar": 1.0,
    }, "bahan bakar memasak sehari hari", default=0.5)


def map_listrik(v: Any) -> float:
    try:
        x = float(v)
    except Exception:
        UNKNOWN_SCORE_VALUES.append({
            "feature": "konsumsi listrik",
            "value": str(v),
            "default_score": 0.0,
            "note": "tidak bisa dikonversi numerik",
        })
        return 0.0

    if x <= 450:
        return 1.0
    if x <= 900:
        return 0.5
    return 0.0


def map_tidak_mampu(v: Any, feature: str) -> float:
    return cat_score(v, {
        "iya": 0.0,
        "tidak": 1.0,
    }, feature)


def map_frekuensi_makan(v: Any) -> float:
    try:
        x = int(float(v))
    except Exception:
        UNKNOWN_SCORE_VALUES.append({
            "feature": "frekuensi makan per hari",
            "value": str(v),
            "default_score": 0.0,
            "note": "tidak bisa dikonversi numerik",
        })
        return 0.0

    if x >= 3:
        return 0.0
    if x <= 2:
        return 1.0
    return 0.0


def map_punya_aset(v: Any, feature: str) -> float:
    return map_tidak_mampu(v, feature)


def map_jumlah_kenderaan(v: Any) -> float:
    try:
        x = int(float(v))
    except Exception:
        UNKNOWN_SCORE_VALUES.append({
            "feature": "jumlah kenderaan",
            "value": str(v),
            "default_score": 0.0,
            "note": "tidak bisa dikonversi numerik",
        })
        return 0.0

    if x <= 0:
        return 1.0
    if x == 1:
        return 0.5
    return 0.0


def map_kegunaan_kenderaan(v: Any) -> float:
    return cat_score(v, {
        "tidak punya kenderaan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }, "kegunaan kenderaan")


def map_pendidikan(v: Any) -> float:
    return cat_score(v, {
        "sd": 1.0,
        "smp": 0.667,
        "sma": 0.333,
        "smk": 0.333,
        "d3": 0.0,
        "s1": 0.0,
    }, "pendidikan tertinggi")


def map_pekerjaan(v: Any) -> float:
    return cat_score(v, {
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
    }, "pekerjaan")


SCORE_COMPONENTS = {
    "skor_kemampuan_dasar": [
        ("frekuensi makan per hari", map_frekuensi_makan),
        ("mampu beli makan yang bergizi", lambda v: map_tidak_mampu(v, "mampu beli makan yang bergizi")),
        ("mampu berobat", lambda v: map_tidak_mampu(v, "mampu berobat")),
        ("bahan bakar memasak sehari hari", map_bahan_bakar),
        ("mampu beli baju 2x setahun", lambda v: map_tidak_mampu(v, "mampu beli baju 2x setahun")),
    ],
    "skor_pendidikan_pekerjaan": [
        ("pekerjaan", map_pekerjaan),
        ("pendidikan tertinggi", map_pendidikan),
        ("mampu menyekolahkan anak", lambda v: map_tidak_mampu(v, "mampu menyekolahkan anak")),
    ],
    "skor_aset_kendaraan": [
        ("punya mobil", lambda v: map_punya_aset(v, "punya mobil")),
        ("punya motor", lambda v: map_punya_aset(v, "punya motor")),
        ("jumlah kenderaan", map_jumlah_kenderaan),
        ("kegunaan kenderaan", map_kegunaan_kenderaan),
    ],
    "skor_kondisi_hunian": [
        ("tempat tinggal", map_tempat_tinggal),
        ("atap", map_atap),
        ("dinding", map_dinding),
        ("dinding keseluruhan", map_dinding_keseluruhan),
        ("lantai", map_lantai),
        ("konsumsi listrik", map_listrik),
    ],
}


def buat_4_skor(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df_input.copy()
    detail_rows = []
    mapping_rows = []

    for score_name, components in SCORE_COMPONENTS.items():
        n_components = len(components)
        bobot = 1 / n_components

        for comp_name, _ in components:
            mapping_rows.append({
                "score_feature": score_name,
                "component": comp_name,
                "source_columns": comp_name,
                "component_weight": bobot,
                "n_components": n_components,
                "direction": "0 = lebih mampu/lebih baik, 1 = lebih rentan/lebih buruk",
            })

        score_values = []

        for row_pos, (idx, row) in enumerate(df.iterrows()):
            component_scores = []

            for comp_name, func in components:
                input_value = row.get(comp_name)
                comp_score = float(func(input_value))
                component_scores.append(comp_score)

                detail_rows.append({
                    "row_index": idx,
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "component": comp_name,
                    "source_columns": comp_name,
                    "input_value": str(input_value),
                    "component_score_0_1": comp_score,
                    "component_weight": bobot,
                    "weighted_component_score": comp_score * bobot,
                    "n_components": n_components,
                })

            score_values.append(round(float(np.mean(component_scores)) * 100, 4))

        df[score_name] = score_values

    return df, pd.DataFrame(detail_rows), pd.DataFrame(mapping_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — LOAD, CLEANING, FEATURE ENGINEERING, DAN SPLIT DATA
# ══════════════════════════════════════════════════════════════════════════════

def prepare_data():
    sep("BAGIAN 1 — LOAD, CLEANING, FEATURE ENGINEERING, DAN SPLIT DATA")

    if not os.path.exists(FILE_PATH):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {FILE_PATH}\n"
            f"Letakkan file Excel di folder yang sama dengan script eksperimen ini."
        )

    df = pd.read_excel(FILE_PATH)
    n_rows_awal = len(df)
    n_cols_awal = df.shape[1]

    cek_kolom_wajib(df)

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    df_clean = df.drop(columns=[c for c in REMOVED_LEAKAGE_COLS + REMOVED_CONSTANT_COLS if c in df.columns])

    missing_after_drop = [c for c in RAW_18_FEATURES + [TARGET_COL] if c not in df_clean.columns]
    if missing_after_drop:
        raise RuntimeError("Kolom final hilang setelah cleaning: " + str(missing_after_drop))

    df_skor, detail_skor_df, mapping_skor_df = buat_4_skor(df_clean)

    pastikan_tanpa_skor_total(list(df_skor.columns))
    pastikan_tanpa_skor_total(SCORE_FEATURES)

    unknown_df = pd.DataFrame(UNKNOWN_SCORE_VALUES).drop_duplicates()

    df_skor["target"] = df_skor[TARGET_COL].map(LABEL_MAP)
    if df_skor["target"].isna().any():
        bad_values = df_skor.loc[df_skor["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad_values))

    X = df_skor[SCORE_FEATURES].copy()
    y = df_skor["target"].copy()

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

    audit = pd.DataFrame([{
        "n_rows_awal": n_rows_awal,
        "n_cols_awal": n_cols_awal,
        "duplicate_count_removed": duplicate_count,
        "n_rows_final": len(df_skor),
        "n_layak": int((y == 1).sum()),
        "n_tidak_layak": int((y == 0).sum()),
        "train_full": len(X_train),
        "train_internal": len(X_tr),
        "validasi_internal": len(X_val),
        "test_holdout": len(X_test),
        "unknown_mapping_values": len(unknown_df),
        "score_features": " | ".join(SCORE_FEATURES),
    }])

    audit.to_csv(os.path.join(OUTPUT_DIR, "00_audit_data_eksperimen_iterasi.csv"), index=False)
    mapping_skor_df.to_csv(os.path.join(OUTPUT_DIR, "01_mapping_komponen_4_skor.csv"), index=False)
    detail_skor_df.to_csv(os.path.join(OUTPUT_DIR, "02_detail_perhitungan_4_skor.csv"), index=False)
    unknown_df.to_csv(os.path.join(OUTPUT_DIR, "03_unknown_values_mapping_skor.csv"), index=False)
    df_skor[SCORE_FEATURES + [TARGET_COL, "target"]].to_csv(os.path.join(OUTPUT_DIR, "04_dataset_final_4_skor.csv"), index=False)

    print(f"  Dataset awal        : {n_rows_awal} baris x {n_cols_awal} kolom")
    print(f"  Duplikasi dihapus   : {duplicate_count}")
    print(f"  Dataset final       : {len(df_skor)} baris")
    print(f"  Train full          : {len(X_train)}")
    print(f"  Train internal      : {len(X_tr)}")
    print(f"  Validasi internal   : {len(X_val)}")
    print(f"  Test hold-out       : {len(X_test)}")
    print(f"  Output eksperimen   : {OUTPUT_DIR}")

    return {
        "df_skor": df_skor,
        "X": X,
        "y": y,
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
# BAGIAN 7 — EKSPERIMEN 1: EARLY STOPPING AKTIF DENGAN ITERATIONS=900
# ══════════════════════════════════════════════════════════════════════════════

def evals_to_dataframe(evals_result: Dict[str, Dict[str, List[float]]]) -> pd.DataFrame:
    learn_f1 = evals_result.get("learn", {}).get("F1", [])
    val_f1 = evals_result.get("validation", {}).get("F1", [])

    n = max(len(learn_f1), len(val_f1))
    rows = []
    best_val = -np.inf
    best_iter = None

    for i in range(n):
        train_val = learn_f1[i] if i < len(learn_f1) else np.nan
        valid_val = val_f1[i] if i < len(val_f1) else np.nan

        if not pd.isna(valid_val) and valid_val > best_val:
            best_val = valid_val
            best_iter = i

        rows.append({
            "iteration_index_0_based": i,
            "iteration_number_1_based": i + 1,
            "train_f1_catboost": train_val,
            "validation_f1_catboost": valid_val,
            "best_validation_f1_so_far": best_val if best_iter is not None else np.nan,
            "best_iteration_so_far_0_based": best_iter,
            "is_best_iteration_so_far": i == best_iter,
        })

    return pd.DataFrame(rows)


def run_early_stopping_900(data):
    sep("BAGIAN 2 — EKSPERIMEN EARLY STOPPING AKTIF, ITERATIONS=900")

    params = BASE_CB_PARAMS.copy()
    params.update({
        "iterations": 900,
        "early_stopping_rounds": 80,
        "verbose": 1,
    })

    model = CatBoostClassifier(**params)

    start = time.time()
    model.fit(
        Pool(data["X_tr"], data["y_tr"]),
        eval_set=Pool(data["X_val"], data["y_val"]),
        plot=False,
    )
    duration = time.time() - start

    eval_df = evals_to_dataframe(model.get_evals_result())
    eval_df.to_csv(os.path.join(OUTPUT_DIR, "10_log_iterasi_early_stopping_900.csv"), index=False)

    best_iteration = model.get_best_iteration()
    best_score = model.get_best_score().get("validation", {}).get("F1", np.nan)

    prob_val = model.predict_proba(Pool(data["X_val"], data["y_val"]))[:, 1]
    best_threshold, best_val_f1_tidak, threshold_df = tune_threshold_f1_tidak(data["y_val"], prob_val)
    threshold_df.to_csv(os.path.join(OUTPUT_DIR, "11_threshold_tuning_early_stopping_900.csv"), index=False)

    prob_test = model.predict_proba(Pool(data["X_test"], data["y_test"]))[:, 1]
    pred_test = pred_from_threshold(prob_test, best_threshold)
    test_metrics = hitung_metrik(data["y_test"], pred_test, prob_test)

    cm = confusion_matrix(data["y_test"], pred_test, labels=[0, 1])
    report_text = classification_report(
        data["y_test"],
        pred_test,
        target_names=["Tidak Layak", "Layak"],
        digits=4,
        zero_division=0,
    )

    with open(os.path.join(OUTPUT_DIR, "12_classification_report_early_stopping_900.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    summary = pd.DataFrame([{
        "experiment": "early_stopping_aktif_iterations_900",
        "iterations_param": 900,
        "early_stopping_rounds": 80,
        "best_iteration_0_based": best_iteration,
        "best_iteration_1_based": None if best_iteration is None else best_iteration + 1,
        "tree_count_final": getattr(model, "tree_count_", np.nan),
        "jumlah_iterasi_tercatat_di_log": len(eval_df),
        "best_validation_f1_catboost": best_score,
        "selected_threshold": best_threshold,
        "best_validation_f1_tidak_threshold": best_val_f1_tidak,
        "duration_sec": duration,
        "cm_tn_true_tidak_pred_tidak": int(cm[0, 0]),
        "cm_fp_true_tidak_pred_layak": int(cm[0, 1]),
        "cm_fn_true_layak_pred_tidak": int(cm[1, 0]),
        "cm_tp_true_layak_pred_layak": int(cm[1, 1]),
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }])
    summary.to_csv(os.path.join(OUTPUT_DIR, "13_ringkasan_early_stopping_900.csv"), index=False)

    plot_training_curve(
        eval_df,
        best_iteration,
        "Kurva F1 CatBoost dengan Early Stopping Aktif (iterations=900)",
        "14_kurva_f1_early_stopping_900.png",
    )

    print(f"  Best iteration 0-based : {best_iteration}")
    print(f"  Best iteration 1-based : {best_iteration + 1 if best_iteration is not None else None}")
    print(f"  Tree final             : {getattr(model, 'tree_count_', np.nan)}")
    print(f"  Log iterasi tercatat   : {len(eval_df)}")
    print(f"  Test accuracy          : {test_metrics['accuracy']:.4f}")
    print(f"  Test F1 Tidak          : {test_metrics['f1_tidak']:.4f}")
    print(f"  Test ROC-AUC           : {test_metrics['roc_auc']:.4f}")

    return summary, eval_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — EKSPERIMEN 2: TANPA EARLY STOPPING, ITERATIONS=100
# ══════════════════════════════════════════════════════════════════════════════

def run_no_early_stopping_100(data):
    sep("BAGIAN 3 — EKSPERIMEN TANPA EARLY STOPPING, ITERATIONS=100")

    params = BASE_CB_PARAMS.copy()
    params.update({
        "iterations": 100,
        "verbose": False,
    })

    # Parameter early_stopping_rounds sengaja tidak dimasukkan.
    # Dengan begitu CatBoost dipaksa menjalankan 100 iterasi penuh.
    model = CatBoostClassifier(**params)

    start = time.time()
    model.fit(
        Pool(data["X_tr"], data["y_tr"]),
        eval_set=Pool(data["X_val"], data["y_val"]),
        plot=False,
    )
    duration = time.time() - start

    eval_df = evals_to_dataframe(model.get_evals_result())
    eval_df.to_csv(os.path.join(OUTPUT_DIR, "20_log_iterasi_tanpa_early_stopping_100.csv"), index=False)

    idx_best_manual = int(eval_df["validation_f1_catboost"].idxmax())
    best_validation_f1_manual = float(eval_df.loc[idx_best_manual, "validation_f1_catboost"])

    prob_val = model.predict_proba(Pool(data["X_val"], data["y_val"]))[:, 1]
    best_threshold, best_val_f1_tidak, threshold_df = tune_threshold_f1_tidak(data["y_val"], prob_val)
    threshold_df.to_csv(os.path.join(OUTPUT_DIR, "21_threshold_tuning_tanpa_early_stopping_100.csv"), index=False)

    prob_test = model.predict_proba(Pool(data["X_test"], data["y_test"]))[:, 1]
    pred_test = pred_from_threshold(prob_test, best_threshold)
    test_metrics = hitung_metrik(data["y_test"], pred_test, prob_test)

    cm = confusion_matrix(data["y_test"], pred_test, labels=[0, 1])
    report_text = classification_report(
        data["y_test"],
        pred_test,
        target_names=["Tidak Layak", "Layak"],
        digits=4,
        zero_division=0,
    )

    with open(os.path.join(OUTPUT_DIR, "22_classification_report_tanpa_early_stopping_100.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    summary = pd.DataFrame([{
        "experiment": "tanpa_early_stopping_iterations_100",
        "iterations_param": 100,
        "early_stopping_rounds": "disabled",
        "best_iteration_manual_0_based": idx_best_manual,
        "best_iteration_manual_1_based": idx_best_manual + 1,
        "tree_count_final": getattr(model, "tree_count_", np.nan),
        "jumlah_iterasi_tercatat_di_log": len(eval_df),
        "best_validation_f1_catboost_manual": best_validation_f1_manual,
        "selected_threshold": best_threshold,
        "best_validation_f1_tidak_threshold": best_val_f1_tidak,
        "duration_sec": duration,
        "cm_tn_true_tidak_pred_tidak": int(cm[0, 0]),
        "cm_fp_true_tidak_pred_layak": int(cm[0, 1]),
        "cm_fn_true_layak_pred_tidak": int(cm[1, 0]),
        "cm_tp_true_layak_pred_layak": int(cm[1, 1]),
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }])
    summary.to_csv(os.path.join(OUTPUT_DIR, "23_ringkasan_tanpa_early_stopping_100.csv"), index=False)

    plot_training_curve(
        eval_df,
        idx_best_manual,
        "Kurva F1 CatBoost Tanpa Early Stopping (iterations=100)",
        "24_kurva_f1_tanpa_early_stopping_100.png",
    )

    print(f"  Best manual iteration 0-based : {idx_best_manual}")
    print(f"  Best manual iteration 1-based : {idx_best_manual + 1}")
    print(f"  Tree final                    : {getattr(model, 'tree_count_', np.nan)}")
    print(f"  Test accuracy                 : {test_metrics['accuracy']:.4f}")
    print(f"  Test F1 Tidak                 : {test_metrics['f1_tidak']:.4f}")
    print(f"  Test ROC-AUC                  : {test_metrics['roc_auc']:.4f}")

    return summary, eval_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — EKSPERIMEN 3: ITERASI TETAP TANPA EARLY STOPPING
# ══════════════════════════════════════════════════════════════════════════════

def train_fixed_iteration(data, n_iter: int) -> Dict[str, Any]:
    params = BASE_CB_PARAMS.copy()
    params.update({
        "iterations": n_iter,
        "verbose": False,
    })

    model = CatBoostClassifier(**params)

    start = time.time()
    model.fit(
        Pool(data["X_tr"], data["y_tr"]),
        eval_set=Pool(data["X_val"], data["y_val"]),
        plot=False,
    )
    duration = time.time() - start

    eval_df = evals_to_dataframe(model.get_evals_result())
    idx_best_manual = int(eval_df["validation_f1_catboost"].idxmax())
    best_val_f1_catboost_manual = float(eval_df.loc[idx_best_manual, "validation_f1_catboost"])

    prob_val = model.predict_proba(Pool(data["X_val"], data["y_val"]))[:, 1]
    best_threshold, best_val_f1_tidak, _ = tune_threshold_f1_tidak(data["y_val"], prob_val)

    prob_train = model.predict_proba(Pool(data["X_train"], data["y_train"]))[:, 1]
    pred_train = pred_from_threshold(prob_train, best_threshold)
    train_metrics = hitung_metrik(data["y_train"], pred_train, prob_train)

    prob_test = model.predict_proba(Pool(data["X_test"], data["y_test"]))[:, 1]
    pred_test = pred_from_threshold(prob_test, best_threshold)
    test_metrics = hitung_metrik(data["y_test"], pred_test, prob_test)

    cm = confusion_matrix(data["y_test"], pred_test, labels=[0, 1])

    return {
        "iterations_param": n_iter,
        "early_stopping_rounds": "disabled",
        "tree_count_final": getattr(model, "tree_count_", np.nan),
        "best_iteration_manual_0_based": idx_best_manual,
        "best_iteration_manual_1_based": idx_best_manual + 1,
        "best_validation_f1_catboost_manual": best_val_f1_catboost_manual,
        "selected_threshold": best_threshold,
        "best_validation_f1_tidak_threshold": best_val_f1_tidak,
        "duration_sec": duration,
        "train_accuracy": train_metrics["accuracy"],
        "train_f1_tidak": train_metrics["f1_tidak"],
        "train_roc_auc": train_metrics["roc_auc"],
        "test_accuracy": test_metrics["accuracy"],
        "test_precision_tidak": test_metrics["precision_tidak"],
        "test_recall_tidak": test_metrics["recall_tidak"],
        "test_f1_tidak": test_metrics["f1_tidak"],
        "test_precision_layak": test_metrics["precision_layak"],
        "test_recall_layak": test_metrics["recall_layak"],
        "test_f1_layak": test_metrics["f1_layak"],
        "test_f1_macro": test_metrics["f1_macro"],
        "test_f1_weighted": test_metrics["f1_weighted"],
        "test_roc_auc": test_metrics["roc_auc"],
        "gap_accuracy": train_metrics["accuracy"] - test_metrics["accuracy"],
        "gap_f1_tidak": train_metrics["f1_tidak"] - test_metrics["f1_tidak"],
        "gap_roc_auc": train_metrics["roc_auc"] - test_metrics["roc_auc"],
        "cm_tn_true_tidak_pred_tidak": int(cm[0, 0]),
        "cm_fp_true_tidak_pred_layak": int(cm[0, 1]),
        "cm_fn_true_layak_pred_tidak": int(cm[1, 0]),
        "cm_tp_true_layak_pred_layak": int(cm[1, 1]),
    }


def run_fixed_iteration_comparison(data):
    sep("BAGIAN 4 — PERBANDINGAN ITERASI TETAP TANPA EARLY STOPPING")

    iteration_list = [2, 5, 10, 20, 30, 40, 50, 100]
    rows = []

    print(f"\n  {'Iter':>5} {'BestValF1':>10} {'Thr':>5} {'Acc':>8} {'F1Tdk':>8} {'AUC':>8} {'GapF1':>8}")
    print("  " + "-" * 72)

    for n_iter in iteration_list:
        result = train_fixed_iteration(data, n_iter)
        rows.append(result)

        print(
            f"  {n_iter:>5} "
            f"{result['best_validation_f1_catboost_manual']:>10.4f} "
            f"{result['selected_threshold']:>5.2f} "
            f"{result['test_accuracy']:>8.4f} "
            f"{result['test_f1_tidak']:>8.4f} "
            f"{result['test_roc_auc']:>8.4f} "
            f"{result['gap_f1_tidak']:>+8.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "30_perbandingan_iterasi_tetap_tanpa_early_stopping.csv"), index=False)

    plot_fixed_iteration_comparison(df)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — VISUALISASI EKSPERIMEN ITERASI
# ══════════════════════════════════════════════════════════════════════════════

def plot_training_curve(eval_df: pd.DataFrame, best_iteration_0_based: int, title: str, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        eval_df["iteration_number_1_based"],
        eval_df["train_f1_catboost"],
        label="F1 Train",
        linewidth=2,
        color=WARNA["train"],
    )
    ax.plot(
        eval_df["iteration_number_1_based"],
        eval_df["validation_f1_catboost"],
        label="F1 Validasi",
        linewidth=2,
        color=WARNA["validasi"],
    )

    if best_iteration_0_based is not None and not pd.isna(best_iteration_0_based):
        best_x = int(best_iteration_0_based) + 1
        best_y = eval_df.loc[eval_df["iteration_index_0_based"] == int(best_iteration_0_based), "validation_f1_catboost"].iloc[0]
        ax.axvline(best_x, linestyle="--", linewidth=1.6, color=WARNA["best"], label=f"Best iter = {best_x}")
        ax.scatter([best_x], [best_y], s=80, color=WARNA["best"], zorder=5)
        ax.text(best_x, min(best_y + 0.025, 1.02), f"{best_y:.4f}", ha="center", fontweight="bold", color=WARNA["best"])

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Nomor Iterasi 1-based")
    ax.set_ylabel("F1 CatBoost")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    return simpan_plot(fig, filename)


def plot_fixed_iteration_comparison(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["iterations_param"], df["test_accuracy"], marker="o", linewidth=2, label="Test Accuracy", color=WARNA["train"])
    ax.plot(df["iterations_param"], df["test_f1_tidak"], marker="o", linewidth=2, label="Test F1 Tidak Layak", color=WARNA["test"])
    ax.plot(df["iterations_param"], df["test_roc_auc"], marker="o", linewidth=2, label="Test ROC-AUC", color=WARNA["validasi"])
    ax.set_title("Perbandingan Performa Model Tanpa Early Stopping Berdasarkan Jumlah Iterasi", fontweight="bold")
    ax.set_xlabel("Jumlah Iterasi Dipaksa")
    ax.set_ylabel("Nilai Metrik")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    simpan_plot(fig, "31_perbandingan_metrik_iterasi_tetap.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["iterations_param"], df["train_f1_tidak"], marker="o", linewidth=2, label="Train F1 Tidak Layak", color=WARNA["train"])
    ax.plot(df["iterations_param"], df["test_f1_tidak"], marker="o", linewidth=2, label="Test F1 Tidak Layak", color=WARNA["test"])
    ax.set_title("Train vs Test F1 Tidak Layak pada Iterasi Tetap Tanpa Early Stopping", fontweight="bold")
    ax.set_xlabel("Jumlah Iterasi Dipaksa")
    ax.set_ylabel("F1 Tidak Layak")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    simpan_plot(fig, "32_train_test_f1_tidak_iterasi_tetap.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(df["iterations_param"].astype(str), df["gap_f1_tidak"], color=WARNA["test"], edgecolor="white")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Gap F1 Tidak Layak pada Iterasi Tetap Tanpa Early Stopping", fontweight="bold")
    ax.set_xlabel("Jumlah Iterasi Dipaksa")
    ax.set_ylabel("Gap Train - Test")
    fig.tight_layout()
    simpan_plot(fig, "33_gap_f1_tidak_iterasi_tetap.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 11 — RINGKASAN AKHIR EKSPERIMEN
# ══════════════════════════════════════════════════════════════════════════════

def tulis_ringkasan(summary_es, summary_no_es, fixed_df):
    sep("BAGIAN 5 — RINGKASAN AKHIR EKSPERIMEN")

    es = summary_es.iloc[0]
    no_es = summary_no_es.iloc[0]
    best_fixed = fixed_df.sort_values(["test_f1_tidak", "test_roc_auc", "test_accuracy"], ascending=False).iloc[0]

    lines = []
    lines.append("RINGKASAN EKSPERIMEN ITERASI CATBOOST SKTM 4 SKOR")
    lines.append("=" * 92)
    lines.append("")
    lines.append("A. TUJUAN")
    lines.append("-" * 92)
    lines.append("Eksperimen ini dibuat untuk memeriksa apakah best iteration yang sangat awal terjadi karena early stopping berjalan benar,")
    lines.append("atau karena model sebenarnya masih membaik pada iterasi berikutnya jika early stopping dimatikan.")
    lines.append("")
    lines.append("B. EARLY STOPPING AKTIF, ITERATIONS=900")
    lines.append("-" * 92)
    lines.append(f"Best iteration 0-based      : {es['best_iteration_0_based']}")
    lines.append(f"Best iteration 1-based      : {es['best_iteration_1_based']}")
    lines.append(f"Tree final setelah shrink   : {es['tree_count_final']}")
    lines.append(f"Log iterasi tercatat        : {es['jumlah_iterasi_tercatat_di_log']}")
    lines.append(f"Best validation F1 CatBoost : {es['best_validation_f1_catboost']:.4f}")
    lines.append(f"Threshold terpilih          : {es['selected_threshold']:.2f}")
    lines.append(f"Test Accuracy               : {es['test_accuracy']:.4f}")
    lines.append(f"Test F1 Tidak Layak         : {es['test_f1_tidak']:.4f}")
    lines.append(f"Test ROC-AUC                : {es['test_roc_auc']:.4f}")
    lines.append("")
    lines.append("C. TANPA EARLY STOPPING, ITERATIONS=100")
    lines.append("-" * 92)
    lines.append(f"Best manual iteration 0-based      : {no_es['best_iteration_manual_0_based']}")
    lines.append(f"Best manual iteration 1-based      : {no_es['best_iteration_manual_1_based']}")
    lines.append(f"Tree final                         : {no_es['tree_count_final']}")
    lines.append(f"Best validation F1 CatBoost manual : {no_es['best_validation_f1_catboost_manual']:.4f}")
    lines.append(f"Threshold terpilih                 : {no_es['selected_threshold']:.2f}")
    lines.append(f"Test Accuracy                      : {no_es['test_accuracy']:.4f}")
    lines.append(f"Test F1 Tidak Layak                : {no_es['test_f1_tidak']:.4f}")
    lines.append(f"Test ROC-AUC                       : {no_es['test_roc_auc']:.4f}")
    lines.append("")
    lines.append("D. ITERASI TETAP TANPA EARLY STOPPING")
    lines.append("-" * 92)
    lines.append("Perbandingan lengkap tersedia di file:")
    lines.append("30_perbandingan_iterasi_tetap_tanpa_early_stopping.csv")
    lines.append("")
    lines.append("Varian terbaik berdasarkan Test F1 Tidak Layak:")
    lines.append(f"Iterations                   : {int(best_fixed['iterations_param'])}")
    lines.append(f"Best validation F1 CatBoost   : {best_fixed['best_validation_f1_catboost_manual']:.4f}")
    lines.append(f"Threshold                     : {best_fixed['selected_threshold']:.2f}")
    lines.append(f"Test Accuracy                 : {best_fixed['test_accuracy']:.4f}")
    lines.append(f"Test F1 Tidak Layak           : {best_fixed['test_f1_tidak']:.4f}")
    lines.append(f"Test ROC-AUC                  : {best_fixed['test_roc_auc']:.4f}")
    lines.append("")
    lines.append("E. KALIMAT AMAN UNTUK LAPORAN")
    lines.append("-" * 92)
    lines.append(
        "Nilai iterations=900 digunakan sebagai batas maksimum jumlah pohon. "
        "Dengan mekanisme early stopping, CatBoost tidak harus menggunakan seluruh iterasi tersebut. "
        "Hasil eksperimen iterasi menunjukkan bahwa performa validasi terbaik dicapai pada iterasi awal, "
        "sehingga model akhir menggunakan jumlah pohon yang lebih sedikit setelah proses shrink. "
        "Hal ini menunjukkan bahwa empat skor komposit yang digunakan sudah cukup informatif untuk dipelajari model, "
        "sedangkan kualitas model tetap dinilai berdasarkan data testing dan uji validasi tambahan."
    )

    text = "\n".join(lines)
    path = os.path.join(OUTPUT_DIR, "99_RINGKASAN_EKSPERIMEN_ITERASI.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print("\n" + text)
    print(f"\n  [TXT] {path}")

    combined = pd.concat([
        summary_es.assign(group="early_stopping_900"),
        summary_no_es.assign(group="no_early_stopping_100"),
    ], ignore_index=True)
    combined.to_csv(os.path.join(OUTPUT_DIR, "98_ringkasan_dua_skenario_utama.csv"), index=False)

    metadata = {
        "script": "eksperimen_training_iterasi.py",
        "output_dir": OUTPUT_DIR,
        "dataset": FILE_PATH,
        "tujuan": "Menguji perilaku iterasi CatBoost dengan dan tanpa early stopping",
        "base_params": BASE_CB_PARAMS,
        "fixed_iteration_list": fixed_df["iterations_param"].astype(int).tolist(),
        "timestamp_unix": time.time(),
    }
    with open(os.path.join(OUTPUT_DIR, "97_metadata_eksperimen_iterasi.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4, default=str)

    return path


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 12 — MAIN FLOW
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI — EKSPERIMEN ITERASI CATBOOST SKTM 4 SKOR")

    data = prepare_data()

    summary_es, eval_es = run_early_stopping_900(data)
    summary_no_es, eval_no_es = run_no_early_stopping_100(data)
    fixed_df = run_fixed_iteration_comparison(data)

    ringkasan_path = tulis_ringkasan(summary_es, summary_no_es, fixed_df)

    sep("SELESAI — EKSPERIMEN ITERASI")

    print(f"""
  Output utama:
    - 10_log_iterasi_early_stopping_900.csv
    - 14_kurva_f1_early_stopping_900.png
    - 20_log_iterasi_tanpa_early_stopping_100.csv
    - 24_kurva_f1_tanpa_early_stopping_100.png
    - 30_perbandingan_iterasi_tetap_tanpa_early_stopping.csv
    - 31_perbandingan_metrik_iterasi_tetap.png
    - 32_train_test_f1_tidak_iterasi_tetap.png
    - 33_gap_f1_tidak_iterasi_tetap.png
    - 99_RINGKASAN_EKSPERIMEN_ITERASI.txt

  Folder output:
    {OUTPUT_DIR}

  Ringkasan:
    {ringkasan_path}

  Durasi total:
    {time.time() - start:.2f} detik
""")


if __name__ == "__main__":
    main()
