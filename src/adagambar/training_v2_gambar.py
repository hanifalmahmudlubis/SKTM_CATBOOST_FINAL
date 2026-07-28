"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                            training_final_4skor.py                          ║
║  Training Final CatBoost untuk Rekomendasi Kelayakan SKTM                   ║
║  Versi Baru: 22 kolom → 18 variabel bersih → 4 skor komposit revisi domain → CatBoost     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  ALUR FINAL:                                                                 ║
║  1. Dataset awal: 22 kolom                                                    ║
║     - 21 variabel administrasi                                                ║
║     - 1 target: status kelayakan                                              ║
║                                                                            ║
║  2. Cleaning:                                                                 ║
║     - Hapus duplikasi baris                                                   ║
║     - Hapus gaji                                                              ║
║     - Hapus 2 kolom konstan:                                                  ║
║       a. gaji untuk makan                                                     ║
║       b. anggota keluarga penerima beasiswa                                   ║
║                                                                            ║
║  3. Sisa 18 variabel bersih dikelompokkan menjadi 4 skor komposit:           ║
║     - skor_kondisi_hunian                                                     ║
║     - skor_kemampuan_dasar                                                    ║
║     - skor_aset_kendaraan                                                     ║
║     - skor_pendidikan_pekerjaan                                               ║
║                                                                            ║
║  4. Model CatBoost hanya menerima 4 skor, bukan 18 fitur mentah.             ║
║     Ini menghilangkan double reading.                                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan:                                                                    ║
║      python training_final_4skor.py                                           ║
║                                                                            ║
║  Output:                                                                      ║
║      outputs/training/traininggambar/                                          ║
║      models/catboost_final.cbm                                                ║
║      models/model_metadata.pkl                                                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY DAN KONFIGURASI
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
    roc_curve,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Direktori
# ─────────────────────────────────────────────────────────────────────────────
# Folder khusus untuk output gambar/output training v2.
# Dibuat terpisah agar tidak menimpa output training utama.
OUTPUT_DIR = r"C:\Users\MSIGAMING\Documents\POLMED\SKRIPSI\PROGRAM\SKTM_CATBOOST_FINAL\outputs\training\traininggambar"

# Model dan metadata dari file v2 juga disimpan di dalam folder traininggambar,
# supaya tidak menimpa folder models utama yang dipakai SHAP/robustness/Streamlit.
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset dan target
# ─────────────────────────────────────────────────────────────────────────────
FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
TARGET_COL = "status kelayakan"

LABEL_MAP = {
    "layak": 1,
    "tidak layak": 0,
}
LABEL_INV = {
    1: "Layak",
    0: "Tidak Layak",
}


# ─────────────────────────────────────────────────────────────────────────────
# Struktur kolom awal
# ─────────────────────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────────────────
# Split dan parameter model
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20

# Threshold dipilih dari validation set untuk memaksimalkan F1 kelas Tidak Layak.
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


# ─────────────────────────────────────────────────────────────────────────────
# Warna plot
# ─────────────────────────────────────────────────────────────────────────────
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
# BAGIAN 2 — UTILITAS UMUM
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str, width: int = 92) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 84) -> None:
    print("\n" + "─" * width)
    print(f"  {title}")
    print("─" * width)


def simpan_plot(fig, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return path


def save_simple_table_image(
    df: pd.DataFrame,
    filename: str,
    title: str,
    figsize: Tuple[float, float] = (12, 4),
    font_size: int = 9,
) -> str:
    """
    Menyimpan DataFrame ringkas sebagai gambar tabel.
    Dipakai agar output training lebih lengkap untuk Bab 3/Bab 4.
    """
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


def train_catboost_for_check(
    X_train_local: pd.DataFrame,
    y_train_local: pd.Series,
    X_test_local: pd.DataFrame,
    y_test_local: pd.Series,
    random_state: int,
) -> Dict[str, Any]:
    """
    Training kecil untuk validasi tambahan K-Fold dan Multi-Random-State.
    Logikanya sama dengan training utama: split validasi internal,
    threshold tuning F1 Tidak Layak, lalu evaluasi pada data uji.
    """
    X_tr_local, X_val_local, y_tr_local, y_val_local = train_test_split(
        X_train_local,
        y_train_local,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=random_state,
        stratify=y_train_local,
    )

    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = False

    m = CatBoostClassifier(**params)
    m.fit(
        Pool(X_tr_local, y_tr_local),
        eval_set=Pool(X_val_local, y_val_local),
        plot=False,
    )

    prob_val_local = m.predict_proba(Pool(X_val_local, y_val_local))[:, 1]
    thr_local, best_f1_local, _ = tune_threshold_f1_tidak(y_val_local, prob_val_local)

    prob_train_local = m.predict_proba(Pool(X_train_local, y_train_local))[:, 1]
    prob_test_local = m.predict_proba(Pool(X_test_local, y_test_local))[:, 1]

    pred_train_local = pred_from_threshold(prob_train_local, thr_local)
    pred_test_local = pred_from_threshold(prob_test_local, thr_local)

    train_m_local = hitung_metrik(y_train_local, pred_train_local, prob_train_local)
    test_m_local = hitung_metrik(y_test_local, pred_test_local, prob_test_local)

    return {
        "model": m,
        "threshold": thr_local,
        "best_val_f1_tidak": best_f1_local,
        "train_metrics": train_m_local,
        "test_metrics": test_m_local,
    }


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
    """
    prob_layak = probabilitas kelas Layak (1).
    Jika prob_layak >= threshold -> Layak.
    Jika prob_layak < threshold  -> Tidak Layak.
    """
    return (prob_layak >= threshold).astype(int)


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


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — MAPPING SKOR 18 VARIABEL KE 4 SKOR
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


def map_unit_dinding(row: pd.Series) -> float:
    """
    Fungsi lama untuk unit dinding. Tidak digunakan pada versi final tanpa penggabungan.
    Fungsi ini disimpan hanya untuk kompatibilitas, tetapi tidak dipakai.

    Tujuan:
    kedua variabel tetap dipakai, tetapi tidak membuat dimensi hunian
    terlalu berat pada dinding. Skor dinding dan dinding keseluruhan = rata-rata keduanya.
    """
    skor_jenis = map_dinding(row.get("dinding"))
    skor_keseluruhan = map_dinding_keseluruhan(row.get("dinding keseluruhan"))
    return float(np.mean([skor_jenis, skor_keseluruhan]))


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
    """
    Untuk aset:
    - iya punya aset = lebih mampu = 0
    - tidak punya aset = lebih rentan = 1
    """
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
    # 1. Kemampuan dasar:
    # Mengukur pemenuhan kebutuhan hidup paling dasar:
    # pangan, kesehatan, energi rumah tangga, dan sandang.
    # Catatan: indikator pendidikan anak tidak dimasukkan di sini
    # agar skor kemampuan dasar tidak terlalu dominan.
    "skor_kemampuan_dasar": [
        ("frekuensi makan per hari", map_frekuensi_makan),
        ("mampu beli makan yang bergizi", lambda v: map_tidak_mampu(v, "mampu beli makan yang bergizi")),
        ("mampu berobat", lambda v: map_tidak_mampu(v, "mampu berobat")),
        ("bahan bakar memasak sehari hari", map_bahan_bakar),
        ("mampu beli baju 2x setahun", lambda v: map_tidak_mampu(v, "mampu beli baju 2x setahun")),
    ],

    # 2. Pendidikan dan pekerjaan:
    # Menggambarkan kapasitas pendidikan dan pekerjaan rumah tangga.
    # "mampu menyekolahkan anak" dikembalikan ke skor ini karena secara konsep
    # lebih dekat dengan aspek pendidikan keluarga, bukan kebutuhan dasar umum.
    "skor_pendidikan_pekerjaan": [
        ("pekerjaan", map_pekerjaan),
        ("pendidikan tertinggi", map_pendidikan),
        ("mampu menyekolahkan anak", lambda v: map_tidak_mampu(v, "mampu menyekolahkan anak")),
    ],

    # 3. Aset kendaraan:
    # Mengukur kepemilikan aset bergerak atau aset mobilitas.
    "skor_aset_kendaraan": [
        ("punya mobil", lambda v: map_punya_aset(v, "punya mobil")),
        ("punya motor", lambda v: map_punya_aset(v, "punya motor")),
        ("jumlah kenderaan", map_jumlah_kenderaan),
        ("kegunaan kenderaan", map_kegunaan_kenderaan),
    ],

    # 4. Kondisi hunian:
    # Menilai kualitas tempat tinggal secara fisik dan fasilitas dasar rumah.
    # Konsumsi listrik dipindahkan ke skor kondisi hunian karena lebih dekat
    # sebagai indikator fasilitas/kondisi rumah tangga.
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
    """
    Membentuk 4 skor dari 18 variabel.
    Setiap komponen dalam satu skor diberi bobot sama:
        skor = mean(component_score_0_1) × 100

    Catatan khusus:
    Semua 18 variabel bersih tetap terbaca sebagai komponen skor.
    Variabel "dinding" dan "dinding keseluruhan" TIDAK digabung.
    """
    df = df_input.copy()
    detail_rows = []
    mapping_rows = []

    for score_name, components in SCORE_COMPONENTS.items():
        n_components = len(components)
        bobot = 1 / n_components

        for comp_name, _ in components:
            if isinstance(comp_name, (tuple, list)):
                component_label = " + ".join(comp_name)
                source_columns = ", ".join(comp_name)
            else:
                component_label = comp_name
                source_columns = comp_name

            mapping_rows.append({
                "score_feature": score_name,
                "component": component_label,
                "source_columns": source_columns,
                "component_weight": bobot,
                "n_components": n_components,
                "direction": "0 = lebih mampu/lebih baik, 1 = lebih rentan/lebih buruk",
            })

        score_values = []

        for row_pos, (idx, row) in enumerate(df.iterrows()):
            component_scores = []

            for comp_name, func in components:
                if isinstance(comp_name, (tuple, list)):
                    component_label = " + ".join(comp_name)
                    source_columns = ", ".join(comp_name)
                    input_value = {c: row.get(c) for c in comp_name}
                    comp_score = float(func(row))
                else:
                    component_label = comp_name
                    source_columns = comp_name
                    input_value = row.get(comp_name)
                    comp_score = float(func(input_value))

                component_scores.append(comp_score)

                detail_rows.append({
                    "row_index": idx,
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "component": component_label,
                    "source_columns": source_columns,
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
# BAGIAN 4 — LOAD DATASET DAN CLEANING
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 1 — LOAD DATASET DAN VALIDASI STRUKTUR")

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {FILE_PATH}\n"
        f"Letakkan file Excel di folder yang sama dengan script ini."
    )

df = pd.read_excel(FILE_PATH)
n_rows_awal = len(df)
n_cols_awal = df.shape[1]

cek_kolom_wajib(df)

print(f"\n  Dataset berhasil dibaca: {FILE_PATH}")
print(f"  Ukuran awal             : {df.shape[0]} baris × {df.shape[1]} kolom")
print(f"  Ekspektasi struktur     : 22 kolom = 21 variabel + 1 target")

if df.shape[1] != 22:
    print(f"  [PERINGATAN] Jumlah kolom aktual {df.shape[1]}, bukan 22.")
    print("  Script tetap jalan selama semua kolom wajib tersedia.")

print("\n  Daftar kolom awal:")
for i, col in enumerate(df.columns, 1):
    print(f"    {i:>2}. {col}")

# Normalisasi teks
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(normalisasi_teks)

print("\n  ✔ Nilai teks dinormalisasi: strip + lowercase.")


# Audit nilai kategori aktual pada dataset.
# Tujuannya memastikan mapping skor hanya mengikuti kategori yang memang ada di data,
# bukan kategori tambahan yang tidak ada pada dataset.
KATEGORI_AUDIT_COLS = [
    "pekerjaan",
    "tempat tinggal",
    "atap",
    "dinding",
    "dinding keseluruhan",
    "lantai",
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
    TARGET_COL,
]

kategori_rows = []
for col in KATEGORI_AUDIT_COLS:
    if col in df.columns:
        for value, count in df[col].value_counts(dropna=False).items():
            kategori_rows.append({
                "kolom": col,
                "nilai": value,
                "jumlah": int(count),
            })

kategori_df = pd.DataFrame(kategori_rows)
kategori_df.to_csv(os.path.join(OUTPUT_DIR, "00_audit_kategori_aktual_dataset.csv"), index=False)
print("  [AUDIT] outputs/training/00_audit_kategori_aktual_dataset.csv")


sep("BAGIAN 2 — AUDIT CLEANING DATA")

# Missing value
missing_df = (
    df.isna().sum()
    .reset_index()
    .rename(columns={"index": "kolom", 0: "jumlah_missing"})
)
missing_df["persentase_missing"] = (missing_df["jumlah_missing"] / len(df) * 100).round(4)
missing_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

missing_total = int(missing_df["jumlah_missing"].sum())
print(f"\n  Missing value total : {missing_total}")

# Duplikasi
duplicate_mask = df.duplicated()
duplicate_count = int(duplicate_mask.sum())
duplicate_rows = df[duplicate_mask].copy()
duplicate_rows.to_csv(os.path.join(OUTPUT_DIR, "02_data_duplikat_dihapus.csv"), index=False)

print(f"  Baris duplikat      : {duplicate_count}")

# Hapus duplikasi
if duplicate_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)

n_rows_after_dup = len(df)

# Cek kolom konstan
constant_rows = []
for col in RAW_21_FEATURES:
    nunique = df[col].nunique(dropna=False)
    if nunique <= 1:
        constant_rows.append({
            "kolom": col,
            "jumlah_nilai_unik": nunique,
            "nilai_unik": ", ".join(map(str, df[col].dropna().unique().tolist())),
            "status": "konstan",
        })

constant_df = pd.DataFrame(constant_rows)
constant_df.to_csv(os.path.join(OUTPUT_DIR, "03_kolom_konstan.csv"), index=False)

print(f"  Kolom konstan       : {[r['kolom'] for r in constant_rows]}")


sep("BAGIAN 3 — HAPUS KOLOM SESUAI DESAIN FINAL")

print("\n  Alur kolom:")
print("    Awal     : 21 variabel + 1 target")
print("    Hapus    : gaji")
print("    Hapus    : gaji untuk makan")
print("    Hapus    : anggota keluarga penerima beasiswa")
print("    Sisa     : 18 variabel bersih + 1 target")
print("    Model    : 4 skor komposit")

for col in REMOVED_LEAKAGE_COLS:
    print(f"\n  Hapus leakage/proxy ekonomi kuat: {col}")
    df.drop(columns=[col], inplace=True)

for col in REMOVED_CONSTANT_COLS:
    print(f"  Hapus kolom konstan/tidak informatif: {col}")
    df.drop(columns=[col], inplace=True)

remaining_expected = RAW_18_FEATURES + [TARGET_COL]
missing_after_drop = [c for c in remaining_expected if c not in df.columns]
if missing_after_drop:
    raise RuntimeError("Kolom final hilang setelah cleaning: " + str(missing_after_drop))

print(f"\n  Ukuran setelah cleaning: {df.shape[0]} baris × {df.shape[1]} kolom")
print(f"  Fitur bersih           : {len(RAW_18_FEATURES)} variabel")
print(f"  Target                 : {TARGET_COL}")

# Simpan dataset 18 variabel bersih
df[RAW_18_FEATURES + [TARGET_COL]].to_csv(
    os.path.join(OUTPUT_DIR, "04_dataset_18_variabel_bersih.csv"),
    index=False,
)

cleaning_summary = pd.DataFrame([{
    "n_rows_awal": n_rows_awal,
    "n_cols_awal": n_cols_awal,
    "duplicate_count_removed": duplicate_count,
    "n_rows_after_duplicate_removal": n_rows_after_dup,
    "removed_leakage_cols": ", ".join(REMOVED_LEAKAGE_COLS),
    "removed_constant_cols": ", ".join(REMOVED_CONSTANT_COLS),
    "n_raw_features_after_cleaning": len(RAW_18_FEATURES),
    "n_score_features_for_model": len(SCORE_FEATURES),
    "target_col": TARGET_COL,
}])
cleaning_summary.to_csv(os.path.join(OUTPUT_DIR, "00_cleaning_summary.csv"), index=False)

# Visualisasi ringkasan pembersihan data
cleaning_plot_df = pd.DataFrame([
    ["Data awal", f"{n_rows_awal} baris", f"{n_cols_awal} kolom"],
    ["Duplikasi dihapus", f"{duplicate_count} baris", "-"],
    ["Data setelah duplikasi", f"{n_rows_after_dup} baris", "-"],
    ["Kolom leakage dibuang", ", ".join(REMOVED_LEAKAGE_COLS), f"{len(REMOVED_LEAKAGE_COLS)} kolom"],
    ["Kolom konstan dibuang", ", ".join(REMOVED_CONSTANT_COLS), f"{len(REMOVED_CONSTANT_COLS)} kolom"],
    ["Data siap feature engineering", f"{df.shape[0]} baris", f"{len(RAW_18_FEATURES)} variabel + target"],
], columns=["Tahap", "Jumlah/Isi", "Keterangan"])
save_simple_table_image(
    cleaning_plot_df,
    "02_ringkasan_pembersihan_data.png",
    "Ringkasan Pembersihan Data",
    figsize=(13, 4.8),
    font_size=8,
)

# Visualisasi ringkasan seleksi variabel
seleksi_plot_df = pd.DataFrame([
    ["Variabel awal", "21 variabel administrasi", "Sebelum seleksi"],
    ["Dihapus: gaji", "1 variabel", "Leakage/proxy ekonomi kuat"],
    ["Dihapus: gaji untuk makan", "1 variabel", "Kolom konstan/tidak informatif"],
    ["Dihapus: anggota keluarga penerima beasiswa", "1 variabel", "Kolom konstan/tidak informatif"],
    ["Variabel bersih", "18 variabel", "Dikelompokkan menjadi 4 skor"],
    ["Fitur model", "4 skor komposit", "Input akhir CatBoost"],
], columns=["Bagian", "Jumlah", "Alasan"])
save_simple_table_image(
    seleksi_plot_df,
    "03_ringkasan_seleksi_variabel.png",
    "Ringkasan Seleksi Variabel",
    figsize=(13, 4.6),
    font_size=8,
)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — FEATURE ENGINEERING 18 VARIABEL → 4 SKOR
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 4 — FEATURE ENGINEERING: 18 VARIABEL MENJADI 4 SKOR")

df_skor, detail_skor_df, mapping_skor_df = buat_4_skor(df)

pastikan_tanpa_skor_total(list(df_skor.columns))
pastikan_tanpa_skor_total(SCORE_FEATURES)

detail_skor_df.to_csv(os.path.join(OUTPUT_DIR, "05_detail_perhitungan_4_skor.csv"), index=False)
mapping_skor_df.to_csv(os.path.join(OUTPUT_DIR, "06_mapping_komponen_4_skor.csv"), index=False)

unknown_df = pd.DataFrame(UNKNOWN_SCORE_VALUES).drop_duplicates()
unknown_df.to_csv(os.path.join(OUTPUT_DIR, "07_unknown_values_mapping_skor.csv"), index=False)

print("\n  Komponen 4 skor:")
for score_name, components in SCORE_COMPONENTS.items():
    print(f"\n  {score_name}:")
    for comp_name, _ in components:
        print(f"    - {comp_name}")
    print(f"    Bobot tiap komponen: {1/len(components):.4f}")

print("\n  Ringkasan nilai 4 skor:")
print(df_skor[SCORE_FEATURES].describe().round(4).to_string())

if not unknown_df.empty:
    print("\n  [PERINGATAN] Ada nilai kategori yang tidak masuk mapping.")
    print("  Cek file: 07_unknown_values_mapping_skor.csv")
else:
    print("\n  ✔ Semua nilai kategori terbaca oleh mapping skor.")

# Simpan statistik dan dataset 4 skor
df_skor[SCORE_FEATURES].describe().round(4).to_csv(
    os.path.join(OUTPUT_DIR, "08_statistik_4_skor.csv")
)
df_skor[SCORE_FEATURES + [TARGET_COL]].to_csv(
    os.path.join(OUTPUT_DIR, "09_dataset_final_4_skor.csv"),
    index=False,
)

# Visualisasi mapping 18 variabel menjadi 4 skor komposit
mapping_visual_df = mapping_skor_df[["score_feature", "component", "component_weight"]].copy()
mapping_visual_df["component_weight"] = mapping_visual_df["component_weight"].map(lambda x: f"{x:.4f}")
save_simple_table_image(
    mapping_visual_df,
    "04_mapping_18_variabel_ke_4_skor.png",
    "Mapping 18 Variabel Bersih ke 4 Skor Komposit",
    figsize=(13, 9.5),
    font_size=7,
)

# Visualisasi distribusi skor
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()
for ax, col in zip(axes, SCORE_FEATURES):
    ax.hist(df_skor[col], bins=15, color=WARNA["primer"], edgecolor="white", alpha=0.85)
    ax.set_title(f"Distribusi {col}", fontweight="bold")
    ax.set_xlabel("Skor 0–100")
    ax.set_ylabel("Frekuensi")
fig.suptitle("Distribusi 4 Skor Komposit Final", fontsize=13, fontweight="bold")
fig.tight_layout()
simpan_plot(fig, "05_distribusi_4_skor.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — TARGET DAN SPLIT DATA
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 5 — TARGET DAN SPLIT DATA")

df_skor["target"] = df_skor[TARGET_COL].map(LABEL_MAP)

if df_skor["target"].isna().any():
    bad_values = df_skor.loc[df_skor["target"].isna(), TARGET_COL].unique().tolist()
    raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad_values))

X = df_skor[SCORE_FEATURES].copy()
y = df_skor["target"].copy()

feature_cols = SCORE_FEATURES.copy()
cat_features = []
num_features = SCORE_FEATURES.copy()

n_total = len(df_skor)
n_layak = int((y == 1).sum())
n_tidak = int((y == 0).sum())

print(f"\n  Total data final      : {n_total}")
print(f"  Layak (1)             : {n_layak} ({n_layak/n_total*100:.2f}%)")
print(f"  Tidak Layak (0)       : {n_tidak} ({n_tidak/n_total*100:.2f}%)")
print(f"  Fitur model           : {feature_cols}")
print(f"  Fitur kategorikal     : tidak ada, semua skor numerik")

# Visualisasi target
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
target_counts = pd.Series({
    "Layak": n_layak,
    "Tidak Layak": n_tidak,
})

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
simpan_plot(fig, "01_distribusi_target.png")

# Visualisasi rata-rata 4 skor komposit per kelas target
mean_scores_by_target = (
    df_skor.assign(label_target=df_skor["target"].map(LABEL_INV))
    .groupby("label_target")[SCORE_FEATURES]
    .mean()
    .T
)
mean_scores_by_target.to_csv(os.path.join(OUTPUT_DIR, "10_rata_rata_4_skor_per_target.csv"))

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(SCORE_FEATURES))
width = 0.35
labels_short = [c.replace("skor_", "").replace("_", "\n") for c in SCORE_FEATURES]
layak_vals = mean_scores_by_target.get("Layak", pd.Series([0] * len(SCORE_FEATURES), index=SCORE_FEATURES)).values
tidak_vals = mean_scores_by_target.get("Tidak Layak", pd.Series([0] * len(SCORE_FEATURES), index=SCORE_FEATURES)).values
ax.bar(x - width/2, layak_vals, width, label="Layak", color=WARNA["layak"], edgecolor="white")
ax.bar(x + width/2, tidak_vals, width, label="Tidak Layak", color=WARNA["tidak"], edgecolor="white")
ax.set_title("Rata-rata 4 Skor Komposit per Kelas Target", fontweight="bold")
ax.set_ylabel("Rata-rata Skor 0–100")
ax.set_xticks(x)
ax.set_xticklabels(labels_short)
ax.set_ylim(0, max(float(np.nanmax(layak_vals)), float(np.nanmax(tidak_vals)), 1) * 1.25)
ax.legend()
for i, (lv, tv) in enumerate(zip(layak_vals, tidak_vals)):
    ax.text(i - width/2, lv + 1, f"{lv:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax.text(i + width/2, tv + 1, f"{tv:.1f}", ha="center", fontsize=8, fontweight="bold")
fig.tight_layout()
simpan_plot(fig, "06_rata_rata_4_skor_per_target.png")

# Split train-test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Split validasi internal
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train,
    y_train,
    test_size=VAL_SIZE_FROM_TRAIN,
    random_state=RANDOM_STATE,
    stratify=y_train,
)

print(f"\n  Split data:")
print(f"    Train full         : {len(X_train)}")
print(f"    Train internal     : {len(X_tr)}")
print(f"    Validasi internal  : {len(X_val)}")
print(f"    Test hold-out      : {len(X_test)}")

split_info = pd.DataFrame([
    {
        "split": "total",
        "n_data": len(y),
        "n_layak": int((y == 1).sum()),
        "n_tidak": int((y == 0).sum()),
        "pct_layak": round((y == 1).mean() * 100, 4),
        "pct_tidak": round((y == 0).mean() * 100, 4),
    },
    {
        "split": "train_full",
        "n_data": len(y_train),
        "n_layak": int((y_train == 1).sum()),
        "n_tidak": int((y_train == 0).sum()),
        "pct_layak": round((y_train == 1).mean() * 100, 4),
        "pct_tidak": round((y_train == 0).mean() * 100, 4),
    },
    {
        "split": "train_internal",
        "n_data": len(y_tr),
        "n_layak": int((y_tr == 1).sum()),
        "n_tidak": int((y_tr == 0).sum()),
        "pct_layak": round((y_tr == 1).mean() * 100, 4),
        "pct_tidak": round((y_tr == 0).mean() * 100, 4),
    },
    {
        "split": "validasi_internal",
        "n_data": len(y_val),
        "n_layak": int((y_val == 1).sum()),
        "n_tidak": int((y_val == 0).sum()),
        "pct_layak": round((y_val == 1).mean() * 100, 4),
        "pct_tidak": round((y_val == 0).mean() * 100, 4),
    },
    {
        "split": "test_holdout",
        "n_data": len(y_test),
        "n_layak": int((y_test == 1).sum()),
        "n_tidak": int((y_test == 0).sum()),
        "pct_layak": round((y_test == 1).mean() * 100, 4),
        "pct_tidak": round((y_test == 0).mean() * 100, 4),
    },
])
split_info.to_csv(os.path.join(OUTPUT_DIR, "10_info_split_data.csv"), index=False)

# Visualisasi pembagian data train-test-validasi
split_plot = split_info[split_info["split"].isin(["train_internal", "validasi_internal", "test_holdout"])].copy()
split_plot["label"] = split_plot["split"].map({
    "train_internal": "Train Internal",
    "validasi_internal": "Validasi Internal",
    "test_holdout": "Test Hold-out",
})
fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.bar(
    split_plot["label"],
    split_plot["n_data"],
    color=[WARNA["primer"], WARNA["oranye"], WARNA["sekunder"]],
    edgecolor="white",
)
ax.set_title("Pembagian Data Train, Validasi, dan Test", fontweight="bold")
ax.set_ylabel("Jumlah Data")
for bar, (_, row) in zip(bars, split_plot.iterrows()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(split_plot["n_data"]) * 0.02,
        f"{int(row['n_data'])}\nLayak {int(row['n_layak'])} | Tidak {int(row['n_tidak'])}",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
    )
fig.tight_layout()
simpan_plot(fig, "07_pembagian_data_train_test_validasi.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — TRAINING CATBOOST
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 6 — TRAINING CATBOOST DENGAN 4 SKOR")

pool_train = Pool(X_tr, y_tr)
pool_val = Pool(X_val, y_val)
pool_test = Pool(X_test, y_test)

print("\n  Parameter CatBoost:")
for k, v in CB_PARAMS.items():
    print(f"    {k:<24}: {v}")

params_visual_df = pd.DataFrame([
    {"Parameter": k, "Nilai": str(v)} for k, v in CB_PARAMS.items()
])
save_simple_table_image(
    params_visual_df,
    "08_parameter_catboost_training.png",
    "Parameter Training CatBoost",
    figsize=(9, 5.2),
    font_size=8,
)

start_time = time.time()

model = CatBoostClassifier(**CB_PARAMS)
model.fit(
    pool_train,
    eval_set=pool_val,
    plot=False,
)

training_time = time.time() - start_time
best_iteration = model.get_best_iteration()
best_score = model.get_best_score()

try:
    best_val_f1 = best_score["validation"]["F1"]
except Exception:
    best_val_f1 = np.nan

print(f"\n  Training selesai.")
print(f"  Durasi training     : {training_time:.2f} detik")
print(f"  Best iteration      : {best_iteration}")
print(f"  Best validation F1  : {best_val_f1:.4f}")

training_summary_visual_df = pd.DataFrame([
    ["Jumlah data training internal", len(X_tr)],
    ["Jumlah data validasi internal", len(X_val)],
    ["Jumlah fitur input model", len(SCORE_FEATURES)],
    ["Fitur input model", ", ".join(SCORE_FEATURES)],
    ["Best iteration", best_iteration],
    ["Best validation F1 CatBoost", f"{best_val_f1:.4f}" if not pd.isna(best_val_f1) else "-"],
    ["Durasi training", f"{training_time:.2f} detik"],
], columns=["Komponen", "Nilai"])
save_simple_table_image(
    training_summary_visual_df,
    "09_ringkasan_training_catboost.png",
    "Ringkasan Pelatihan CatBoost",
    figsize=(12, 4.8),
    font_size=8,
)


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
        ax.set_title("Kurva Training CatBoost — 4 Skor Komposit", fontweight="bold")
        ax.set_xlabel("Iterasi")
        ax.set_ylabel("F1")
        ax.legend()
        fig.tight_layout()
        simpan_plot(fig, "10_kurva_training_f1.png")
except Exception as e:
    print(f"  [INFO] Kurva training dilewati: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — THRESHOLD TUNING DAN EVALUASI AWAL HOLD-OUT
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 7 — THRESHOLD TUNING DAN EVALUASI AWAL")

prob_val = model.predict_proba(pool_val)[:, 1]
best_threshold, best_val_f1_tidak, threshold_df = tune_threshold_f1_tidak(y_val, prob_val)
threshold_df.to_csv(os.path.join(OUTPUT_DIR, "11_threshold_tuning_validasi.csv"), index=False)

# Catatan: grafik threshold tuning disiapkan di file evaluasi, bukan di file training.

print(f"\n  Threshold default       : 0.50")
print(f"  Threshold terbaik       : {best_threshold:.2f}")
print(f"  Best validation F1 Tidak: {best_val_f1_tidak:.4f}")

prob_train = model.predict_proba(Pool(X_train, y_train))[:, 1]
prob_test = model.predict_proba(pool_test)[:, 1]

pred_train_default = pred_from_threshold(prob_train, 0.50)
pred_test_default = pred_from_threshold(prob_test, 0.50)

pred_train_tuned = pred_from_threshold(prob_train, best_threshold)
pred_test_tuned = pred_from_threshold(prob_test, best_threshold)

train_metrics_default = hitung_metrik(y_train, pred_train_default, prob_train)
test_metrics_default = hitung_metrik(y_test, pred_test_default, prob_test)
train_metrics_tuned = hitung_metrik(y_train, pred_train_tuned, prob_train)
test_metrics_tuned = hitung_metrik(y_test, pred_test_tuned, prob_test)

cm = confusion_matrix(y_test, pred_test_tuned, labels=[0, 1])
tn0, fp0, fn1, tp1 = [int(v) for v in cm.ravel()]
# labels=[0,1]:
# [[true tidak layak pred tidak layak, true tidak layak pred layak],
#  [true layak pred tidak layak,       true layak pred layak]]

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
metrics_df.to_csv(os.path.join(OUTPUT_DIR, "12_metrik_awal_holdout.csv"), index=False)

print("\n  Metrik TEST tuned:")
for k, v in test_metrics_tuned.items():
    print(f"    {k:<18}: {v:.4f}")

print("\n  Confusion Matrix TEST tuned [labels: Tidak Layak=0, Layak=1]:")
print(f"    Benar Tidak Layak     : {tn0}")
print(f"    Tidak Layak -> Layak  : {fp0}")
print(f"    Layak -> Tidak Layak  : {fn1}")
print(f"    Benar Layak           : {tp1}")

report_text = classification_report(
    y_test,
    pred_test_tuned,
    target_names=["Tidak Layak", "Layak"],
    digits=4,
    zero_division=0,
)
with open(os.path.join(OUTPUT_DIR, "13_classification_report_test.txt"), "w", encoding="utf-8") as f:
    f.write(report_text)

# Catatan: gambar confusion matrix dan ROC curve disiapkan di file evaluasi, bukan di file training.

# Feature importance
fi = model.get_feature_importance(Pool(X_train, y_train), type="PredictionValuesChange")
fi_df = pd.DataFrame({
    "feature": SCORE_FEATURES,
    "importance": fi,
}).sort_values("importance", ascending=False).reset_index(drop=True)
fi_total = fi_df["importance"].sum()
fi_df["importance_pct"] = fi_df["importance"] / fi_total * 100 if fi_total > 0 else 0
fi_df["rank"] = np.arange(1, len(fi_df) + 1)
fi_df.to_csv(os.path.join(OUTPUT_DIR, "14_feature_importance_4_skor.csv"), index=False)

fig, ax = plt.subplots(figsize=(10, 5))
temp = fi_df.sort_values("importance")
ax.barh(temp["feature"], temp["importance"], color=WARNA["primer"], edgecolor="white")
ax.set_title("Feature Importance — Model 4 Skor Final", fontweight="bold")
ax.set_xlabel("Importance")
max_imp = max(temp["importance"].max(), 1e-6)
for i, v in enumerate(temp["importance"]):
    ax.text(v + max_imp * 0.015, i, f"{v:.3f}", va="center", fontweight="bold")
fig.tight_layout()
simpan_plot(fig, "11_feature_importance_4_skor_training.png")



# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — SIMPAN MODEL, METADATA, DAN RINGKASAN
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 8 — SIMPAN MODEL DAN METADATA")

model_path = os.path.join(OUTPUT_DIR, "catboost_model_4skor.cbm")
final_model_path = os.path.join(MODEL_DIR, "catboost_final.cbm")

model.save_model(model_path)
model.save_model(final_model_path)

print(f"\n  [MODEL] Arsip training : {model_path}")
print(f"  [MODEL] Model final    : {final_model_path}")

fitur_final_df = pd.DataFrame({
    "urutan": range(1, len(SCORE_FEATURES) + 1),
    "fitur": SCORE_FEATURES,
    "tipe": "numerik_skor",
    "asal": "18 variabel bersih yang diringkas menjadi 4 skor",
})
fitur_final_df.to_csv(os.path.join(OUTPUT_DIR, "15_fitur_final_4_skor.csv"), index=False)

# Metadata dibuat cukup lengkap agar app.py, evaluasi, SHAP, robustness, dan ablation
# nanti bisa membaca pipeline yang sama.
meta = {
    "model_variant": "CatBoost Final 4 Skor Mapping Ketat Mengikuti Dataset",
    "dataset_file": FILE_PATH,
    "target_col": TARGET_COL,
    "label_map": LABEL_MAP,
    "label_inv": LABEL_INV,

    "raw_21_features": RAW_21_FEATURES,
    "removed_leakage_cols": REMOVED_LEAKAGE_COLS,
    "removed_constant_cols": REMOVED_CONSTANT_COLS,
    "raw_18_features": RAW_18_FEATURES,

    "feature_cols": SCORE_FEATURES,
    "score_features": SCORE_FEATURES,
    "cat_features": cat_features,
    "num_features": num_features,
    "forbidden_features": FORBIDDEN_FEATURES,

    "score_components": {
        k: [(" + ".join(x[0]) if isinstance(x[0], (tuple, list)) else x[0]) for x in v]
        for k, v in SCORE_COMPONENTS.items()
    },
    "score_mapping_note": "Setiap komponen dinormalisasi 0-1, lalu dirata-ratakan dan dikali 100. Skor tinggi = lebih rentan = lebih layak SKTM.",
    "score_component_mapping_csv": os.path.join(OUTPUT_DIR, "06_mapping_komponen_4_skor.csv"),

    "cleaning": {
        "n_rows_awal": n_rows_awal,
        "n_cols_awal": n_cols_awal,
        "duplicate_count_removed": duplicate_count,
        "n_rows_after_duplicate_removal": n_rows_after_dup,
        "n_rows_final": n_total,
        "n_raw_features_after_cleaning": len(RAW_18_FEATURES),
        "n_model_features": len(SCORE_FEATURES),
    },

    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "val_size_from_train": VAL_SIZE_FROM_TRAIN,
    "cb_params": CB_PARAMS,

    "best_iteration": best_iteration,
    "best_validation_f1_catboost": round(float(best_val_f1), 6) if not pd.isna(best_val_f1) else None,
    "selected_threshold": best_threshold,
    "best_validation_f1_tidak_threshold": best_val_f1_tidak,
    "training_time_sec": round(training_time, 4),

    "n_total": n_total,
    "n_layak": n_layak,
    "n_tidak": n_tidak,

    "test_metrics_tuned": test_metrics_tuned,
    "train_metrics_tuned": train_metrics_tuned,
    "test_confusion_matrix_labels_0_1": cm.tolist(),

    # Split untuk file evaluasi_validasi_model.py, robustness, SHAP, dan ablation.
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

    # Simpan juga dataset bersih agar app/evaluasi bisa memeriksa ulang bila perlu.
    "df_18_bersih": df[RAW_18_FEATURES + [TARGET_COL]].copy(),
    "df_4skor": df_skor[SCORE_FEATURES + [TARGET_COL, "target"]].copy(),
}

meta_path = os.path.join(OUTPUT_DIR, "pipeline_meta.pkl")
final_meta_path = os.path.join(MODEL_DIR, "model_metadata.pkl")

joblib.dump(meta, meta_path)
joblib.dump(meta, final_meta_path)

print(f"  [META] Arsip metadata : {meta_path}")
print(f"  [META] Metadata final : {final_meta_path}")

# Simpan metadata ringan JSON tanpa dataframe besar
meta_json = {
    k: v for k, v in meta.items()
    if k not in [
        "X", "y", "X_train", "y_train", "X_tr", "y_tr", "X_val", "y_val",
        "X_test", "y_test", "df_18_bersih", "df_4skor"
    ]
}
with open(os.path.join(OUTPUT_DIR, "16_metadata_ringkas.json"), "w", encoding="utf-8") as f:
    json.dump(meta_json, f, ensure_ascii=False, indent=4, default=str)


# Ringkasan akhir
summary_lines = []
summary_lines.append("RINGKASAN TRAINING FINAL 4 SKOR")
summary_lines.append("=" * 92)
summary_lines.append("")
summary_lines.append("A. ALUR DATA")
summary_lines.append("-" * 92)
summary_lines.append(f"Dataset awal                    : {n_rows_awal} baris × {n_cols_awal} kolom")
summary_lines.append("Struktur awal                   : 21 variabel + 1 target")
summary_lines.append(f"Duplikasi dihapus               : {duplicate_count} baris")
summary_lines.append(f"Data setelah hapus duplikasi    : {n_rows_after_dup} baris")
summary_lines.append(f"Kolom leakage dibuang           : {', '.join(REMOVED_LEAKAGE_COLS)}")
summary_lines.append(f"Kolom konstan dibuang           : {', '.join(REMOVED_CONSTANT_COLS)}")
summary_lines.append("Sisa variabel bersih            : 18 variabel")
summary_lines.append("Fitur model final               : 4 skor komposit")
summary_lines.append("")
summary_lines.append("B. 18 VARIABEL BERSIH")
summary_lines.append("-" * 92)
for col in RAW_18_FEATURES:
    summary_lines.append(f"- {col}")
summary_lines.append("")
summary_lines.append("C. 4 SKOR KOMPOSIT")
summary_lines.append("-" * 92)
for score_name, components in SCORE_COMPONENTS.items():
    comp_names = [x[0] for x in components]
    summary_lines.append(f"{score_name}: {', '.join(comp_names)}")
summary_lines.append("")
summary_lines.append("D. HASIL TRAINING AWAL")
summary_lines.append("-" * 92)
summary_lines.append(f"Total data final                : {n_total}")
summary_lines.append(f"Layak                           : {n_layak} ({n_layak/n_total*100:.2f}%)")
summary_lines.append(f"Tidak Layak                     : {n_tidak} ({n_tidak/n_total*100:.2f}%)")
summary_lines.append(f"Train full                      : {len(X_train)}")
summary_lines.append(f"Validasi internal               : {len(X_val)}")
summary_lines.append(f"Test hold-out                   : {len(X_test)}")
summary_lines.append(f"Best iteration                  : {best_iteration}")
summary_lines.append(f"Selected threshold              : {best_threshold:.2f}")
summary_lines.append(f"Best validation F1 Tidak        : {best_val_f1_tidak:.4f}")
summary_lines.append("")
summary_lines.append("E. METRIK TEST SET TUNED")
summary_lines.append("-" * 92)
for k, v in test_metrics_tuned.items():
    summary_lines.append(f"{k:<28}: {v:.4f}")
summary_lines.append("")
summary_lines.append("F. FEATURE IMPORTANCE")
summary_lines.append("-" * 92)
for _, row in fi_df.iterrows():
    summary_lines.append(
        f"{int(row['rank'])}. {row['feature']:<32} "
        f"importance={row['importance']:.4f} | pct={row['importance_pct']:.2f}%"
    )
summary_lines.append("")
summary_lines.append("G. FILE OUTPUT UTAMA")
summary_lines.append("-" * 92)
summary_lines.append(f"- Folder output utama: {OUTPUT_DIR}")
summary_lines.append(f"- Model v2 gambar: {os.path.join(MODEL_DIR, 'catboost_final.cbm')}")
summary_lines.append(f"- Metadata v2 gambar: {os.path.join(MODEL_DIR, 'model_metadata.pkl')}")
summary_lines.append(f"- Pipeline metadata: {os.path.join(OUTPUT_DIR, 'pipeline_meta.pkl')}")
summary_lines.append(f"- Ringkasan cleaning: {os.path.join(OUTPUT_DIR, '00_cleaning_summary.csv')}")
summary_lines.append(f"- Dataset 18 variabel: {os.path.join(OUTPUT_DIR, '04_dataset_18_variabel_bersih.csv')}")
summary_lines.append(f"- Mapping 4 skor: {os.path.join(OUTPUT_DIR, '06_mapping_komponen_4_skor.csv')}")
summary_lines.append(f"- Dataset final 4 skor: {os.path.join(OUTPUT_DIR, '09_dataset_final_4_skor.csv')}")
summary_lines.append(f"- Metrik awal hold-out: {os.path.join(OUTPUT_DIR, '12_metrik_awal_holdout.csv')}")
summary_lines.append(f"- Classification report: {os.path.join(OUTPUT_DIR, '13_classification_report_test.txt')}")
summary_lines.append("- outputs/training/14_feature_importance_4_skor.csv")
summary_lines.append("")
summary_lines.append("H. OUTPUT VISUAL TAMBAHAN")
summary_lines.append("-" * 92)
summary_lines.append("- 01_distribusi_target.png")
summary_lines.append("- 02_ringkasan_pembersihan_data.png")
summary_lines.append("- 03_ringkasan_seleksi_variabel.png")
summary_lines.append("- 04_mapping_18_variabel_ke_4_skor.png")
summary_lines.append("- 05_distribusi_4_skor.png")
summary_lines.append("- 07_pembagian_data_train_test_validasi.png")
summary_lines.append("- 06_rata_rata_4_skor_per_target.png")
summary_lines.append("- 08_parameter_catboost_training.png")
summary_lines.append("- 09_ringkasan_training_catboost.png")
summary_lines.append("- 10_kurva_training_f1.png")
summary_lines.append("- 11_feature_importance_4_skor_training.png")
summary_lines.append("")
summary_lines.append("I. CATATAN METODOLOGIS")
summary_lines.append("-" * 92)
summary_lines.append("Mapping kategori dibuat mengikuti nilai aktual pada dataset.")
summary_lines.append("Tidak ada kategori tambahan yang tidak terdapat pada dataset.")
summary_lines.append("Revisi struktur skor untuk menjaga keseimbangan makna antar skor:")
summary_lines.append("- mampu menyekolahkan anak ditempatkan pada skor_pendidikan_pekerjaan.")
summary_lines.append("- skor_kemampuan_dasar tetap berisi kebutuhan dasar: makan, gizi, berobat, bahan bakar, dan baju.")
summary_lines.append("Model final tidak menggunakan 18 variabel mentah secara langsung.")
summary_lines.append("Model final hanya menggunakan 4 skor komposit.")
summary_lines.append("Dengan demikian, tidak terjadi double reading antara fitur mentah dan skor.")
summary_lines.append("Gaji tetap dibuang karena berisiko leakage/proxy target ekonomi.")
summary_lines.append("Atap dan mampu beli baju 2x setahun masuk kembali sebagai komponen skor,")
summary_lines.append("bukan sebagai fitur mentah langsung.")

summary_text = "\n".join(summary_lines)
with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_TRAINING_FINAL_4SKOR.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)

print("\n" + summary_text)

sep("SELESAI")
print(f"  Model final        : {final_model_path}")
print(f"  Metadata final     : {final_meta_path}")
print(f"  Output training    : {OUTPUT_DIR}")
print("\n  Langkah berikutnya:")
print("  1. Jalankan evaluasi_validasi_model.py untuk gambar evaluasi: threshold, confusion matrix, ROC, classification report")
print("  2. Jalankan pengujian_robustness_model.py untuk gambar robustness")
print("  3. Jalankan interpretasi_shap.py untuk gambar SHAP")
print("  4. Jalankan app.py Streamlit untuk screenshot sistem")
