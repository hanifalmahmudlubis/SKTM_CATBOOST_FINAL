"""
pengujian_robustness_model.py
==============================
Validasi Reliabilitas dan Kestabilan Model — CatBoost SKTM Final 4 Skor
=======================================================================

Versi ini sudah disesuaikan dengan pipeline final terbaru:

    22 kolom awal
    = 21 variabel administrasi + 1 target

    Cleaning:
        1. Hapus duplikasi
        2. Hapus gaji
        3. Hapus gaji untuk makan
        4. Hapus anggota keluarga penerima beasiswa

    Sisa:
        18 variabel bersih

    Feature engineering:
        18 variabel bersih → 4 skor komposit

    Input model:
        Hanya 4 skor komposit.
        Tidak ada 18 fitur mentah langsung.
        Tidak ada 16+4.
        Tidak ada skor total.
        Tidak ada double reading.

Urutan fitur WAJIB mengikuti training.py final:
    1. skor_kondisi_hunian
    2. skor_kemampuan_dasar
    3. skor_aset_kendaraan
    4. skor_pendidikan_pekerjaan

Pembagian skor final mengikuti training terbaru:
    skor_kondisi_hunian:
        tempat tinggal, atap, dinding, dinding keseluruhan, lantai, konsumsi listrik,
        konsumsi listrik

    skor_kemampuan_dasar:
        frekuensi makan per hari, mampu beli makan yang bergizi,
        mampu berobat, bahan bakar memasak sehari hari,
        mampu beli baju 2x setahun

    skor_aset_kendaraan:
        punya mobil, punya motor, jumlah kenderaan, kegunaan kenderaan

    skor_pendidikan_pekerjaan:
        pekerjaan, pendidikan tertinggi, mampu menyekolahkan anak

Cakupan pengujian:
    BAGIAN 1  — Audit cleaning dan grouping 18 variabel ke 4 skor
    BAGIAN 2  — Audit data leakage
    BAGIAN 3  — Persiapan dataset final 4 skor
    BAGIAN 4  — Baseline train-test gap
    BAGIAN 5  — Learning curve
    BAGIAN 6  — Stability test multi-random-state
    BAGIAN 7  — Analisis tren stabilitas checkpoint random-state
    BAGIAN 8  — Stabilitas feature importance antar random-state
    BAGIAN 9  — Ringkasan robustness dan laporan TXT

Jalankan:
    python pengujian_robustness_model.py

Output:
    outputs/robustness/
"""


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║ LABEL CEPAT UNTUK TES CODING — CTRL+F                                      ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║ Cari label berikut untuk menemukan bagian kode dengan cepat:                ║
# ║ [LABEL IMPORT]                  = import library dan konfigurasi global     ║
# ║ [LABEL PATH OUTPUT]             = lokasi dataset dan folder output          ║
# ║ [LABEL TARGET FITUR]            = target, label map, dan daftar fitur       ║
# ║ [LABEL PARAMETER ROBUSTNESS]    = random state, split, threshold, CatBoost  ║
# ║ [LABEL UTILITAS CETAK]          = fungsi cetak separator dan simpan file    ║
# ║ [LABEL UTILITAS METRIK]         = threshold, ROC-AUC, metrik, status gap    ║
# ║ [LABEL MAPPING SKOR]            = mapping kategori 18 variabel ke skor      ║
# ║ [LABEL PEMBENTUKAN 4 SKOR]      = fungsi membuat skor komposit              ║
# ║ [LABEL LOAD CLEAN SCORE]        = load dataset, cleaning, audit, 4 skor      ║
# ║ [LABEL AUDIT LEAKAGE]           = korelasi dan one-node leakage detection   ║
# ║ [LABEL DATASET ROBUSTNESS]      = X, y, fitur final untuk robustness         ║
# ║ [LABEL TRAIN MODEL]             = training CatBoost + threshold tuning      ║
# ║ [LABEL BASELINE GAP]            = train-test gap baseline                   ║
# ║ [LABEL LEARNING CURVE]          = learning curve dan overfitting check      ║
# ║ [LABEL MULTI RANDOM STATE]      = stability test banyak random state        ║
# ║ [LABEL CHECKPOINT]              = agregasi checkpoint random state          ║
# ║ [LABEL TREN STABILITAS]         = grafik tren stabilitas performa           ║
# ║ [LABEL FEATURE IMPORTANCE]      = stabilitas feature importance             ║
# ║ [LABEL LAPORAN TXT]             = menulis laporan robustness TXT            ║
# ║ [LABEL RINGKASAN ROBUSTNESS]    = ringkasan status robust/cukup robust      ║
# ║ [LABEL MAIN FLOW]               = urutan seluruh proses dijalankan          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — IMPORT LIBRARY DAN KONFIGURASI GLOBAL
# [LABEL IMPORT] Library yang dipakai untuk robustness: pandas, numpy, matplotlib, CatBoost, sklearn, dan scipy.
# ══════════════════════════════════════════════════════════════════════════════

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


# ─────────────────────────────────────────────────────────────────────────────
# Path utama
# ─────────────────────────────────────────────────────────────────────────────
FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
OUTPUT_DIR = os.path.join("outputs", "robustness")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Target dan struktur kolom
# ─────────────────────────────────────────────────────────────────────────────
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

REMOVED_LEAKAGE_COLS = ["gaji"]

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

# Urutan ini harus sama dengan training.py final.
SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

FORBIDDEN_SCORE_FEATURES = [
    "skor_kerentanan_total",
    "skor_total",
    "skor_kerentanan",
]


# ─────────────────────────────────────────────────────────────────────────────
# Konfigurasi robustness
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE_BASELINE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20
TARGET_METRIK = 0.85

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

CHECKPOINT_RS = [1, 5, 10, 20, 50, 70, 100]
RANDOM_STATES = list(range(1, max(CHECKPOINT_RS) + 1))

LEARNING_CURVE_SIZES = [0.20, 0.40, 0.60, 0.80, 1.00]

# Disamakan dengan arah training final 4 skor.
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


# ─────────────────────────────────────────────────────────────────────────────
# Palet warna
# ─────────────────────────────────────────────────────────────────────────────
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
# BAGIAN 0B — UTILITAS UMUM
# [LABEL UTILITAS] Fungsi pembantu untuk cetak output, simpan file, hitung metrik, dan status robustness.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS CETAK] sep() — mencetak garis pemisah besar di terminal agar output per bagian mudah dibaca.
# ──────────────────────────────────────────────────────────────────────────────
def sep(teks: str, lebar: int = 92) -> None:
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS CETAK] sub() — mencetak subjudul kecil di terminal untuk memisahkan subproses.
# ──────────────────────────────────────────────────────────────────────────────
def sub(teks: str, lebar: int = 84) -> None:
    print("\n" + "─" * lebar)
    print(f"  {teks}")
    print("─" * lebar)



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS SIMPAN] simpan_plot() — menyimpan grafik matplotlib ke folder outputs/robustness.
# ──────────────────────────────────────────────────────────────────────────────
def simpan_plot(fig, nama_file: str) -> str:
    path = os.path.join(OUTPUT_DIR, nama_file)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] -> {path}")
    return path



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS SIMPAN] simpan_csv() — menyimpan DataFrame hasil pengujian ke file CSV.
# ──────────────────────────────────────────────────────────────────────────────
def simpan_csv(df: pd.DataFrame, nama_file: str) -> str:
    path = os.path.join(OUTPUT_DIR, nama_file)
    df.to_csv(path, index=False)
    print(f"  [CSV]  -> {path}")
    return path



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS CLEANING] normalisasi_teks() — membersihkan teks dengan strip dan lowercase.
# ──────────────────────────────────────────────────────────────────────────────
def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL VALIDASI FITUR] pastikan_tanpa_skor_total() — memastikan tidak ada skor total/kerentanan total yang masuk model.
# ──────────────────────────────────────────────────────────────────────────────
def pastikan_tanpa_skor_total(dataframe: pd.DataFrame, daftar_fitur: List[str] = None) -> None:
    kandidat = list(dataframe.columns)
    if daftar_fitur is not None:
        kandidat += list(daftar_fitur)

    ditemukan = []
    for col in kandidat:
        col_str = str(col).lower()
        for forbidden in FORBIDDEN_SCORE_FEATURES:
            if forbidden in col_str:
                ditemukan.append(col)

    if ditemukan:
        raise RuntimeError(
            "Ditemukan fitur skor total yang tidak boleh dipakai: "
            + str(sorted(set(ditemukan)))
        )



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS METRIK] safe_roc_auc() — menghitung ROC-AUC dengan penanganan aman jika kelas tidak lengkap.
# ──────────────────────────────────────────────────────────────────────────────
def safe_roc_auc(y_true, y_prob) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS THRESHOLD] pred_from_threshold() — mengubah P(Layak) menjadi kelas Layak/Tidak Layak berdasarkan threshold.
# ──────────────────────────────────────────────────────────────────────────────
def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL UTILITAS METRIK] hitung_metrik() — menghitung accuracy, precision, recall, F1, dan ROC-AUC.
# ──────────────────────────────────────────────────────────────────────────────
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL THRESHOLD TUNING] tune_threshold_f1_tidak() — mencari threshold terbaik berdasarkan F1 kelas Tidak Layak.
# ──────────────────────────────────────────────────────────────────────────────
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL STATUS GAP] status_gap() — memberi kategori besar/kecilnya selisih performa train dan test.
# ──────────────────────────────────────────────────────────────────────────────
def status_gap(nilai_gap: float) -> str:
    nilai_gap = abs(nilai_gap)
    if nilai_gap <= 0.03:
        return "Sangat kecil"
    if nilai_gap <= 0.07:
        return "Masih wajar"
    if nilai_gap <= 0.10:
        return "Perlu dicermati"
    return "Tinggi"



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL STATUS STABILITAS] status_std() — menilai stabilitas model berdasarkan standar deviasi metrik.
# ──────────────────────────────────────────────────────────────────────────────
def status_std(acc_std, f1_std, auc_std) -> str:
    if acc_std <= 0.015 and f1_std <= 0.050 and auc_std <= 0.020:
        return "STABIL"
    if acc_std <= 0.030 and f1_std <= 0.080 and auc_std <= 0.040:
        return "CUKUP STABIL"
    return "PERLU REVIEW"



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL STATUS ROBUSTNESS] status_robust() — menentukan status akhir robust/cukup robust/belum robust.
# ──────────────────────────────────────────────────────────────────────────────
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL AUDIT LEAKAGE] cramers_v() — menghitung asosiasi fitur kategorikal terhadap target.
# ──────────────────────────────────────────────────────────────────────────────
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


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — MAPPING 18 VARIABEL KE 4 SKOR
# [LABEL MAPPING SKOR] Bagian ini mengubah variabel mentah menjadi skor numerik 0–1 lalu skor 0–100.
# ══════════════════════════════════════════════════════════════════════════════

UNKNOWN_SCORE_VALUES = []



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING SKOR] cat_score() — mengubah kategori teks menjadi skor numerik 0–1 sesuai mapping.
# ──────────────────────────────────────────────────────────────────────────────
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING HUNIAN] map_tempat_tinggal() — mapping tempat tinggal ke skor kerentanan hunian.
# ──────────────────────────────────────────────────────────────────────────────
def map_tempat_tinggal(v: Any) -> float:
    return cat_score(v, {
        "milik sendiri": 0.0,
        "menyewa": 0.5,
        "menumpang": 1.0,
    }, "tempat tinggal")



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING HUNIAN] map_atap() — mapping kualitas atap ke skor kerentanan.
# ──────────────────────────────────────────────────────────────────────────────
def map_atap(v: Any) -> float:
    return cat_score(v, {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
    }, "atap")



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING HUNIAN] map_dinding() — mapping jenis/kualitas dinding ke skor kerentanan.
# ──────────────────────────────────────────────────────────────────────────────
def map_dinding(v: Any) -> float:
    return cat_score(v, {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
    }, "dinding")



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING HUNIAN] map_dinding_keseluruhan() — mapping kondisi dinding keseluruhan ke skor.
# ──────────────────────────────────────────────────────────────────────────────
def map_dinding_keseluruhan(v: Any) -> float:
    return cat_score(v, {
        "beton": 0.0,
        "plester": 1.0,
    }, "dinding keseluruhan")



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING HUNIAN] map_lantai() — mapping jenis lantai ke skor kerentanan.
# ──────────────────────────────────────────────────────────────────────────────
def map_lantai(v: Any) -> float:
    return cat_score(v, {
        "keramik": 0.0,
        "semen": 1.0,
    }, "lantai")



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING KEMAMPUAN DASAR] map_bahan_bakar() — mapping bahan bakar memasak ke skor kerentanan.
# ──────────────────────────────────────────────────────────────────────────────
def map_bahan_bakar(v: Any) -> float:
    return cat_score(v, {
        "gas 3 kg": 0.5,
        "kayu bakar": 1.0,
    }, "bahan bakar memasak sehari hari", default=0.5)



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING HUNIAN] map_listrik() — mapping konsumsi listrik ke skor fasilitas hunian.
# ──────────────────────────────────────────────────────────────────────────────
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING YA/TIDAK] map_tidak_mampu() — mapping 'iya' menjadi 0 dan 'tidak' menjadi 1 untuk indikator kemampuan.
# ──────────────────────────────────────────────────────────────────────────────
def map_tidak_mampu(v: Any, feature: str) -> float:
    return cat_score(v, {
        "iya": 0.0,
        "tidak": 1.0,
    }, feature)



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING KEMAMPUAN DASAR] map_frekuensi_makan() — mapping frekuensi makan menjadi skor kerentanan pangan.
# ──────────────────────────────────────────────────────────────────────────────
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING ASET] map_punya_aset() — mapping kepemilikan aset kendaraan menjadi skor kerentanan.
# ──────────────────────────────────────────────────────────────────────────────
def map_punya_aset(v: Any, feature: str) -> float:
    return map_tidak_mampu(v, feature)



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING ASET] map_jumlah_kenderaan() — mapping jumlah kendaraan menjadi skor kerentanan aset.
# ──────────────────────────────────────────────────────────────────────────────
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING ASET] map_kegunaan_kenderaan() — mapping fungsi kendaraan menjadi skor.
# ──────────────────────────────────────────────────────────────────────────────
def map_kegunaan_kenderaan(v: Any) -> float:
    return cat_score(v, {
        "tidak punya kenderaan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }, "kegunaan kenderaan")



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING PENDIDIKAN] map_pendidikan() — mapping pendidikan tertinggi menjadi skor kerentanan.
# ──────────────────────────────────────────────────────────────────────────────
def map_pendidikan(v: Any) -> float:
    return cat_score(v, {
        "sd": 1.0,
        "smp": 0.667,
        "sma": 0.333,
        "smk": 0.333,
        "d3": 0.0,
        "s1": 0.0,
    }, "pendidikan tertinggi")



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAPPING PEKERJAAN] map_pekerjaan() — mapping kategori pekerjaan menjadi skor kerentanan pekerjaan.
# ──────────────────────────────────────────────────────────────────────────────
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
    # 1. Kondisi hunian:
    # Menilai kualitas fisik rumah dan fasilitas dasar hunian.
    # Konsumsi listrik masuk ke hunian sesuai training terbaru.
    "skor_kondisi_hunian": [
        ("tempat tinggal", map_tempat_tinggal),
        ("atap", map_atap),
        ("dinding", map_dinding),
        ("dinding keseluruhan", map_dinding_keseluruhan),
        ("lantai", map_lantai),
        ("konsumsi listrik", map_listrik),
    ],

    # 2. Kemampuan dasar:
    # Mengukur pemenuhan kebutuhan hidup paling dasar:
    # pangan, kesehatan, bahan bakar memasak, dan sandang.
    "skor_kemampuan_dasar": [
        ("frekuensi makan per hari", map_frekuensi_makan),
        ("mampu beli makan yang bergizi", lambda v: map_tidak_mampu(v, "mampu beli makan yang bergizi")),
        ("mampu berobat", lambda v: map_tidak_mampu(v, "mampu berobat")),
        ("bahan bakar memasak sehari hari", map_bahan_bakar),
        ("mampu beli baju 2x setahun", lambda v: map_tidak_mampu(v, "mampu beli baju 2x setahun")),
    ],

    # 3. Aset kendaraan:
    # Mengukur kepemilikan aset bergerak atau aset mobilitas.
    "skor_aset_kendaraan": [
        ("punya mobil", lambda v: map_punya_aset(v, "punya mobil")),
        ("punya motor", lambda v: map_punya_aset(v, "punya motor")),
        ("jumlah kenderaan", map_jumlah_kenderaan),
        ("kegunaan kenderaan", map_kegunaan_kenderaan),
    ],

    # 4. Pendidikan dan pekerjaan:
    # Menggambarkan kapasitas pendidikan keluarga dan stabilitas pekerjaan.
    "skor_pendidikan_pekerjaan": [
        ("pekerjaan", map_pekerjaan),
        ("pendidikan tertinggi", map_pendidikan),
        ("mampu menyekolahkan anak", lambda v: map_tidak_mampu(v, "mampu menyekolahkan anak")),
    ],
}


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL PEMBENTUKAN 4 SKOR] buat_4_skor() — merangkum 18 variabel bersih menjadi 4 skor komposit 0–100.
# ──────────────────────────────────────────────────────────────────────────────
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
                    "input_value": input_value,
                    "component_score_0_1": comp_score,
                    "component_weight": bobot,
                    "weighted_component_score": comp_score * bobot,
                    "n_components": n_components,
                })

            score_values.append(round(float(np.mean(component_scores)) * 100, 4))

        df[score_name] = score_values

    pastikan_tanpa_skor_total(df, SCORE_FEATURES)
    return df, pd.DataFrame(detail_rows), pd.DataFrame(mapping_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — LOAD DATASET DAN CLEANING FINAL
# [LABEL CLEANING DATA] Bagian ini membaca dataset, menghapus duplikasi/kolom, audit, dan membentuk skor.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL LOAD CLEAN SCORE] load_clean_score_dataset() — load Excel, normalisasi, hapus duplikat/kolom, audit, dan bentuk 4 skor.
# ──────────────────────────────────────────────────────────────────────────────
def load_clean_score_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — AUDIT PIPELINE CLEANING DAN GROUPING 18 VARIABEL KE 4 SKOR")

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

    # Audit kategori aktual dataset.
    # Ini memastikan robustness memakai mapping kategori yang sama dengan training terbaru.
    kategori_audit_cols = RAW_21_FEATURES + [TARGET_COL]
    kategori_rows = []
    for col in kategori_audit_cols:
        if col in df_raw.columns:
            for value, count in df_raw[col].value_counts(dropna=False).items():
                kategori_rows.append({
                    "kolom": col,
                    "nilai": value,
                    "jumlah": int(count),
                })

    simpan_csv(
        pd.DataFrame(kategori_rows),
        "R0_audit_kategori_aktual_dataset.csv",
    )

    missing_df = df_raw.isna().sum().reset_index()
    missing_df.columns = ["kolom", "jumlah_missing"]
    missing_df["pct_missing"] = (missing_df["jumlah_missing"] / len(df_raw) * 100).round(4)
    simpan_csv(missing_df, "R0_missing_value.csv")

    duplicate_count = int(df_raw.duplicated().sum())
    df_raw[df_raw.duplicated()].to_csv(os.path.join(OUTPUT_DIR, "R0_data_duplikat_dihapus.csv"), index=False)

    if duplicate_count > 0:
        df_raw = df_raw.drop_duplicates().reset_index(drop=True)

    n_after_dup = len(df_raw)

    constant_rows = []
    for col in RAW_21_FEATURES:
        nunique = df_raw[col].nunique(dropna=False)
        if nunique <= 1:
            constant_rows.append({
                "kolom": col,
                "n_unique": int(nunique),
                "nilai_unik": ", ".join(map(str, df_raw[col].dropna().unique().tolist())),
            })
    constant_df = pd.DataFrame(constant_rows)
    simpan_csv(constant_df, "R0_kolom_konstan.csv")

    df_clean = df_raw.drop(columns=[c for c in REMOVED_LEAKAGE_COLS + REMOVED_CONSTANT_COLS if c in df_raw.columns])

    missing_18 = [c for c in RAW_18_FEATURES if c not in df_clean.columns]
    if missing_18:
        raise RuntimeError("Kolom 18 variabel bersih tidak ditemukan: " + str(missing_18))

    # Validasi semua 18 variabel masuk tepat satu kali dalam grouping skor.
    flat_components = []
    for score_name, components in SCORE_COMPONENTS.items():
        for comp_name, _ in components:
            flat_components.append({
                "score_feature": score_name,
                "component": comp_name,
            })

    comp_df = pd.DataFrame(flat_components)
    comp_count = comp_df["component"].value_counts().reset_index()
    comp_count.columns = ["component", "count_in_score_groups"]

    raw18_set = set(RAW_18_FEATURES)
    comp_set = set(comp_df["component"])

    missing_from_score = sorted(raw18_set - comp_set)
    extra_in_score = sorted(comp_set - raw18_set)
    duplicated_in_score = sorted(comp_count.loc[comp_count["count_in_score_groups"] > 1, "component"].tolist())

    grouping_ok = (
        len(missing_from_score) == 0
        and len(extra_in_score) == 0
        and len(duplicated_in_score) == 0
    )

    df_score, detail_score_df, mapping_score_df = buat_4_skor(df_clean)

    df_clean[RAW_18_FEATURES + [TARGET_COL]].to_csv(
        os.path.join(OUTPUT_DIR, "R0_dataset_18_variabel_bersih.csv"),
        index=False,
    )
    df_score[SCORE_FEATURES + [TARGET_COL]].to_csv(
        os.path.join(OUTPUT_DIR, "R0_dataset_4_skor_final.csv"),
        index=False,
    )
    simpan_csv(detail_score_df, "R0_detail_perhitungan_4_skor.csv")
    simpan_csv(mapping_score_df, "R0_mapping_komponen_4_skor.csv")

    unknown_df = pd.DataFrame(UNKNOWN_SCORE_VALUES).drop_duplicates()
    simpan_csv(unknown_df, "R0_unknown_values_mapping_skor.csv")

    pipeline_audit = pd.DataFrame([{
        "n_rows_awal": n_awal,
        "n_cols_awal": n_cols_awal,
        "duplicate_count_removed": duplicate_count,
        "n_rows_after_duplicate_removal": n_after_dup,
        "removed_leakage_cols": ", ".join(REMOVED_LEAKAGE_COLS),
        "removed_constant_cols": ", ".join(REMOVED_CONSTANT_COLS),
        "n_raw_features_after_cleaning": len(RAW_18_FEATURES),
        "n_score_features": len(SCORE_FEATURES),
        "score_feature_order": " | ".join(SCORE_FEATURES),
        "missing_components_from_18_features": ", ".join(missing_from_score),
        "extra_components_not_in_18_features": ", ".join(extra_in_score),
        "duplicated_components_in_score_groups": ", ".join(duplicated_in_score),
        "is_18_variable_grouping_complete": grouping_ok,
        "unknown_mapping_values": len(unknown_df),
    }])
    simpan_csv(pipeline_audit, "R0_pipeline_audit.csv")

    print(f"\n  Dataset awal                   : {n_awal} baris × {n_cols_awal} kolom")
    print(f"  Duplikasi dihapus              : {duplicate_count}")
    print(f"  Data setelah hapus duplikasi   : {n_after_dup}")
    print(f"  Kolom leakage dibuang          : {REMOVED_LEAKAGE_COLS}")
    print(f"  Kolom konstan dibuang          : {REMOVED_CONSTANT_COLS}")
    print(f"  Sisa variabel bersih           : {len(RAW_18_FEATURES)}")
    print(f"  Fitur model final              : {SCORE_FEATURES}")
    print(f"  Grouping 18 variabel lengkap   : {grouping_ok}")
    print(f"  Unknown mapping values         : {len(unknown_df)}")

    if not grouping_ok:
        raise RuntimeError("Grouping 18 variabel ke 4 skor belum lengkap. Cek R0_pipeline_audit.csv")

    y = df_score[TARGET_COL].map(LABEL_MAP)
    if y.isnull().any():
        raise ValueError("Target mengandung nilai tidak dikenal: " + str(df_score[TARGET_COL].unique().tolist()))

    return df_raw, df_clean, df_score, pipeline_audit


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — AUDIT LEAKAGE
# [LABEL AUDIT LEAKAGE] Bagian ini memeriksa fitur yang terlalu kuat/berisiko leakage.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL AUDIT LEAKAGE] korelasi_fitur_target() — menghitung asosiasi tiap fitur terhadap target.
# ──────────────────────────────────────────────────────────────────────────────
def korelasi_fitur_target(df_audit: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for col in [c for c in df_audit.columns if c != TARGET_COL]:
        s = df_audit[col]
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
            "removed_as_leakage": col in REMOVED_LEAKAGE_COLS,
            "removed_as_constant": col in REMOVED_CONSTANT_COLS,
            "is_raw18_component": col in RAW_18_FEATURES,
            "is_score_feature": col in SCORE_FEATURES,
        })

    return pd.DataFrame(rows).sort_values("target_association", ascending=False)



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL AUDIT LEAKAGE] one_node_leakage_detection() — mengetes apakah satu fitur saja hampir bisa menebak target.
# ──────────────────────────────────────────────────────────────────────────────
def one_node_leakage_detection(df_audit: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    rows = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE_BASELINE)

    for col in [c for c in df_audit.columns if c != TARGET_COL]:
        s = df_audit[col]

        if pd.api.types.is_numeric_dtype(s):
            X_one = pd.to_numeric(s, errors="coerce").fillna(-999999).to_numpy().reshape(-1, 1)
        else:
            X_one = pd.get_dummies(s.astype(str).fillna("MISSING"), dummy_na=False).to_numpy()

        accs, f1s, aucs = [], [], []
        cms = []

        for tr_idx, te_idx in skf.split(X_one, y):
            tree = DecisionTreeClassifier(
                max_depth=1,
                class_weight="balanced",
                random_state=RANDOM_STATE_BASELINE,
            )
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
            "removed_as_leakage": col in REMOVED_LEAKAGE_COLS,
            "removed_as_constant": col in REMOVED_CONSTANT_COLS,
            "is_raw18_component": col in RAW_18_FEATURES,
            "is_score_feature": col in SCORE_FEATURES,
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



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL AUDIT LEAKAGE] bagian_2_audit_leakage() — menjalankan korelasi, one-node tree, dan grafik audit leakage.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_2_audit_leakage(df_raw: pd.DataFrame, df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 2 — AUDIT DATA LEAKAGE")

    y = df_score[TARGET_COL].map(LABEL_MAP)

    # Audit dilakukan pada data awal + skor final.
    # Gaji tetap diaudit, tapi tidak masuk model final.
    df_audit = df_raw.copy()
    for score in SCORE_FEATURES:
        df_audit[score] = df_score[score].values

    pastikan_tanpa_skor_total(df_audit, SCORE_FEATURES)

    sub("2A — Korelasi / Asosiasi Fitur terhadap Target")
    df_corr = korelasi_fitur_target(df_audit, y)
    print(df_corr[[
        "fitur", "dtype", "n_unique", "corr_type", "target_association",
        "removed_as_leakage", "removed_as_constant", "is_score_feature"
    ]].head(18).to_string(index=False))
    simpan_csv(df_corr, "R1_korelasi_fitur_target.csv")

    sub("2B — One-node Decision Tree Leakage Detection")
    df_one = one_node_leakage_detection(df_audit, y, n_splits=5)
    print(df_one[[
        "fitur", "one_node_acc_mean", "one_node_f1_tidak_mean", "one_node_auc_mean",
        "indikasi", "removed_as_leakage", "removed_as_constant", "is_score_feature"
    ]].head(18).to_string(index=False))
    simpan_csv(df_one, "R2_one_node_leakage_detection.csv")

    suspect = df_one[
        (df_one["one_node_acc_mean"] >= 0.95)
        | (df_one["fitur"].isin(REMOVED_LEAKAGE_COLS))
    ].copy()
    suspect.to_csv(os.path.join(OUTPUT_DIR, "R2_suspect_leakage_features.csv"), index=False)

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30)

    top_corr = df_corr.head(12).sort_values("target_association")
    ax1 = fig.add_subplot(gs[0, 0])
    colors = [
        C["merah"] if f in REMOVED_LEAKAGE_COLS else C["ungu"] if f in SCORE_FEATURES else C["biru"]
        for f in top_corr["fitur"]
    ]
    ax1.barh(top_corr["fitur"], top_corr["target_association"], color=colors, edgecolor="white")
    ax1.axvline(0.80, color=C["oranye"], linestyle="--", linewidth=1.4, label="Ambang sangat tinggi")
    ax1.set_xlabel("Nilai asosiasi terhadap target")
    ax1.set_title("Top Korelasi/Asosiasi Fitur terhadap Target", fontweight="bold")
    ax1.legend(fontsize=8)

    top_one = df_one.head(12).sort_values("one_node_acc_mean")
    ax2 = fig.add_subplot(gs[0, 1])
    colors = [
        C["merah"] if f in REMOVED_LEAKAGE_COLS else C["ungu"] if f in SCORE_FEATURES else C["hijau"]
        for f in top_one["fitur"]
    ]
    ax2.barh(top_one["fitur"], top_one["one_node_acc_mean"], color=colors, edgecolor="white")
    ax2.axvline(0.95, color=C["oranye"], linestyle="--", linewidth=1.4, label="Indikasi kuat")
    ax2.set_xlabel("Mean Accuracy 1-node tree")
    ax2.set_title("Top One-node Decision Tree Accuracy", fontweight="bold")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    point_colors = [
        C["merah"] if f in REMOVED_LEAKAGE_COLS else C["ungu"] if f in SCORE_FEATURES else C["biru"]
        for f in df_one["fitur"]
    ]
    ax3.scatter(
        df_one["one_node_acc_mean"],
        df_one["one_node_f1_tidak_mean"],
        s=70,
        color=point_colors,
        alpha=0.75,
        edgecolor="white",
    )
    for _, r in df_one[df_one["fitur"].isin(REMOVED_LEAKAGE_COLS + SCORE_FEATURES)].iterrows():
        ax3.annotate(r["fitur"], (r["one_node_acc_mean"], r["one_node_f1_tidak_mean"]), fontsize=8)
    ax3.axvline(0.95, color=C["abu"], linestyle="--", linewidth=1)
    ax3.axhline(0.85, color=C["abu"], linestyle="--", linewidth=1)
    ax3.set_xlabel("Accuracy 1-node")
    ax3.set_ylabel("F1 Tidak Layak 1-node")
    ax3.set_title("Leakage Scatter: Accuracy vs F1 Minoritas", fontweight="bold")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    text = (
        "RINGKASAN AUDIT LEAKAGE\n"
        "──────────────────────────────\n\n"
        f"Total fitur awal       : {len(RAW_21_FEATURES)}\n"
        f"Kolom leakage dihapus  : {', '.join(REMOVED_LEAKAGE_COLS)}\n"
        f"Kolom konstan dihapus  : {', '.join(REMOVED_CONSTANT_COLS)}\n"
        f"Sisa komponen skor     : {len(RAW_18_FEATURES)}\n"
        f"Fitur model final      : {len(SCORE_FEATURES)} skor\n\n"
        "Catatan:\n"
        "  Atap dan mampu beli baju 2x setahun\n"
        "  tidak dihapus dari informasi.\n"
        "  Keduanya hanya menjadi komponen skor,\n"
        "  bukan fitur mentah langsung.\n\n"
        "  Model final hanya membaca 4 skor.\n"
    )
    ax4.text(
        0.03, 0.95, text,
        transform=ax4.transAxes,
        va="top",
        fontsize=10,
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.7", facecolor=C["terang"], edgecolor=C["gelap"], linewidth=1.5),
    )

    fig.suptitle("Audit Data Leakage — Pipeline Final 4 Skor", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R1_visualisasi_audit_leakage.png")

    return df_corr, df_one


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — DATASET FINAL UNTUK ROBUSTNESS
# [LABEL DATASET ROBUSTNESS] Bagian ini memastikan model hanya menerima 4 skor final.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL DATASET ROBUSTNESS] bagian_3_persiapan_dataset_final() — menyiapkan X, y, dan urutan 4 fitur final.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_3_persiapan_dataset_final(df_score: pd.DataFrame):
    sep("BAGIAN 3 — PERSIAPAN DATASET FINAL 4 SKOR UNTUK ROBUSTNESS")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score[TARGET_COL].map(LABEL_MAP).copy()

    cat_features = []
    num_features = SCORE_FEATURES.copy()

    pastikan_tanpa_skor_total(X, SCORE_FEATURES)

    order_df = pd.DataFrame({
        "urutan": range(1, len(SCORE_FEATURES) + 1),
        "feature": SCORE_FEATURES,
        "tipe": "numeric_score",
    })
    simpan_csv(order_df, "R3_urutan_fitur_model_final.csv")

    feature_info = pd.DataFrame({
        "feature": SCORE_FEATURES,
        "jenis": "numerik/skor",
        "n_unique": [X[c].nunique(dropna=False) for c in SCORE_FEATURES],
        "min": [X[c].min() for c in SCORE_FEATURES],
        "max": [X[c].max() for c in SCORE_FEATURES],
        "mean": [X[c].mean() for c in SCORE_FEATURES],
    })
    simpan_csv(feature_info, "R3_fitur_aktif_setelah_cleaning.csv")

    df_score[SCORE_FEATURES].describe().round(4).to_csv(
        os.path.join(OUTPUT_DIR, "R3_statistik_4_skor_komposit.csv")
    )

    print(f"\n  Dataset final            : {df_score.shape[0]} baris")
    print(f"  Total fitur aktif        : {len(SCORE_FEATURES)} skor")
    print(f"  Fitur model              : {SCORE_FEATURES}")
    print(f"  Fitur kategorikal        : {len(cat_features)}")
    print(f"  Fitur numerik            : {len(num_features)}")
    print(f"  Distribusi target layak  : {(y == 1).sum()} data ({(y == 1).mean() * 100:.1f}%)")
    print(f"  Distribusi target tidak  : {(y == 0).sum()} data ({(y == 0).mean() * 100:.1f}%)")

    return X, y, cat_features, num_features


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — TRAIN MODEL + THRESHOLD TUNING
# [LABEL TRAIN MODEL] Bagian ini melatih CatBoost dan memilih threshold berdasarkan F1 Tidak Layak.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL TRAIN MODEL] train_model() — training CatBoost, validasi internal, threshold tuning, evaluasi train/test, dan feature importance.
# ──────────────────────────────────────────────────────────────────────────────
def train_model(X_train, y_train, X_test, y_test, random_state: int):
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
        Pool(X_tr, y_tr),
        eval_set=Pool(X_val, y_val),
        plot=False,
    )

    prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
    best_threshold, best_val_f1_tidak, threshold_df = tune_threshold_f1_tidak(y_val, prob_val)

    prob_train = model.predict_proba(Pool(X_train, y_train))[:, 1]
    prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]

    pred_train = pred_from_threshold(prob_train, best_threshold)
    pred_test = pred_from_threshold(prob_test, best_threshold)

    m_train = hitung_metrik(y_train, pred_train, prob_train)
    m_test = hitung_metrik(y_test, pred_test, prob_test)

    best_score = model.get_best_score()
    best_val_f1_catboost = np.nan
    if isinstance(best_score, dict):
        best_val_f1_catboost = best_score.get("validation", {}).get("F1", np.nan)

    fi = model.get_feature_importance(Pool(X_test, y_test), type="PredictionValuesChange")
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
# BAGIAN 6 — BASELINE TRAIN-TEST GAP
# [LABEL BASELINE GAP] Bagian ini membandingkan performa training dan testing pada split baseline.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL BASELINE GAP] bagian_4_baseline_train_test_gap() — menghitung baseline train-test gap pada random state 42.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_4_baseline_train_test_gap(X, y):
    sep("BAGIAN 4 — BASELINE ROBUSTNESS: TRAIN VS TEST GAP")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE_BASELINE,
        stratify=y,
    )

    hasil = train_model(X_train, y_train, X_test, y_test, random_state=RANDOM_STATE_BASELINE)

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
    simpan_csv(df_gap, "R4_baseline_train_test_gap.csv")
    hasil["threshold_df"].to_csv(os.path.join(OUTPUT_DIR, "R4_threshold_tuning_baseline.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(df_gap))
    width = 0.35
    ax.bar(x - width / 2, df_gap["train_score"], width, label="Train", color=C["biru"], edgecolor="white")
    ax.bar(x + width / 2, df_gap["test_score"], width, label="Test", color=C["hijau"], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(df_gap["metrik"], rotation=0)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Skor")
    ax.set_title("Train vs Test Gap — Baseline RS=42", fontweight="bold")
    ax.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.3, label=f"Target {TARGET_METRIK:.2f}")
    ax.legend()
    for i, r in df_gap.iterrows():
        ax.text(
            i,
            max(r["train_score"], r["test_score"]) + 0.025,
            f"gap={r['train_vs_test_gap']:+.4f}",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    fig.tight_layout()
    simpan_plot(fig, "R2_train_vs_test_gap_baseline.png")

    return df_gap, hasil


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — LEARNING CURVE
# [LABEL LEARNING CURVE] Bagian ini menguji efek jumlah data training terhadap performa model.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL LEARNING CURVE] bagian_5_learning_curve() — menguji performa saat jumlah data training bertambah.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_5_learning_curve(X, y):
    sep("BAGIAN 5 — LEARNING CURVE & PEMERIKSAAN POTENSI OVERFITTING")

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

        hasil = train_model(X_sub, y_sub, X_test, y_test, random_state=RANDOM_STATE_BASELINE)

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
    simpan_csv(df_lc, "R5_learning_curve.csv")

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df_lc["n_train"], df_lc["train_accuracy"], marker="o", label="Train Accuracy", color=C["biru"])
    ax1.plot(df_lc["n_train"], df_lc["test_accuracy"], marker="o", label="Test Accuracy", color=C["hijau"])
    ax1.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax1.set_title("Learning Curve — Accuracy", fontweight="bold")
    ax1.set_xlabel("Jumlah Data Training")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.08)
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_lc["n_train"], df_lc["train_f1_tidak"], marker="o", label="Train F1 Tidak Layak", color=C["biru"])
    ax2.plot(df_lc["n_train"], df_lc["test_f1_tidak"], marker="o", label="Test F1 Tidak Layak", color=C["merah"])
    ax2.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax2.set_title("Learning Curve — F1-score Tidak Layak", fontweight="bold")
    ax2.set_xlabel("Jumlah Data Training")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.08)
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df_lc["n_train"], df_lc["train_roc_auc"], marker="o", label="Train ROC-AUC", color=C["biru"])
    ax3.plot(df_lc["n_train"], df_lc["test_roc_auc"], marker="o", label="Test ROC-AUC", color=C["ungu"])
    ax3.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax3.set_title("Learning Curve — ROC-AUC", fontweight="bold")
    ax3.set_xlabel("Jumlah Data Training")
    ax3.set_ylabel("Score")
    ax3.set_ylim(0, 1.08)
    ax3.legend()

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(df_lc["n_train"], df_lc["gap_accuracy"].abs(), marker="o", label="|Gap Accuracy|", color=C["hijau"])
    ax4.plot(df_lc["n_train"], df_lc["gap_f1_tidak"].abs(), marker="o", label="|Gap F1 Tidak|", color=C["merah"])
    ax4.plot(df_lc["n_train"], df_lc["gap_roc_auc"].abs(), marker="o", label="|Gap ROC-AUC|", color=C["ungu"])
    ax4.axhline(0.07, color=C["abu"], linestyle="--", linewidth=1.2, label="Gap 0.07")
    ax4.set_title("Pemeriksaan Potensi Overfitting — Absolute Gap", fontweight="bold")
    ax4.set_xlabel("Jumlah Data Training")
    ax4.set_ylabel("Absolute Train-Test Gap")
    ax4.legend(fontsize=8)

    fig.suptitle("Learning Curve dan Pemeriksaan Potensi Overfitting — Final 4 Skor", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R3_learning_curve_overfitting.png")

    last = df_lc.iloc[-1]
    print("\n  Interpretasi learning curve:")
    print(f"    Gap Accuracy akhir : {last['gap_accuracy']:+.4f} ({status_gap(last['gap_accuracy'])})")
    print(f"    Gap F1 Tidak akhir : {last['gap_f1_tidak']:+.4f} ({status_gap(last['gap_f1_tidak'])})")
    print(f"    Gap ROC-AUC akhir  : {last['gap_roc_auc']:+.4f} ({status_gap(last['gap_roc_auc'])})")

    return df_lc


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — MULTI RANDOM STATE
# [LABEL MULTI RANDOM STATE] Bagian ini menjalankan pengujian berulang pada banyak random state.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MULTI RANDOM STATE] bagian_6_stability_multi_rs() — menguji kestabilan model pada banyak random state.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_6_stability_multi_rs(X, y):
    sep("BAGIAN 6 — STABILITY TEST MULTI-RANDOM-STATE")

    print(f"""
  Konfigurasi:
    Random state individual : {RANDOM_STATES[0]} sampai {RANDOM_STATES[-1]}
    Checkpoint agregasi     : {CHECKPOINT_RS}
    Split                   : Stratified train-test 80:20
    Validasi internal       : 20% dari train untuk early stopping
    Threshold tuning        : validasi internal, optimasi F1 Tidak Layak
    Fitur model             : 4 skor komposit saja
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

        hasil = train_model(X_train, y_train, X_test, y_test, random_state=rs)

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
    simpan_csv(df_rs, "R6_multi_random_state_individual.csv")

    df_fi_rs = pd.concat(fi_records, ignore_index=True)
    simpan_csv(df_fi_rs, "R6_feature_importance_per_random_state.csv")

    print(f"\n  Stability test selesai dalam {durasi:.2f} detik.")
    return df_rs, df_fi_rs


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — CHECKPOINT
# [LABEL CHECKPOINT] Bagian ini mengagregasi hasil multi-random-state dalam beberapa checkpoint.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL CHECKPOINT] agregasi_checkpoint() — merangkum metrik berdasarkan checkpoint jumlah random state.
# ──────────────────────────────────────────────────────────────────────────────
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

        row["stability_status"] = status_std(
            row["accuracy_std"],
            row["f1_tidak_std"],
            row["roc_auc_std"],
        )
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

    out.loc[out.index[0], [
        "trend_accuracy_std",
        "trend_f1_tidak_std",
        "trend_roc_auc_std",
    ]] = "baseline"

    return out



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL TREN STABILITAS] bagian_7_analisis_tren_stabilitas() — membuat tabel/grafik tren mean, std, gap, dan status robustness.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_7_analisis_tren_stabilitas(df_rs: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 7 — ANALISIS TREN STABILITAS PERFORMA MODEL")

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

    print("\n  Analisis perubahan standar deviasi:")
    trend_cols = [
        "checkpoint",
        "delta_accuracy_std",
        "trend_accuracy_std",
        "delta_f1_tidak_std",
        "trend_f1_tidak_std",
        "delta_roc_auc_std",
        "trend_roc_auc_std",
    ]
    print(df_checkpoint[trend_cols].to_string(index=False))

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
    status_color = {
        "ROBUST": C["hijau"],
        "CUKUP ROBUST": C["oranye"],
        "BELUM ROBUST": C["merah"],
    }
    colors = [status_color.get(s, C["abu"]) for s in df_checkpoint["robustness_status"]]
    bars = ax4.bar(df_checkpoint["checkpoint"], df_checkpoint["f1_tidak_mean"], color=colors, edgecolor="white")
    ax4.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax4.set_title("Ringkasan Robustness pada Setiap Checkpoint RS", fontweight="bold")
    ax4.set_xlabel("Checkpoint")
    ax4.set_ylabel("Mean F1 Tidak Layak")
    ax4.set_ylim(0, 1.08)
    for bar, status in zip(bars, df_checkpoint["robustness_status"]):
        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            status,
            ha="center",
            fontsize=7,
            rotation=15,
            fontweight="bold",
        )
    ax4.legend(fontsize=8)

    fig.suptitle("Analisis Tren Stabilitas Performa Model — Multi-Random-State Final 4 Skor", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R4_tren_stabilitas_multi_rs.png")

    fig2, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    metric_info = [
        ("test_accuracy", "Accuracy", C["hijau"]),
        ("test_f1_tidak", "F1 Tidak Layak", C["merah"]),
        ("test_roc_auc", "ROC-AUC", C["biru"]),
    ]

    for ax, (col, title, color) in zip(axes, metric_info):
        ax.plot(df_rs["random_state"], df_rs[col], marker="o", markersize=3, linewidth=1.2, color=color)
        ax.axhline(df_rs[col].mean(), color=C["gelap"], linestyle="--", linewidth=1.2, label=f"Mean={df_rs[col].mean():.4f}")
        ax.fill_between(
            df_rs["random_state"],
            df_rs[col].mean() - df_rs[col].std(ddof=1),
            df_rs[col].mean() + df_rs[col].std(ddof=1),
            alpha=0.15,
            color=color,
            label="Mean ± Std",
        )
        ax.axhline(TARGET_METRIK, color=C["abu"], linestyle=":", linewidth=1.0)
        ax.set_title(f"Distribusi Individual RS — {title}", fontweight="bold")
        ax.set_xlabel("Random State")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.08)
        ax.legend(fontsize=8)

    fig2.tight_layout()
    simpan_plot(fig2, "R5_distribusi_performa_individual_rs.png")

    simpan_csv(df_checkpoint, "R7_checkpoint_summary.csv")
    return df_checkpoint


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — FEATURE IMPORTANCE STABILITY
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL FEATURE IMPORTANCE] bagian_8_feature_importance_stability() — menilai stabilitas peringkat feature importance antar random state.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_8_feature_importance_stability(df_fi_rs: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 8 — FEATURE IMPORTANCE STABILITY ACROSS RANDOM STATES")

    rows = []
    for feature in SCORE_FEATURES:
        part = df_fi_rs[df_fi_rs["feature"] == feature]
        rows.append({
            "feature": feature,
            "importance_mean": part["importance"].mean(),
            "importance_std": part["importance"].std(ddof=1),
            "importance_min": part["importance"].min(),
            "importance_max": part["importance"].max(),
            "importance_pct_mean": part["importance_pct"].mean(),
            "importance_pct_std": part["importance_pct"].std(ddof=1),
        })

    fi_summary = pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    fi_summary["rank_mean"] = np.arange(1, len(fi_summary) + 1)
    simpan_csv(fi_summary, "R8_feature_importance_stability_summary.csv")

    print(fi_summary.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 6))
    temp = fi_summary.sort_values("importance_mean")
    ax.barh(
        temp["feature"],
        temp["importance_mean"],
        xerr=temp["importance_std"].fillna(0),
        color=C["biru"],
        edgecolor="white",
        alpha=0.85,
    )
    ax.set_title("Stabilitas Feature Importance 4 Skor antar Random State", fontweight="bold")
    ax.set_xlabel("Mean Importance ± Std")
    max_v = max(temp["importance_mean"].max(), 1e-6)
    for i, r in enumerate(temp.itertuples()):
        ax.text(
            r.importance_mean + max_v * 0.015,
            i,
            f"{r.importance_mean:.3f}",
            va="center",
            fontweight="bold",
        )
    fig.tight_layout()
    simpan_plot(fig, "R8_feature_importance_stability.png")

    return fi_summary


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 11 — LAPORAN TXT DAN RINGKASAN
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL LAPORAN TXT] tulis_laporan_txt() — membuat laporan naratif TXT hasil robustness.
# ──────────────────────────────────────────────────────────────────────────────
def tulis_laporan_txt(
    pipeline_audit: pd.DataFrame,
    df_corr: pd.DataFrame,
    df_one: pd.DataFrame,
    df_gap: pd.DataFrame,
    df_lc: pd.DataFrame,
    df_checkpoint: pd.DataFrame,
    fi_summary: pd.DataFrame,
) -> str:
    path = os.path.join(OUTPUT_DIR, "R_laporan_analisis_robustness.txt")

    last = df_checkpoint.iloc[-1]
    first = df_checkpoint.iloc[0]

    std_acc_change = last["accuracy_std"] - first["accuracy_std"]
    std_f1_change = last["f1_tidak_std"] - first["f1_tidak_std"]
    std_auc_change = last["roc_auc_std"] - first["roc_auc_std"]

    gap_maks = max(
        abs(last["gap_accuracy_mean"]),
        abs(last["gap_f1_tidak_mean"]),
        abs(last["gap_roc_auc_mean"]),
    )

    if last["stability_status"] == "STABIL":
        stability_sentence = "Model menunjukkan kestabilan yang baik pada checkpoint terbesar."
    elif last["stability_status"] == "CUKUP STABIL":
        stability_sentence = "Model cukup stabil, tetapi tetap perlu dibaca bersama gap train-test."
    else:
        stability_sentence = "Model belum cukup stabil; variasi antar random state masih perlu dicermati."

    if gap_maks <= 0.07:
        generalization_sentence = "Gap train-test relatif kecil, sehingga generalisasi model dapat dianggap konsisten."
    elif gap_maks <= 0.10:
        generalization_sentence = "Gap train-test masih wajar, tetapi perlu diberi catatan pada pembahasan."
    else:
        generalization_sentence = "Gap train-test cukup besar; ada potensi model terlalu menyesuaikan data training."

    top_leak = df_one.head(8)[[
        "fitur", "one_node_acc_mean", "one_node_f1_tidak_mean", "one_node_auc_mean", "indikasi",
        "removed_as_leakage", "is_score_feature"
    ]]
    top_corr = df_corr.head(8)[["fitur", "corr_type", "target_association", "removed_as_leakage", "is_score_feature"]]

    with open(path, "w", encoding="utf-8") as f:
        f.write("LAPORAN ANALISIS ROBUSTNESS MODEL CATBOOST SKTM FINAL 4 SKOR\n")
        f.write("=" * 86 + "\n\n")

        f.write("1. Pipeline Final\n")
        f.write("-" * 86 + "\n")
        f.write("Model final menggunakan 18 variabel bersih yang diringkas menjadi 4 skor komposit.\n")
        f.write("CatBoost hanya menerima 4 skor sebagai input. Tidak ada fitur mentah langsung.\n")
        f.write("Urutan fitur model:\n")
        for i, feat in enumerate(SCORE_FEATURES, 1):
            f.write(f"  {i}. {feat}\n")
        f.write("\n")
        f.write(pipeline_audit.to_string(index=False))
        f.write("\n\n")

        f.write("2. Audit Data Leakage\n")
        f.write("-" * 86 + "\n")
        f.write("Fitur dengan asosiasi tertinggi terhadap target:\n")
        f.write(top_corr.to_string(index=False))
        f.write("\n\n")
        f.write("Fitur dengan performa one-node decision tree tertinggi:\n")
        f.write(top_leak.to_string(index=False))
        f.write("\n\n")
        f.write(
            "Interpretasi: fitur dengan one-node score sangat tinggi perlu dicurigai. "
            "Pada pipeline final, gaji tetap dihapus. Atap dan mampu beli baju 2x setahun "
            "tidak dihapus, tetapi hanya menjadi komponen skor, bukan fitur mentah langsung.\n\n"
        )

        f.write("3. Baseline Train vs Test Gap\n")
        f.write("-" * 86 + "\n")
        f.write(df_gap.to_string(index=False))
        f.write("\n\n")

        f.write("4. Learning Curve\n")
        f.write("-" * 86 + "\n")
        f.write(df_lc.to_string(index=False))
        f.write("\n\n")

        f.write("5. Stability Test Multi-Random-State\n")
        f.write("-" * 86 + "\n")
        f.write(df_checkpoint.to_string(index=False))
        f.write("\n\n")

        f.write("6. Perubahan Standar Deviasi antar Checkpoint\n")
        f.write("-" * 86 + "\n")
        f.write(f"Perubahan std Accuracy dari checkpoint awal ke 100 RS      : {std_acc_change:+.4f}\n")
        f.write(f"Perubahan std F1 Tidak Layak dari checkpoint awal ke 100 RS: {std_f1_change:+.4f}\n")
        f.write(f"Perubahan std ROC-AUC dari checkpoint awal ke 100 RS       : {std_auc_change:+.4f}\n")
        f.write("Catatan: std checkpoint 1x selalu 0 karena hanya berisi satu random state.\n\n")

        f.write("7. Konsistensi Generalisasi Model\n")
        f.write("-" * 86 + "\n")
        f.write(stability_sentence + "\n")
        f.write(generalization_sentence + "\n")
        f.write(
            f"Checkpoint terbesar ({int(last['n_random_state'])} RS) memiliki mean Accuracy "
            f"{last['accuracy_mean']:.4f}, mean F1 Tidak Layak {last['f1_tidak_mean']:.4f}, "
            f"mean ROC-AUC {last['roc_auc_mean']:.4f}, dan status robustness "
            f"{last['robustness_status']}.\n\n"
        )

        f.write("8. Stabilitas Feature Importance\n")
        f.write("-" * 86 + "\n")
        f.write(fi_summary.to_string(index=False))
        f.write("\n\n")

        f.write("9. Kesimpulan Robustness\n")
        f.write("-" * 86 + "\n")
        f.write(
            f"Status akhir checkpoint terbesar: {last['robustness_status']} "
            f"({last['stability_status']}).\n"
        )
        f.write(
            "Jika metrik utama belum mencapai target 0.85, model tetap dapat dibahas sebagai "
            "lebih bersih secara metodologi karena bebas double reading, tetapi perlu dicatat "
            "bahwa performa dan stabilitasnya harus dibandingkan dengan model alternatif.\n"
        )

    print(f"  [TXT]  -> {path}")
    return path



# ──────────────────────────────────────────────────────────────────────────────
# [LABEL RINGKASAN ROBUSTNESS] bagian_9_robustness_summary() — menyimpan ringkasan checkpoint dan status akhir robustness.
# ──────────────────────────────────────────────────────────────────────────────
def bagian_9_robustness_summary(df_checkpoint: pd.DataFrame) -> None:
    sep("BAGIAN 9 — ROBUSTNESS SUMMARY PER CHECKPOINT RS")

    for _, r in df_checkpoint.iterrows():
        print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │ CHECKPOINT: {r['checkpoint']:<48}│
  ├──────────────────────────────────────────────────────────────┤
  │ Mean Accuracy       : {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}
  │ Mean F1-score Tdk   : {r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}
  │ Mean ROC-AUC        : {r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f}
  │ Mean Gap Accuracy   : {r['gap_accuracy_mean']:+.4f}
  │ Mean Gap F1 Tdk     : {r['gap_f1_tidak_mean']:+.4f}
  │ Mean Gap ROC-AUC    : {r['gap_roc_auc_mean']:+.4f}
  │ Threshold mean      : {r['threshold_mean']:.4f} ± {r['threshold_std']:.4f}
  │ Stabilitas          : {r['stability_status']}
  │ Robustness          : {r['robustness_status']}
  └──────────────────────────────────────────────────────────────┘
""")

    last = df_checkpoint.iloc[-1]
    print("\n  KESIMPULAN CHECKPOINT TERBESAR:")
    print(f"    n RS                 : {int(last['n_random_state'])}")
    print(f"    Mean Accuracy         : {last['accuracy_mean']:.4f}")
    print(f"    Mean F1-score Tdk     : {last['f1_tidak_mean']:.4f}")
    print(f"    Mean ROC-AUC          : {last['roc_auc_mean']:.4f}")
    print(f"    Std Accuracy          : {last['accuracy_std']:.4f}")
    print(f"    Std F1-score Tdk      : {last['f1_tidak_std']:.4f}")
    print(f"    Std ROC-AUC           : {last['roc_auc_std']:.4f}")
    print(f"    Stability status      : {last['stability_status']}")
    print(f"    Robustness status     : {last['robustness_status']}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# [LABEL MAIN FLOW] Bagian utama yang memanggil seluruh proses robustness secara berurutan.
# ══════════════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────────────
# [LABEL MAIN FLOW] main() — menjalankan seluruh urutan robustness dari cleaning sampai laporan akhir.
# ──────────────────────────────────────────────────────────────────────────────
def main():
    start_all = time.time()

    sep("MULAI — pengujian_robustness_model.py FINAL 4 SKOR")
    print(f"""
  File dataset       : {FILE_PATH}
  Target             : {TARGET_COL}
  Output folder      : {OUTPUT_DIR}
  Checkpoint RS      : {CHECKPOINT_RS}
  Model              : CatBoostClassifier final 4 skor
  Fitur model        : {SCORE_FEATURES}
  Parameter          : depth={CB_PARAMS['depth']}, iterations={CB_PARAMS['iterations']}, lr={CB_PARAMS['learning_rate']}, rsm={CB_PARAMS.get('rsm')}

  Catatan penting:
    Robustness ini mengikuti training.py terbaru:
    18 variabel bersih → 4 skor → CatBoost.
    Bukan lagi 16 fitur mentah + 4 skor.
""")

    # [LABEL MAIN STEP 1] Load dataset, cleaning final, audit kategori, dan pembentukan 4 skor.
    df_raw, df_clean, df_score, pipeline_audit = load_clean_score_dataset()
    # [LABEL MAIN STEP 2] Audit data leakage: korelasi target dan one-node decision tree.
    df_corr, df_one = bagian_2_audit_leakage(df_raw, df_score)
    # [LABEL MAIN STEP 3] Siapkan X dan y final, hanya 4 skor komposit.
    X, y, cat_features, num_features = bagian_3_persiapan_dataset_final(df_score)

    # [LABEL MAIN STEP 4] Uji train-test gap baseline untuk indikasi overfitting.
    df_gap, baseline_hasil = bagian_4_baseline_train_test_gap(X, y)
    # [LABEL MAIN STEP 5] Buat learning curve untuk melihat pola generalisasi model.
    df_lc = bagian_5_learning_curve(X, y)
    # [LABEL MAIN STEP 6] Jalankan multi-random-state untuk menguji stabilitas model.
    df_rs, df_fi_rs = bagian_6_stability_multi_rs(X, y)
    # [LABEL MAIN STEP 7] Agregasi dan visualisasi tren stabilitas berdasarkan checkpoint RS.
    df_checkpoint = bagian_7_analisis_tren_stabilitas(df_rs)
    # [LABEL MAIN STEP 8] Uji stabilitas feature importance antar random state.
    fi_summary = bagian_8_feature_importance_stability(df_fi_rs)
    # [LABEL MAIN STEP 9] Buat ringkasan final robustness.
    bagian_9_robustness_summary(df_checkpoint)

    # [LABEL MAIN STEP 10] Tulis laporan robustness dalam format TXT.
    tulis_laporan_txt(
        pipeline_audit=pipeline_audit,
        df_corr=df_corr,
        df_one=df_one,
        df_gap=df_gap,
        df_lc=df_lc,
        df_checkpoint=df_checkpoint,
        fi_summary=fi_summary,
    )

    durasi_all = time.time() - start_all

    metadata = {
        "script": "pengujian_robustness_model.py",
        "dataset": FILE_PATH,
        "target_col": TARGET_COL,
        "removed_leakage_cols": REMOVED_LEAKAGE_COLS,
        "removed_constant_cols": REMOVED_CONSTANT_COLS,
        "raw_18_features": RAW_18_FEATURES,
        "score_features_order": SCORE_FEATURES,
        "score_components": {k: [c[0] for c in v] for k, v in SCORE_COMPONENTS.items()},
        "cb_params": CB_PARAMS,
        "random_states": RANDOM_STATES,
        "checkpoint_rs": CHECKPOINT_RS,
        "duration_sec": round(durasi_all, 2),
    }
    with open(os.path.join(OUTPUT_DIR, "metadata_robustness_final_4skor.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4, default=str)

    sep("SELESAI — pengujian_robustness_model.py FINAL 4 SKOR")
    print(f"""
  Semua pengujian robustness selesai.

  Output grafik:
    - outputs/robustness/R1_visualisasi_audit_leakage.png
    - outputs/robustness/R2_train_vs_test_gap_baseline.png
    - outputs/robustness/R3_learning_curve_overfitting.png
    - outputs/robustness/R4_tren_stabilitas_multi_rs.png
    - outputs/robustness/R5_distribusi_performa_individual_rs.png
    - outputs/robustness/R8_feature_importance_stability.png

  Output CSV/TXT:
    - outputs/robustness/R0_pipeline_audit.csv
    - outputs/robustness/R0_mapping_komponen_4_skor.csv
    - outputs/robustness/R0_dataset_4_skor_final.csv
    - outputs/robustness/R1_korelasi_fitur_target.csv
    - outputs/robustness/R2_one_node_leakage_detection.csv
    - outputs/robustness/R3_urutan_fitur_model_final.csv
    - outputs/robustness/R4_baseline_train_test_gap.csv
    - outputs/robustness/R5_learning_curve.csv
    - outputs/robustness/R6_multi_random_state_individual.csv
    - outputs/robustness/R6_feature_importance_per_random_state.csv
    - outputs/robustness/R7_checkpoint_summary.csv
    - outputs/robustness/R8_feature_importance_stability_summary.csv
    - outputs/robustness/R_laporan_analisis_robustness.txt

  Total durasi: {durasi_all:.2f} detik
""")


if __name__ == "__main__":
    main()
