"""
test_ablation.py
================

Ablation Test Final — CatBoost SKTM 4 Skor
==========================================

Versi final sesuai pipeline terbaru:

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
        hanya skor komposit.
        tidak ada 18 fitur mentah langsung.
        tidak ada 16+4.
        tidak ada skor total.
        tidak ada double reading.

Urutan fitur final, wajib sama dengan training.py terbaru:

    1. skor_kondisi_hunian
       komponen: tempat tinggal, atap, dinding, dinding keseluruhan, lantai, konsumsi listrik
    2. skor_kemampuan_dasar
       komponen: frekuensi makan, gizi, berobat, bahan bakar, baju
    3. skor_aset_kendaraan
       komponen: mobil, motor, jumlah kenderaan, kegunaan kenderaan
    4. skor_pendidikan_pekerjaan
       komponen: pekerjaan, pendidikan tertinggi, mampu menyekolahkan anak

Tujuan ablation:
    Menguji apakah setiap skor komposit memang berkontribusi terhadap performa model.

Jenis pengujian:
    1. Full model 4 skor
    2. Leave-one-score-out:
        - tanpa skor_kondisi_hunian
        - tanpa skor_kemampuan_dasar
        - tanpa skor_aset_kendaraan
        - tanpa skor_pendidikan_pekerjaan
    3. Single-score model:
        - hanya skor_kondisi_hunian
        - hanya skor_kemampuan_dasar
        - hanya skor_aset_kendaraan
        - hanya skor_pendidikan_pekerjaan
    4. Pairwise model:
        - semua kombinasi 2 skor
    5. Three-score model:
        - semua kombinasi 3 skor

Total semua kombinasi non-kosong dari 4 skor:
    15 varian model

Evaluasi setiap varian:
    - Hold-out RS=42
    - Stratified K-Fold
    - Multi-Random-State repeated hold-out
    - Threshold tuning untuk F1 Tidak Layak
    - Delta performa terhadap full model
    - Ranking varian
    - Rekomendasi final

Jalankan:
    python test_ablation.py

Output:
    outputs/ablation/
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║ LABEL CEPAT UNTUK TES CODING — GUNAKAN CTRL+F                              ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║ [LABEL:PATH_OUTPUT]              Lokasi dataset dan folder output ablation  ║
# ║ [LABEL:TARGET_FITUR]             Target, label, dan daftar fitur            ║
# ║ [LABEL:PARAMETER_EKSPERIMEN]     Random state, K-Fold, Multi-RS, threshold  ║
# ║ [LABEL:UTILITAS]                 Fungsi print, simpan CSV/plot, validasi    ║
# ║ [LABEL:MAPPING_SKOR]             Mapping kategori 18 variabel ke skor 0-1   ║
# ║ [LABEL:BUAT_4_SKOR]              Pembentukan 4 skor komposit                ║
# ║ [LABEL:LOAD_CLEANING]            Load data, cleaning, audit, dan skor        ║
# ║ [LABEL:VARIAN_ABLATION]          Membuat 15 kombinasi varian fitur           ║
# ║ [LABEL:TRAIN_EVAL_VARIAN]        Training dan evaluasi 1 varian CatBoost     ║
# ║ [LABEL:HOLDOUT]                  Ablation pada hold-out RS=42                ║
# ║ [LABEL:KFOLD]                    Ablation Stratified K-Fold                  ║
# ║ [LABEL:MULTI_RS]                 Ablation Multi-Random-State                 ║
# ║ [LABEL:AGREGASI]                 Rata-rata, std, min, max hasil eksperimen   ║
# ║ [LABEL:DELTA_RANKING]            Delta terhadap full model dan ranking final ║
# ║ [LABEL:VISUALISASI]              Grafik hasil ablation                       ║
# ║ [LABEL:RINGKASAN_TXT]            Ringkasan narasi hasil ablation             ║
# ║ [LABEL:MAIN_FLOW]                Urutan eksekusi utama script                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝



# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — IMPORT DAN KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import time
import itertools
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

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


# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:PATH_OUTPUT]
# Bagian ini menentukan file dataset input dan folder output hasil ablation.
# Path ini dipakai oleh semua proses di bawahnya.
#
# Path
# ─────────────────────────────────────────────────────────────────────────────
FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
OUTPUT_DIR = os.path.join("outputs", "ablation")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:TARGET_FITUR]
# Bagian ini mendefinisikan target, label 0/1, daftar 21 fitur awal,
# 18 fitur bersih, 4 skor komposit, dan fitur terlarang seperti skor total.
#
# Target dan kolom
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

# WAJIB sama dengan training.py final.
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
# [LABEL:PARAMETER_EKSPERIMEN]
# Bagian ini mengatur random state, ukuran test, K-Fold, Multi-RS,
# rentang threshold, target metrik, dan parameter CatBoost.
#
# Konfigurasi eksperimen
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20
K_FOLD = 5

# Untuk skripsi, 30 sudah cukup untuk ablation. Kalau mau lebih kuat, ganti ke range(1, 101).
MULTI_RS = list(range(1, 31))

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

TARGET_METRIK = 0.85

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
# [LABEL:WARNA_PLOT]
# Bagian ini mengatur warna dan style matplotlib untuk semua grafik output.
#
# Warna plot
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
    "grid.alpha": 0.28,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0B — UTILITAS
# ══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:UTILITAS_SEP]
# Fungsi: Mencetak garis pemisah besar di terminal agar output tiap tahap mudah dibaca.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def sep(teks: str, lebar: int = 92) -> None:
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:UTILITAS_SUB]
# Fungsi: Mencetak subjudul kecil di terminal untuk membedakan subproses dalam satu bagian.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def sub(teks: str, lebar: int = 84) -> None:
    print("\n" + "─" * lebar)
    print(f"  {teks}")
    print("─" * lebar)



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:UTILITAS_SIMPAN_CSV]
# Fungsi: Menyimpan DataFrame hasil audit/evaluasi ke file CSV pada folder outputs/ablation.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def simpan_csv(df: pd.DataFrame, nama_file: str) -> str:
    path = os.path.join(OUTPUT_DIR, nama_file)
    df.to_csv(path, index=False)
    print(f"  [CSV]  -> {path}")
    return path



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:UTILITAS_SIMPAN_PLOT]
# Fungsi: Menyimpan gambar visualisasi matplotlib ke folder outputs/ablation.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def simpan_plot(fig, nama_file: str) -> str:
    path = os.path.join(OUTPUT_DIR, nama_file)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] -> {path}")
    return path



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:UTILITAS_NORMALISASI_TEKS]
# Fungsi: Membersihkan teks kategori dengan strip dan lowercase agar mapping konsisten.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:VALIDASI_TANPA_SKOR_TOTAL]
# Fungsi: Memastikan tidak ada fitur skor total yang masuk ke pipeline, supaya tidak terjadi double reading.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:METRIK_SAFE_ROC_AUC]
# Fungsi: Menghitung ROC-AUC secara aman, mengembalikan NaN jika kelas tidak lengkap.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def safe_roc_auc(y_true, y_prob) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:PREDIKSI_THRESHOLD]
# Fungsi: Mengubah probabilitas P(Layak) menjadi label prediksi berdasarkan threshold.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:METRIK_EVALUASI]
# Fungsi: Menghitung accuracy, precision, recall, F1, ROC-AUC, dan confusion matrix.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:THRESHOLD_TUNING]
# Fungsi: Mencari threshold terbaik berdasarkan F1-score kelas Tidak Layak.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:STATUS_DELTA]
# Fungsi: Memberi status perubahan performa varian terhadap full model.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def status_delta(delta: float, batas_kecil: float = 0.01, batas_sedang: float = 0.03) -> str:
    """
    Delta dihitung sebagai:
        performa_varian - performa_full

    Negatif = performa turun dibanding full.
    Positif = performa naik dibanding full.
    """
    if delta >= batas_kecil:
        return "lebih_baik_dari_full"
    if delta >= -batas_kecil:
        return "setara_full"
    if delta >= -batas_sedang:
        return "turun_ringan"
    return "turun_signifikan"



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:REKOMENDASI_VARIAN]
# Fungsi: Memberi interpretasi apakah varian full, leave-one-out, single, pair, atau three-score penting.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def status_rekomendasi_varian(row: pd.Series) -> str:
    if row["variant_name"] == "FULL_4_SKOR":
        return "MODEL_FINAL_ACUAN"

    # Varian tanpa fitur: jika sama dengan full, artinya skor yang dibuang tidak terlalu penting.
    if row["variant_type"] == "leave_one_out":
        if row["delta_multi_f1_tidak"] >= -0.01 and row["delta_multi_roc_auc"] >= -0.01:
            return "skor_yang_dibuang_berkontribusi_kecil"
        if row["delta_multi_f1_tidak"] < -0.03 or row["delta_multi_roc_auc"] < -0.03:
            return "skor_yang_dibuang_penting"
        return "skor_yang_dibuang_cukup_berpengaruh"

    # Varian single/pair/three dipakai untuk bukti tambahan.
    if row["n_features"] == 1:
        return "model_tunggal_pembanding"
    if row["n_features"] == 2:
        return "kombinasi_dua_skor_pembanding"
    if row["n_features"] == 3:
        return "kombinasi_tiga_skor_pembanding"

    return "pembanding"


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — MAPPING 18 VARIABEL KE 4 SKOR
# ══════════════════════════════════════════════════════════════════════════════

UNKNOWN_SCORE_VALUES = []



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_CAT_SCORE]
# Fungsi: Fungsi umum untuk mengubah kategori teks menjadi skor numerik 0-1.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_TEMPAT_TINGGAL]
# Fungsi: Mapping tempat tinggal ke skor kerentanan hunian.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_tempat_tinggal(v: Any) -> float:
    return cat_score(v, {
        "milik sendiri": 0.0,
        "menyewa": 0.5,
        "menumpang": 1.0,
    }, "tempat tinggal")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_ATAP]
# Fungsi: Mapping kualitas atap ke skor kerentanan hunian.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_atap(v: Any) -> float:
    return cat_score(v, {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
    }, "atap")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_DINDING]
# Fungsi: Mapping jenis/kualitas dinding ke skor kerentanan hunian.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_dinding(v: Any) -> float:
    return cat_score(v, {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
    }, "dinding")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_DINDING_KESELURUHAN]
# Fungsi: Mapping kondisi dinding keseluruhan ke skor kerentanan hunian.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_dinding_keseluruhan(v: Any) -> float:
    return cat_score(v, {
        "beton": 0.0,
        "plester": 1.0,
    }, "dinding keseluruhan")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_LANTAI]
# Fungsi: Mapping jenis lantai ke skor kerentanan hunian.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_lantai(v: Any) -> float:
    return cat_score(v, {
        "keramik": 0.0,
        "semen": 1.0,
    }, "lantai")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_BAHAN_BAKAR]
# Fungsi: Mapping bahan bakar memasak ke skor kemampuan dasar.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_bahan_bakar(v: Any) -> float:
    return cat_score(v, {
        "gas 3 kg": 0.5,
        "kayu bakar": 1.0,
    }, "bahan bakar memasak sehari hari", default=0.5)



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_LISTRIK]
# Fungsi: Mapping konsumsi listrik ke skor kondisi hunian.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_IYA_TIDAK]
# Fungsi: Mapping jawaban iya/tidak untuk indikator kemampuan ekonomi.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_tidak_mampu(v: Any, feature: str) -> float:
    return cat_score(v, {
        "iya": 0.0,
        "tidak": 1.0,
    }, feature)



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_FREKUENSI_MAKAN]
# Fungsi: Mapping frekuensi makan harian ke skor kemampuan dasar.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_ASET]
# Fungsi: Mapping kepemilikan aset kendaraan, tidak punya aset berarti lebih rentan.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_punya_aset(v: Any, feature: str) -> float:
    return map_tidak_mampu(v, feature)



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_JUMLAH_KENDERAAN]
# Fungsi: Mapping jumlah kendaraan ke skor aset kendaraan.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_KEGUNAAN_KENDERAAN]
# Fungsi: Mapping kegunaan kendaraan ke skor aset kendaraan.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_kegunaan_kenderaan(v: Any) -> float:
    return cat_score(v, {
        "tidak punya kenderaan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }, "kegunaan kenderaan")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_PENDIDIKAN]
# Fungsi: Mapping pendidikan tertinggi ke skor pendidikan-pekerjaan.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def map_pendidikan(v: Any) -> float:
    return cat_score(v, {
        "sd": 1.0,
        "smp": 0.667,
        "sma": 0.333,
        "smk": 0.333,
        "d3": 0.0,
        "s1": 0.0,
    }, "pendidikan tertinggi")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:MAPPING_PEKERJAAN]
# Fungsi: Mapping kategori pekerjaan ke skor pendidikan-pekerjaan.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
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
                    "weighted_component_score_0_1": comp_score * bobot,
                    "weighted_component_score_0_100": comp_score * bobot * 100,
                    "n_components": n_components,
                })

            score_values.append(round(float(np.mean(component_scores)) * 100, 4))

        df[score_name] = score_values

    pastikan_tanpa_skor_total(df, SCORE_FEATURES)
    return df, pd.DataFrame(detail_rows), pd.DataFrame(mapping_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — LOAD DATA DAN CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_score_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — LOAD DATA, CLEANING, DAN PEMBENTUKAN 4 SKOR")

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
    # Ini memastikan ablation memakai mapping kategori yang sama dengan training terbaru.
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
        "A0_audit_kategori_aktual_dataset.csv",
    )

    missing_df = df_raw.isna().sum().reset_index()
    missing_df.columns = ["kolom", "jumlah_missing"]
    missing_df["pct_missing"] = (missing_df["jumlah_missing"] / len(df_raw) * 100).round(4)
    simpan_csv(missing_df, "A0_missing_value.csv")

    duplicate_count = int(df_raw.duplicated().sum())
    df_raw[df_raw.duplicated()].to_csv(os.path.join(OUTPUT_DIR, "A0_data_duplikat_dihapus.csv"), index=False)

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
    simpan_csv(constant_df, "A0_kolom_konstan.csv")

    df_clean = df_raw.drop(columns=[c for c in REMOVED_LEAKAGE_COLS + REMOVED_CONSTANT_COLS if c in df_raw.columns])

    missing_18 = [c for c in RAW_18_FEATURES if c not in df_clean.columns]
    if missing_18:
        raise RuntimeError("Kolom 18 variabel bersih tidak ditemukan: " + str(missing_18))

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

    if not grouping_ok:
        raise RuntimeError(
            "Grouping 18 variabel ke 4 skor belum lengkap.\n"
            f"Missing: {missing_from_score}\n"
            f"Extra: {extra_in_score}\n"
            f"Duplicated: {duplicated_in_score}"
        )

    df_score, detail_score_df, mapping_score_df = buat_4_skor(df_clean)

    unknown_df = pd.DataFrame(UNKNOWN_SCORE_VALUES).drop_duplicates()
    simpan_csv(unknown_df, "A0_unknown_values_mapping_skor.csv")
    simpan_csv(mapping_score_df, "A0_mapping_komponen_4_skor.csv")
    simpan_csv(detail_score_df, "A0_detail_perhitungan_4_skor.csv")
    simpan_csv(df_score[SCORE_FEATURES + [TARGET_COL]], "A0_dataset_4_skor_final.csv")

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
    simpan_csv(pipeline_audit, "A0_pipeline_audit.csv")

    print(f"\n  Dataset awal                   : {n_awal} baris × {n_cols_awal} kolom")
    print(f"  Duplikasi dihapus              : {duplicate_count}")
    print(f"  Data setelah hapus duplikasi   : {n_after_dup}")
    print(f"  Kolom leakage dibuang          : {REMOVED_LEAKAGE_COLS}")
    print(f"  Kolom konstan dibuang          : {REMOVED_CONSTANT_COLS}")
    print(f"  Sisa variabel bersih           : {len(RAW_18_FEATURES)}")
    print(f"  Fitur model final              : {SCORE_FEATURES}")
    print(f"  Grouping 18 variabel lengkap   : {grouping_ok}")
    print(f"  Unknown mapping values         : {len(unknown_df)}")

    return df_raw, df_clean, df_score, detail_score_df, mapping_score_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — VARIAN ABLATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_ablation_variants() -> pd.DataFrame:
    """
    Membuat seluruh kombinasi non-kosong dari 4 skor:
        4C1 + 4C2 + 4C3 + 4C4 = 15 varian.
    """
    rows = []

    full_tuple = tuple(SCORE_FEATURES)

    for r in range(1, len(SCORE_FEATURES) + 1):
        for combo in itertools.combinations(SCORE_FEATURES, r):
            combo = tuple(combo)
            removed = [f for f in SCORE_FEATURES if f not in combo]

            if combo == full_tuple:
                variant_name = "FULL_4_SKOR"
                variant_type = "full"
            elif len(combo) == 3:
                variant_name = "TANPA_" + removed[0].replace("skor_", "").upper()
                variant_type = "leave_one_out"
            elif len(combo) == 1:
                variant_name = "HANYA_" + combo[0].replace("skor_", "").upper()
                variant_type = "single_score"
            elif len(combo) == 2:
                variant_name = "DUA_SKOR__" + "__".join([x.replace("skor_", "").upper() for x in combo])
                variant_type = "pairwise"
            else:
                variant_name = "TIGA_SKOR__" + "__".join([x.replace("skor_", "").upper() for x in combo])
                variant_type = "three_score"

            rows.append({
                "variant_name": variant_name,
                "variant_type": variant_type,
                "n_features": len(combo),
                "features_used": list(combo),
                "features_used_str": " | ".join(combo),
                "features_removed": removed,
                "features_removed_str": " | ".join(removed),
            })

    out = pd.DataFrame(rows)

    # Urutkan agar full dan leave-one-out tampil dulu.
    type_order = {
        "full": 0,
        "leave_one_out": 1,
        "three_score": 2,
        "pairwise": 3,
        "single_score": 4,
    }
    out["type_order"] = out["variant_type"].map(type_order)
    out = out.sort_values(["type_order", "variant_name"]).reset_index(drop=True)
    out = out.drop(columns=["type_order"])

    simpan_csv(out.drop(columns=["features_used", "features_removed"]), "A1_daftar_varian_ablation.csv")

    print("\n  Daftar varian ablation:")
    print(out[["variant_name", "variant_type", "n_features", "features_used_str", "features_removed_str"]].to_string(index=False))

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — TRAIN DAN EVALUASI VARIAN
# ══════════════════════════════════════════════════════════════════════════════

def train_eval_variant(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    features: List[str],
    random_state: int,
) -> Dict[str, Any]:
    """
    Train CatBoost untuk satu varian fitur.
    Threshold tuning dilakukan di validation internal untuk optimasi F1 Tidak Layak.
    """
    X_train_v = X_train[features].copy()
    X_test_v = X_test[features].copy()

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_v,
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
    best_thr, best_val_f1, thr_df = tune_threshold_f1_tidak(y_val, prob_val)

    prob_train = model.predict_proba(Pool(X_train_v, y_train))[:, 1]
    prob_test = model.predict_proba(Pool(X_test_v, y_test))[:, 1]

    pred_train = pred_from_threshold(prob_train, best_thr)
    pred_test = pred_from_threshold(prob_test, best_thr)

    train_m = hitung_metrik(y_train, pred_train, prob_train)
    test_m = hitung_metrik(y_test, pred_test, prob_test)

    best_score = model.get_best_score()
    best_val_f1_catboost = np.nan
    if isinstance(best_score, dict):
        best_val_f1_catboost = best_score.get("validation", {}).get("F1", np.nan)

    return {
        "model": model,
        "threshold": best_thr,
        "best_val_f1_tidak": best_val_f1,
        "best_val_f1_catboost": best_val_f1_catboost,
        "best_iteration": model.get_best_iteration(),
        "train_metrics": train_m,
        "test_metrics": test_m,
        "gap_accuracy": train_m["accuracy"] - test_m["accuracy"],
        "gap_f1_tidak": train_m["f1_tidak"] - test_m["f1_tidak"],
        "gap_roc_auc": train_m["roc_auc"] - test_m["roc_auc"],
        "threshold_df": thr_df,
    }



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:ROW_HASIL_EVALUASI]
# Fungsi: Mengubah hasil evaluasi satu varian menjadi satu baris tabel hasil.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def result_row_from_eval(
    variant_info: pd.Series,
    eval_result: Dict[str, Any],
    scope: str,
    fold: int = None,
    random_state: int = None,
) -> Dict[str, Any]:
    row = {
        "scope": scope,
        "variant_name": variant_info["variant_name"],
        "variant_type": variant_info["variant_type"],
        "n_features": int(variant_info["n_features"]),
        "features_used": variant_info["features_used_str"],
        "features_removed": variant_info["features_removed_str"],
        "fold": fold,
        "random_state": random_state,
        "threshold": eval_result["threshold"],
        "best_val_f1_tidak": eval_result["best_val_f1_tidak"],
        "best_val_f1_catboost": eval_result["best_val_f1_catboost"],
        "best_iteration": eval_result["best_iteration"],
    }

    for k, v in eval_result["test_metrics"].items():
        row[f"test_{k}"] = v

    for k, v in eval_result["train_metrics"].items():
        row[f"train_{k}"] = v

    row["gap_accuracy"] = eval_result["gap_accuracy"]
    row["gap_f1_tidak"] = eval_result["gap_f1_tidak"]
    row["gap_roc_auc"] = eval_result["gap_roc_auc"]

    return row


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — HOLD-OUT, K-FOLD, MULTI-RS
# ══════════════════════════════════════════════════════════════════════════════

def run_holdout_ablation(X: pd.DataFrame, y: pd.Series, variants_df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 2 — HOLD-OUT ABLATION RS=42")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    rows = []
    print(f"\n  {'Variant':<42} {'nF':>3} {'Thr':>5} {'Acc':>7} {'F1 Tdk':>8} {'AUC':>8} {'Gap F1':>8}")
    print("  " + "-" * 92)

    for _, vrow in variants_df.iterrows():
        features = list(vrow["features_used"])
        res = train_eval_variant(X_train, y_train, X_test, y_test, features, RANDOM_STATE)
        row = result_row_from_eval(vrow, res, scope="holdout", random_state=RANDOM_STATE)
        rows.append(row)

        print(
            f"  {vrow['variant_name']:<42} {len(features):>3} {res['threshold']:>5.2f} "
            f"{res['test_metrics']['accuracy']:>7.4f} {res['test_metrics']['f1_tidak']:>8.4f} "
            f"{res['test_metrics']['roc_auc']:>8.4f} {res['gap_f1_tidak']:>+8.4f}"
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(["test_f1_tidak", "test_roc_auc", "test_accuracy"], ascending=False).reset_index(drop=True)
    simpan_csv(out, "A2_holdout_ablation_results.csv")

    # Classification report untuk full model.
    full_variant = variants_df[variants_df["variant_name"] == "FULL_4_SKOR"].iloc[0]
    full_res = train_eval_variant(X_train, y_train, X_test, y_test, list(full_variant["features_used"]), RANDOM_STATE)
    full_prob = full_res["model"].predict_proba(Pool(X_test[list(full_variant["features_used"])]))[:, 1]
    full_pred = pred_from_threshold(full_prob, full_res["threshold"])
    report_text = classification_report(
        y_test,
        full_pred,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )
    with open(os.path.join(OUTPUT_DIR, "A2_classification_report_full_4skor_holdout.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    return out


def run_kfold_ablation(X: pd.DataFrame, y: pd.Series, variants_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 3 — K-FOLD ABLATION")

    skf = StratifiedKFold(n_splits=K_FOLD, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    print(f"\n  K-Fold: {K_FOLD} fold × {len(variants_df)} varian")
    print(f"  {'Fold':>4} {'Variant':<42} {'Acc':>7} {'F1 Tdk':>8} {'AUC':>8}")

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

        for _, vrow in variants_df.iterrows():
            features = list(vrow["features_used"])
            res = train_eval_variant(X_train, y_train, X_test, y_test, features, RANDOM_STATE + fold)
            row = result_row_from_eval(vrow, res, scope="kfold", fold=fold, random_state=RANDOM_STATE + fold)
            rows.append(row)

            print(
                f"  {fold:>4} {vrow['variant_name']:<42} "
                f"{res['test_metrics']['accuracy']:>7.4f} {res['test_metrics']['f1_tidak']:>8.4f} "
                f"{res['test_metrics']['roc_auc']:>8.4f}"
            )

    detail = pd.DataFrame(rows)
    simpan_csv(detail, "A3_kfold_ablation_detail.csv")

    agg = aggregate_results(detail, group_cols=["variant_name", "variant_type", "n_features", "features_used", "features_removed"], prefix="kfold")
    simpan_csv(agg, "A3_kfold_ablation_agregat.csv")

    return detail, agg


def run_multi_rs_ablation(X: pd.DataFrame, y: pd.Series, variants_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 4 — MULTI-RANDOM-STATE ABLATION")

    rows = []
    total_job = len(MULTI_RS) * len(variants_df)
    job = 0

    print(f"\n  Multi-RS: {len(MULTI_RS)} random state × {len(variants_df)} varian = {total_job} training")
    print("  Kalau laptop mulai berdoa, itu normal. Kita meminta 450-an model kecil, bukan membuat mie instan.")

    print(f"\n  {'RS':>4} {'Variant':<42} {'Acc':>7} {'F1 Tdk':>8} {'AUC':>8} {'Thr':>5}")

    for rs in MULTI_RS:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=rs,
            stratify=y,
        )

        for _, vrow in variants_df.iterrows():
            job += 1
            features = list(vrow["features_used"])
            res = train_eval_variant(X_train, y_train, X_test, y_test, features, rs)
            row = result_row_from_eval(vrow, res, scope="multi_rs", random_state=rs)
            rows.append(row)

            print(
                f"  {rs:>4} {vrow['variant_name']:<42} "
                f"{res['test_metrics']['accuracy']:>7.4f} {res['test_metrics']['f1_tidak']:>8.4f} "
                f"{res['test_metrics']['roc_auc']:>8.4f} {res['threshold']:>5.2f}"
            )

    detail = pd.DataFrame(rows)
    simpan_csv(detail, "A4_multi_rs_ablation_detail.csv")

    agg = aggregate_results(detail, group_cols=["variant_name", "variant_type", "n_features", "features_used", "features_removed"], prefix="multi")
    simpan_csv(agg, "A4_multi_rs_ablation_agregat.csv")

    return detail, agg


def aggregate_results(detail_df: pd.DataFrame, group_cols: List[str], prefix: str) -> pd.DataFrame:
    metrics = [
        "test_accuracy",
        "test_precision_tidak",
        "test_recall_tidak",
        "test_f1_tidak",
        "test_roc_auc",
        "test_f1_macro",
        "test_f1_weighted",
        "gap_accuracy",
        "gap_f1_tidak",
        "gap_roc_auc",
        "threshold",
    ]

    rows = []
    for keys, part in detail_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_cols, keys))
        row[f"{prefix}_n_runs"] = len(part)

        for m in metrics:
            vals = pd.to_numeric(part[m], errors="coerce")
            row[f"{prefix}_{m}_mean"] = float(vals.mean())
            row[f"{prefix}_{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{prefix}_{m}_min"] = float(vals.min())
            row[f"{prefix}_{m}_max"] = float(vals.max())

        rows.append(row)

    out = pd.DataFrame(rows)

    sort_col = f"{prefix}_test_f1_tidak_mean"
    out = out.sort_values([sort_col, f"{prefix}_test_roc_auc_mean", f"{prefix}_test_accuracy_mean"], ascending=False).reset_index(drop=True)
    out[f"{prefix}_rank_f1_tidak"] = np.arange(1, len(out) + 1)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — DELTA, RANKING, DAN REKOMENDASI
# ══════════════════════════════════════════════════════════════════════════════

def build_final_comparison(holdout_df, kfold_agg, multi_agg) -> pd.DataFrame:
    sep("BAGIAN 5 — DELTA TERHADAP FULL MODEL DAN RANKING FINAL")

    h_cols = [
        "variant_name",
        "test_accuracy",
        "test_f1_tidak",
        "test_roc_auc",
        "test_precision_tidak",
        "test_recall_tidak",
        "gap_accuracy",
        "gap_f1_tidak",
        "gap_roc_auc",
        "threshold",
    ]

    hold = holdout_df[h_cols].copy()
    hold = hold.rename(columns={c: f"holdout_{c}" for c in hold.columns if c != "variant_name"})

    merged = hold.merge(
        kfold_agg,
        on="variant_name",
        how="left",
        suffixes=("", "_kfold"),
    )

    merged = merged.merge(
        multi_agg,
        on=["variant_name", "variant_type", "n_features", "features_used", "features_removed"],
        how="left",
        suffixes=("", "_multi"),
    )

    full = merged[merged["variant_name"] == "FULL_4_SKOR"]
    if full.empty:
        raise RuntimeError("FULL_4_SKOR tidak ditemukan dalam hasil ablation.")

    full = full.iloc[0]

    delta_metrics = [
        ("holdout_test_accuracy", "holdout_accuracy"),
        ("holdout_test_f1_tidak", "holdout_f1_tidak"),
        ("holdout_test_roc_auc", "holdout_roc_auc"),
        ("kfold_test_accuracy_mean", "kfold_accuracy"),
        ("kfold_test_f1_tidak_mean", "kfold_f1_tidak"),
        ("kfold_test_roc_auc_mean", "kfold_roc_auc"),
        ("multi_test_accuracy_mean", "multi_accuracy"),
        ("multi_test_f1_tidak_mean", "multi_f1_tidak"),
        ("multi_test_roc_auc_mean", "multi_roc_auc"),
    ]

    for col, label in delta_metrics:
        merged[f"delta_{label}"] = merged[col] - full[col]
        merged[f"status_delta_{label}"] = merged[f"delta_{label}"].apply(status_delta)

    # Skor ranking gabungan.
    # F1 Tidak lebih diprioritaskan, lalu AUC, lalu accuracy, lalu penalti std F1.
    merged["final_score"] = (
        0.45 * merged["multi_test_f1_tidak_mean"]
        + 0.25 * merged["multi_test_roc_auc_mean"]
        + 0.20 * merged["multi_test_accuracy_mean"]
        + 0.10 * merged["kfold_test_f1_tidak_mean"]
        - 0.05 * merged["multi_test_f1_tidak_std"].fillna(0)
    )

    merged = merged.sort_values("final_score", ascending=False).reset_index(drop=True)
    merged["final_rank"] = np.arange(1, len(merged) + 1)

    merged["recommendation"] = merged.apply(status_rekomendasi_varian, axis=1)

    # Kolom ringkas untuk dibaca.
    summary_cols = [
        "final_rank",
        "variant_name",
        "variant_type",
        "n_features",
        "features_used",
        "features_removed",
        "holdout_test_accuracy",
        "holdout_test_f1_tidak",
        "holdout_test_roc_auc",
        "kfold_test_accuracy_mean",
        "kfold_test_accuracy_std",
        "kfold_test_f1_tidak_mean",
        "kfold_test_f1_tidak_std",
        "kfold_test_roc_auc_mean",
        "kfold_test_roc_auc_std",
        "multi_test_accuracy_mean",
        "multi_test_accuracy_std",
        "multi_test_f1_tidak_mean",
        "multi_test_f1_tidak_std",
        "multi_test_roc_auc_mean",
        "multi_test_roc_auc_std",
        "delta_multi_f1_tidak",
        "delta_multi_roc_auc",
        "delta_multi_accuracy",
        "recommendation",
        "final_score",
    ]

    comparison = merged[summary_cols].copy()
    simpan_csv(comparison, "A5_final_ablation_comparison.csv")

    print("\n  Ranking final ablation:")
    print(comparison.head(15).round(4).to_string(index=False))

    return comparison


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — PLOT
# ══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:PLOT_HOLDOUT]
# Fungsi: Membuat grafik perbandingan F1 Tidak Layak pada hasil hold-out.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def plot_holdout_comparison(holdout_df: pd.DataFrame):
    df = holdout_df.copy()
    # Fokuskan ke full + leave-one-out + single score agar grafik tidak seperti pasar malam.
    focus = df[df["variant_type"].isin(["full", "leave_one_out", "single_score"])].copy()
    focus = focus.sort_values("test_f1_tidak", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = [
        C["hijau"] if v == "FULL_4_SKOR" else C["oranye"] if t == "leave_one_out" else C["biru"]
        for v, t in zip(focus["variant_name"], focus["variant_type"])
    ]
    bars = ax.barh(focus["variant_name"], focus["test_f1_tidak"], color=colors, edgecolor="white")
    ax.axvline(TARGET_METRIK, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIK:.2f}")
    ax.set_title("Ablation Hold-out — F1 Tidak Layak", fontweight="bold")
    ax.set_xlabel("F1 Tidak Layak")
    ax.set_xlim(0, 1.05)
    ax.legend()

    for bar, v in zip(bars, focus["test_f1_tidak"]):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontweight="bold", fontsize=8)

    fig.tight_layout()
    simpan_plot(fig, "A2_holdout_f1_tidak_comparison.png")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:PLOT_MULTI_RS]
# Fungsi: Membuat visualisasi ringkasan Multi-RS, leave-one-out, dan single-score.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def plot_multi_comparison(comparison_df: pd.DataFrame):
    focus = comparison_df[comparison_df["variant_type"].isin(["full", "leave_one_out", "single_score"])].copy()
    focus = focus.sort_values("multi_test_f1_tidak_mean", ascending=True)

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    colors = [
        C["hijau"] if v == "FULL_4_SKOR" else C["oranye"] if t == "leave_one_out" else C["biru"]
        for v, t in zip(focus["variant_name"], focus["variant_type"])
    ]
    ax1.barh(focus["variant_name"], focus["multi_test_f1_tidak_mean"], xerr=focus["multi_test_f1_tidak_std"], color=colors, edgecolor="white")
    ax1.axvline(TARGET_METRIK, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIK:.2f}")
    ax1.set_title("Multi-RS — Mean F1 Tidak Layak ± Std", fontweight="bold")
    ax1.set_xlabel("Mean F1 Tidak Layak")
    ax1.set_xlim(0, 1.05)
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    focus2 = focus.sort_values("multi_test_roc_auc_mean", ascending=True)
    ax2.barh(focus2["variant_name"], focus2["multi_test_roc_auc_mean"], xerr=focus2["multi_test_roc_auc_std"], color=colors, edgecolor="white")
    ax2.axvline(TARGET_METRIK, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIK:.2f}")
    ax2.set_title("Multi-RS — Mean ROC-AUC ± Std", fontweight="bold")
    ax2.set_xlabel("Mean ROC-AUC")
    ax2.set_xlim(0, 1.05)
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    loo = comparison_df[comparison_df["variant_type"] == "leave_one_out"].copy()
    loo = loo.sort_values("delta_multi_f1_tidak")
    colors_delta = [C["merah"] if v < -0.01 else C["hijau"] if v > 0.01 else C["oranye"] for v in loo["delta_multi_f1_tidak"]]
    ax3.barh(loo["features_removed"], loo["delta_multi_f1_tidak"], color=colors_delta, edgecolor="white")
    ax3.axvline(0, color="black", linewidth=1)
    ax3.set_title("Dampak Menghapus Satu Skor — Delta F1 Tidak", fontweight="bold")
    ax3.set_xlabel("Delta F1 Tidak terhadap Full Model")
    for i, v in enumerate(loo["delta_multi_f1_tidak"]):
        ax3.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.4f}", va="center",
                 ha="left" if v >= 0 else "right", fontweight="bold", fontsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    single = comparison_df[comparison_df["variant_type"] == "single_score"].copy()
    single = single.sort_values("multi_test_f1_tidak_mean", ascending=True)
    ax4.barh(single["features_used"], single["multi_test_f1_tidak_mean"], color=C["ungu"], edgecolor="white")
    ax4.axvline(TARGET_METRIK, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIK:.2f}")
    ax4.set_title("Kekuatan Setiap Skor Jika Berdiri Sendiri", fontweight="bold")
    ax4.set_xlabel("Mean F1 Tidak Layak")
    ax4.set_xlim(0, 1.05)
    ax4.legend(fontsize=8)

    fig.suptitle("Ablation Test Final 4 Skor — Ringkasan Visual", fontsize=14, fontweight="bold")
    simpan_plot(fig, "A5_ablation_summary_visual.png")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:PLOT_RANKING]
# Fungsi: Membuat grafik ranking semua varian berdasarkan final score.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def plot_all_variant_ranking(comparison_df: pd.DataFrame):
    df = comparison_df.sort_values("final_score", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(13, 8))
    colors = [
        C["hijau"] if t == "full" else C["oranye"] if t == "leave_one_out" else C["biru"] if t == "single_score" else C["ungu"]
        for t in df["variant_type"]
    ]
    ax.barh(df["variant_name"], df["final_score"], color=colors, edgecolor="white")
    ax.set_title("Ranking Semua Varian Ablation Berdasarkan Final Score", fontweight="bold")
    ax.set_xlabel("Final Score")
    max_v = max(df["final_score"].max(), 1e-9)
    for i, v in enumerate(df["final_score"]):
        ax.text(v + max_v * 0.01, i, f"{v:.4f}", va="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, "A6_all_variant_ranking.png")



# ─────────────────────────────────────────────────────────────────────────────
# [LABEL:PLOT_HEATMAP]
# Fungsi: Membuat heatmap metrik Multi-RS semua varian ablation.
# Catatan: blok ini hanya label/komentar, tidak mengubah logika program.
# ─────────────────────────────────────────────────────────────────────────────
def plot_heatmap_metric(comparison_df: pd.DataFrame):
    df = comparison_df.sort_values("final_rank").copy()
    metrics = [
        "multi_test_accuracy_mean",
        "multi_test_f1_tidak_mean",
        "multi_test_roc_auc_mean",
        "multi_test_f1_tidak_std",
    ]
    matrix = df[metrics].to_numpy()

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn")
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["variant_name"])
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["Acc Mean", "F1 Tidak Mean", "AUC Mean", "F1 Std"])
    ax.set_title("Heatmap Metrik Multi-RS Semua Varian", fontweight="bold")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=7, fontweight="bold")

    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    simpan_plot(fig, "A7_heatmap_metric_all_variants.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — RINGKASAN TXT
# ══════════════════════════════════════════════════════════════════════════════

def tulis_ringkasan(
    pipeline_audit: pd.DataFrame,
    variants_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    kfold_agg: pd.DataFrame,
    multi_agg: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> str:
    path = os.path.join(OUTPUT_DIR, "Z_RINGKASAN_ABLATION_FINAL_4SKOR.txt")

    full = comparison_df[comparison_df["variant_name"] == "FULL_4_SKOR"].iloc[0]
    loo = comparison_df[comparison_df["variant_type"] == "leave_one_out"].copy()
    single = comparison_df[comparison_df["variant_type"] == "single_score"].copy()

    loo_sorted = loo.sort_values("delta_multi_f1_tidak")  # paling negatif = paling penting
    single_sorted = single.sort_values("multi_test_f1_tidak_mean", ascending=False)

    most_important_removed = loo_sorted.iloc[0]
    least_impact_removed = loo_sorted.iloc[-1]

    lines = []
    lines.append("RINGKASAN ABLATION TEST FINAL — MODEL CATBOOST 4 SKOR")
    lines.append("=" * 92)
    lines.append("")
    lines.append("A. PIPELINE")
    lines.append("-" * 92)
    lines.append("Model final menggunakan 18 variabel bersih yang dikelompokkan menjadi 4 skor komposit.")
    lines.append("Input model hanya 4 skor, bukan 18 variabel mentah dan bukan 16+4.")
    lines.append("Struktur skor mengikuti training terbaru: konsumsi listrik berada pada skor kondisi hunian.")
    lines.append("Mampu menyekolahkan anak berada pada skor pendidikan-pekerjaan.")
    lines.append("Mapping kategori mengikuti nilai aktual dataset tanpa kategori tambahan.")
    lines.append("Gaji dihapus karena berisiko leakage. Dua kolom konstan juga dihapus.")
    lines.append("Urutan fitur model:")
    for i, feat in enumerate(SCORE_FEATURES, 1):
        lines.append(f"  {i}. {feat}")
    lines.append("")
    lines.append(pipeline_audit.to_string(index=False))
    lines.append("")
    lines.append("B. TUJUAN ABLATION")
    lines.append("-" * 92)
    lines.append("Ablation dilakukan untuk menguji apakah setiap skor komposit memang memberikan kontribusi terhadap performa model.")
    lines.append("SHAP menjelaskan kontribusi fitur yang digunakan model, sedangkan ablation menguji dampak performa jika fitur/skor dihilangkan.")
    lines.append("")
    lines.append("C. FULL MODEL SEBAGAI ACUAN")
    lines.append("-" * 92)
    lines.append(f"Hold-out Accuracy        : {full['holdout_test_accuracy']:.4f}")
    lines.append(f"Hold-out F1 Tidak Layak  : {full['holdout_test_f1_tidak']:.4f}")
    lines.append(f"Hold-out ROC-AUC         : {full['holdout_test_roc_auc']:.4f}")
    lines.append(f"K-Fold Accuracy          : {full['kfold_test_accuracy_mean']:.4f} ± {full['kfold_test_accuracy_std']:.4f}")
    lines.append(f"K-Fold F1 Tidak Layak    : {full['kfold_test_f1_tidak_mean']:.4f} ± {full['kfold_test_f1_tidak_std']:.4f}")
    lines.append(f"K-Fold ROC-AUC           : {full['kfold_test_roc_auc_mean']:.4f} ± {full['kfold_test_roc_auc_std']:.4f}")
    lines.append(f"Multi-RS Accuracy        : {full['multi_test_accuracy_mean']:.4f} ± {full['multi_test_accuracy_std']:.4f}")
    lines.append(f"Multi-RS F1 Tidak Layak  : {full['multi_test_f1_tidak_mean']:.4f} ± {full['multi_test_f1_tidak_std']:.4f}")
    lines.append(f"Multi-RS ROC-AUC         : {full['multi_test_roc_auc_mean']:.4f} ± {full['multi_test_roc_auc_std']:.4f}")
    lines.append("")
    lines.append("D. DAMPAK MENGHAPUS SATU SKOR")
    lines.append("-" * 92)
    for _, row in loo.sort_values("delta_multi_f1_tidak").iterrows():
        removed = row["features_removed"]
        lines.append(
            f"Hapus {removed:<32} | ΔF1 Tidak={row['delta_multi_f1_tidak']:+.4f} | "
            f"ΔAUC={row['delta_multi_roc_auc']:+.4f} | ΔAcc={row['delta_multi_accuracy']:+.4f} | "
            f"{row['recommendation']}"
        )
    lines.append("")
    lines.append("E. KEKUATAN SKOR JIKA BERDIRI SENDIRI")
    lines.append("-" * 92)
    for _, row in single_sorted.iterrows():
        lines.append(
            f"{row['features_used']:<32} | F1 Tidak={row['multi_test_f1_tidak_mean']:.4f} ± {row['multi_test_f1_tidak_std']:.4f} | "
            f"AUC={row['multi_test_roc_auc_mean']:.4f}"
        )
    lines.append("")
    lines.append("F. RANKING SEMUA VARIAN")
    lines.append("-" * 92)
    for _, row in comparison_df.sort_values("final_rank").iterrows():
        lines.append(
            f"{int(row['final_rank']):>2}. {row['variant_name']:<44} | "
            f"F1={row['multi_test_f1_tidak_mean']:.4f} | AUC={row['multi_test_roc_auc_mean']:.4f} | "
            f"Acc={row['multi_test_accuracy_mean']:.4f} | {row['recommendation']}"
        )
    lines.append("")
    lines.append("G. KESIMPULAN ABLATION")
    lines.append("-" * 92)
    lines.append(
        f"Skor yang paling penting berdasarkan penurunan F1 saat dihapus adalah: {most_important_removed['features_removed']} "
        f"(ΔF1 Tidak={most_important_removed['delta_multi_f1_tidak']:+.4f})."
    )
    lines.append(
        f"Skor dengan dampak penghapusan paling kecil adalah: {least_impact_removed['features_removed']} "
        f"(ΔF1 Tidak={least_impact_removed['delta_multi_f1_tidak']:+.4f})."
    )
    lines.append(
        "Jika full model tetap berada pada peringkat atas atau memiliki keseimbangan terbaik antara F1, AUC, dan stabilitas, "
        "maka keempat skor dapat dipertahankan sebagai model final."
    )
    lines.append("")
    lines.append("Kalimat aman untuk laporan:")
    lines.append(
        "Berdasarkan ablation test, model full 4 skor digunakan sebagai model final karena mempertahankan seluruh dimensi "
        "sosial-ekonomi yang dirancang secara konseptual. Penghapusan skor tertentu dapat menurunkan performa atau "
        "mengurangi kelengkapan interpretasi model, sehingga keempat skor tetap dipertahankan untuk menjaga keseimbangan "
        "antara performa prediksi dan keterjelasan indikator."
    )

    text = "\n".join(lines)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print("\n" + text)
    print(f"\n  [TXT] -> {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI — ABLATION TEST FINAL 4 SKOR")

    print(f"""
  Dataset          : {FILE_PATH}
  Output folder    : {OUTPUT_DIR}
  Target           : {TARGET_COL}
  Fitur final      : {SCORE_FEATURES}
  K-Fold           : {K_FOLD}
  Multi-RS         : {len(MULTI_RS)} random state ({MULTI_RS[0]} sampai {MULTI_RS[-1]})
  Total varian     : 15 kombinasi non-kosong dari 4 skor

  Catatan:
    Ablation ini mengevaluasi semua kombinasi 4 skor.
    Full model tetap menjadi acuan, bukan otomatis dibuang hanya karena satu varian terlihat naik sedikit.
    Kita sedang membuat skripsi, bukan judi fitur.
""")

    # [LABEL:MAIN_01_LOAD_CLEANING]
    # Menjalankan load dataset, cleaning, audit pipeline, dan pembentukan 4 skor.
    df_raw, df_clean, df_score, detail_score_df, mapping_score_df = load_clean_score_dataset()

    # [LABEL:MAIN_02_SIAPKAN_X_Y]
    # Menentukan X sebagai 4 skor komposit dan y sebagai target kelayakan.
    X = df_score[SCORE_FEATURES].copy()
    y = df_score[TARGET_COL].map(LABEL_MAP).copy()

    if y.isnull().any():
        raise ValueError("Target mengandung nilai tidak dikenal: " + str(df_score[TARGET_COL].unique().tolist()))

    # [LABEL:MAIN_03_GENERATE_VARIAN]
    # Membuat 15 varian kombinasi fitur untuk ablation test.
    variants_df = generate_ablation_variants()

    # [LABEL:MAIN_04_HOLDOUT]
    # Menguji seluruh varian pada hold-out random state 42.
    holdout_df = run_holdout_ablation(X, y, variants_df)
    # [LABEL:MAIN_05_KFOLD]
    # Menguji seluruh varian menggunakan Stratified K-Fold.
    kfold_detail, kfold_agg = run_kfold_ablation(X, y, variants_df)
    # [LABEL:MAIN_06_MULTI_RS]
    # Menguji seluruh varian pada banyak random state untuk melihat kestabilan.
    multi_detail, multi_agg = run_multi_rs_ablation(X, y, variants_df)

    # [LABEL:MAIN_07_COMPARISON]
    # Menggabungkan hasil hold-out, K-Fold, Multi-RS, lalu menghitung delta dan ranking final.
    comparison_df = build_final_comparison(holdout_df, kfold_agg, multi_agg)

    sep("BAGIAN 6 — VISUALISASI ABLATION")

    # [LABEL:MAIN_08_PLOT]
    # Membuat semua visualisasi ablation.
    plot_holdout_comparison(holdout_df)
    plot_multi_comparison(comparison_df)
    plot_all_variant_ranking(comparison_df)
    plot_heatmap_metric(comparison_df)

    # [LABEL:MAIN_09_RINGKASAN]
    # Membuat ringkasan TXT untuk dibaca dan dimasukkan ke laporan.
    ringkasan_path = tulis_ringkasan(
        pipeline_audit=pd.read_csv(os.path.join(OUTPUT_DIR, "A0_pipeline_audit.csv")),
        variants_df=variants_df,
        holdout_df=holdout_df,
        kfold_agg=kfold_agg,
        multi_agg=multi_agg,
        comparison_df=comparison_df,
    )

    # [LABEL:MAIN_10_METADATA]
    # Menyimpan metadata eksperimen ablation dalam file JSON.
    metadata = {
        "script": "test_ablation.py",
        "pipeline_variant": "Ablation update training terbaru: listrik ke hunian, sekolah anak ke pendidikan-pekerjaan, mapping kategori aktual dataset",
        "dataset": FILE_PATH,
        "target_col": TARGET_COL,
        "removed_leakage_cols": REMOVED_LEAKAGE_COLS,
        "removed_constant_cols": REMOVED_CONSTANT_COLS,
        "raw_18_features": RAW_18_FEATURES,
        "score_features_order": SCORE_FEATURES,
        "score_components": {k: [c[0] for c in v] for k, v in SCORE_COMPONENTS.items()},
        "n_variants": int(len(variants_df)),
        "k_fold": K_FOLD,
        "multi_rs": MULTI_RS,
        "cb_params": CB_PARAMS,
        "duration_sec": round(time.time() - start, 2),
    }
    with open(os.path.join(OUTPUT_DIR, "metadata_ablation_final_4skor.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4, default=str)

    sep("SELESAI — ABLATION TEST FINAL 4 SKOR")
    print(f"""
  Output utama:
    - outputs/ablation/A5_final_ablation_comparison.csv
    - outputs/ablation/Z_RINGKASAN_ABLATION_FINAL_4SKOR.txt
    - outputs/ablation/A5_ablation_summary_visual.png
    - outputs/ablation/A6_all_variant_ranking.png
    - outputs/ablation/A7_heatmap_metric_all_variants.png

  Semua output:
    - A0_pipeline_audit.csv
    - A0_mapping_komponen_4_skor.csv
    - A1_daftar_varian_ablation.csv
    - A2_holdout_ablation_results.csv
    - A3_kfold_ablation_detail.csv
    - A3_kfold_ablation_agregat.csv
    - A4_multi_rs_ablation_detail.csv
    - A4_multi_rs_ablation_agregat.csv
    - A5_final_ablation_comparison.csv
    - Z_RINGKASAN_ABLATION_FINAL_4SKOR.txt

  Durasi: {time.time() - start:.2f} detik

  File ringkasan:
    {ringkasan_path}
""")


if __name__ == "__main__":
    main()
