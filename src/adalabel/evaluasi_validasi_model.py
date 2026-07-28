"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    evaluasi_validasi_model_final_4skor.py                  ║
║  Evaluasi dan Validasi Menyeluruh Model CatBoost Final SKTM                 ║
║  Versi Baru: 18 Variabel Bersih → 4 Skor Komposit → CatBoost                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Model final yang dievaluasi:                                                ║
║  - Input model hanya 4 skor komposit                                         ║
║  - 18 variabel mentah hanya menjadi komponen skor                            ║
║  - Tidak ada fitur mentah langsung ke model                                  ║
║  - Tidak ada double reading                                                  ║
║                                                                            ║
║  Cleaning final:                                                             ║
║  - Hapus duplikasi                                                           ║
║  - Hapus gaji                                                                ║
║  - Hapus 2 kolom konstan:                                                    ║
║      gaji untuk makan                                                        ║
║      anggota keluarga penerima beasiswa                                      ║
║                                                                            ║
║  Pembagian skor terbaru mengikuti training terbaru:                          ║
║  1. skor_kemampuan_dasar: 5 variabel                                         ║
║     frekuensi makan, gizi, berobat, bahan bakar, baju                        ║
║                                                                            ║
║  2. skor_pendidikan_pekerjaan: 3 variabel                                    ║
║     pekerjaan, pendidikan, mampu menyekolahkan anak                           ║
║                                                                            ║
║  3. skor_aset_kendaraan: 4 variabel                                          ║
║     mobil, motor, jumlah kenderaan, kegunaan kenderaan                       ║
║                                                                            ║
║  4. skor_kondisi_hunian: 6 variabel                                          ║
║     tempat tinggal, atap, dinding, dinding keseluruhan, lantai, listrik      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Tes keseluruhan yang dijalankan:                                            ║
║  BAGIAN 1 — Audit pipeline dan validasi 18 variabel ke 4 skor                ║
║  BAGIAN 2 — Load model final dan metadata training                           ║
║  BAGIAN 3 — Evaluasi test set default dan threshold tuned                    ║
║  BAGIAN 4 — Baseline DummyClassifier                                         ║
║  BAGIAN 5 — Threshold sensitivity                                            ║
║  BAGIAN 6 — Visualisasi evaluasi utama                                       ║
║  BAGIAN 7 — Stratified K-Fold cross-validation                               ║
║  BAGIAN 8 — Multi-random-state repeated hold-out                             ║
║  BAGIAN 9 — Train-test gap dan indikasi overfitting                          ║
║  BAGIAN 10 — Feature importance dan distribusi skor                          ║
║  BAGIAN 11 — Ringkasan final evaluasi                                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan:                                                                    ║
║      python evaluasi_validasi_model_final_4skor.py                           ║
║                                                                            ║
║  Output:                                                                      ║
║      outputs/evaluasi/                                                       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  LABEL CEPAT UNTUK TES CODING / CTRL+F                                     ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  [LABEL-IMPORT]              Import library dan konfigurasi awal            ║
# ║  [LABEL-PATH]                Lokasi dataset, model, metadata, dan output    ║
# ║  [LABEL-KONFIG-FITUR]        Target, label, 18 variabel, dan 4 skor         ║
# ║  [LABEL-PARAMETER]           Random state, K-Fold, threshold, CatBoost      ║
# ║  [LABEL-UTILITAS]            Fungsi bantuan umum                            ║
# ║  [LABEL-MAPPING-SKOR]        Mapping 18 variabel menjadi skor 0-1           ║
# ║  [LABEL-BUAT-4-SKOR]         Pembentukan empat skor komposit                ║
# ║  [LABEL-PREPARE-DATASET]     Load dataset, cleaning, audit, dan scoring     ║
# ║  [LABEL-LOAD-MODEL]          Load model CatBoost dan metadata training      ║
# ║  [LABEL-EVALUASI-TEST]       Evaluasi train/test dan confusion matrix       ║
# ║  [LABEL-BASELINE]            Perbandingan dengan DummyClassifier            ║
# ║  [LABEL-THRESHOLD]           Threshold sensitivity / tuning                 ║
# ║  [LABEL-VISUALISASI]         Gambar evaluasi utama                          ║
# ║  [LABEL-KFOLD]               Stratified K-Fold Cross Validation             ║
# ║  [LABEL-MULTIRS]             Multi-Random-State Repeated Hold-Out           ║
# ║  [LABEL-GAP]                 Train-Test Gap dan indikasi overfitting        ║
# ║  [LABEL-FI-DISTRIBUSI]       Feature importance dan distribusi skor         ║
# ║  [LABEL-RINGKASAN]           Ringkasan akhir evaluasi                       ║
# ║  [LABEL-MAIN]                Alur eksekusi utama script                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
# Catatan: Label komentar ini hanya untuk navigasi dan penjelasan kode.
# Tidak ada logika, parameter, rumus, threshold, atau proses model yang diubah.


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-IMPORT] Bagian ini memuat import library dan konfigurasi awal.
# BAGIAN 0 — IMPORT DAN KONFIGURASI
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
import matplotlib.gridspec as gridspec

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# [LABEL-PATH] Bagian ini menentukan lokasi dataset, file model, metadata, dan folder output evaluasi.
# Path
# ─────────────────────────────────────────────────────────────────────────────
FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"

MODEL_PATH = os.path.join("models", "catboost_final.cbm")
METADATA_PATH = os.path.join("models", "model_metadata.pkl")
TRAINING_META_PATH = os.path.join("outputs", "training", "pipeline_meta.pkl")

OUTPUT_DIR = os.path.join("outputs", "evaluasi")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# [LABEL-KONFIG-FITUR] Bagian ini mendefinisikan target, label kelas, fitur mentah, fitur yang dihapus, dan 4 skor komposit.
# Konfigurasi target dan fitur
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
REMOVED_CONSTANT_COLS = ["gaji untuk makan", "anggota keluarga penerima beasiswa"]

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

# [LABEL-PARAMETER] Bagian ini mengatur random state, ukuran split, K-Fold, multi-random-state, threshold, dan parameter CatBoost.
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
K_FOLD = 5

# Untuk evaluasi keseluruhan. Kalau laptop lemot, ubah ke range(1, 11).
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
    "verbose": False,
}

TARGET_METRIC = 0.85


# ─────────────────────────────────────────────────────────────────────────────
# [LABEL-PLOT-STYLE] Bagian ini mengatur warna dan tampilan grafik evaluasi.
# Plot style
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
# [LABEL-UTILITAS] Kumpulan fungsi bantuan umum untuk cetak log, simpan plot, threshold, metrik, dan training kecil.
# BAGIAN 0B — UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-SEP] Mencetak garis pemisah besar di terminal agar output proses evaluasi mudah dibaca.
# ─────────────────────────────────────────────────────────────────────────────
def sep(title: str, width: int = 92) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-SUB] Mencetak garis pemisah kecil untuk subbagian output terminal.
# ─────────────────────────────────────────────────────────────────────────────
def sub(title: str, width: int = 84) -> None:
    print("\n" + "─" * width)
    print(f"  {title}")
    print("─" * width)


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-SAVE-PLOT] Menyimpan figure matplotlib ke folder outputs/evaluasi dan menutup figure agar memori tidak penuh.
# ─────────────────────────────────────────────────────────────────────────────
def save_plot(fig, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-NORMALISASI-TEKS] Menormalkan teks kategori menjadi lowercase dan tanpa spasi ekstra agar mapping konsisten.
# ─────────────────────────────────────────────────────────────────────────────
def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-ENSURE-NO-FORBIDDEN-FEATURES] Memastikan tidak ada fitur skor total yang masuk ke model, sehingga model hanya memakai 4 skor komposit.
# ─────────────────────────────────────────────────────────────────────────────
def ensure_no_forbidden_features(cols: List[str]) -> None:
    found = []
    for col in cols:
        c = str(col).lower()
        for forbidden in FORBIDDEN_FEATURES:
            if forbidden in c:
                found.append(col)

    if found:
        raise RuntimeError("Fitur skor total terlarang ditemukan: " + str(sorted(set(found))))


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-PRED-FROM-THRESHOLD] Mengubah probabilitas P(Layak) menjadi kelas prediksi berdasarkan threshold keputusan.
# ─────────────────────────────────────────────────────────────────────────────
def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    return (prob_layak >= threshold).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-SAFE-ROC-AUC] Menghitung ROC-AUC dengan aman, mengembalikan NaN jika perhitungan gagal.
# ─────────────────────────────────────────────────────────────────────────────
def safe_roc_auc(y_true, prob_layak) -> float:
    try:
        return roc_auc_score(y_true, prob_layak)
    except Exception:
        return np.nan


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-SAFE-LOG-LOSS] Menghitung log loss dengan aman untuk probabilitas kelas Layak dan Tidak Layak.
# ─────────────────────────────────────────────────────────────────────────────
def safe_log_loss(y_true, prob_layak) -> float:
    try:
        probs = np.vstack([1 - prob_layak, prob_layak]).T
        return log_loss(y_true, probs, labels=[0, 1])
    except Exception:
        return np.nan


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-SAFE-BRIER] Menghitung Brier score dengan aman untuk mengecek kualitas probabilitas.
# ─────────────────────────────────────────────────────────────────────────────
def safe_brier(y_true, prob_layak) -> float:
    try:
        return brier_score_loss(y_true, prob_layak)
    except Exception:
        return np.nan


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-COMPUTE-METRICS] Menghitung metrik lengkap: accuracy, precision, recall, F1, ROC-AUC, average precision, Brier score, dan log loss.
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, prob_layak) -> Dict[str, float]:
    prob_tidak = 1 - prob_layak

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
        "average_precision_tidak": average_precision_score(y_true, prob_tidak, pos_label=0),
        "brier_score": safe_brier(y_true, prob_layak),
        "log_loss": safe_log_loss(y_true, prob_layak),
    }


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-TUNE-THRESHOLD-F1-TIDAK] Mencari threshold terbaik berdasarkan F1-score kelas Tidak Layak.
# ─────────────────────────────────────────────────────────────────────────────
def tune_threshold_f1_tidak(y_true, prob_layak) -> Tuple[float, float, pd.DataFrame]:
    rows = []
    best_thr = 0.50
    best_f1 = -1.0

    for thr in THRESHOLDS:
        pred = pred_from_threshold(prob_layak, thr)
        metrics = compute_metrics(y_true, pred, prob_layak)
        row = {"threshold": float(thr)}
        row.update(metrics)
        rows.append(row)

        if metrics["f1_tidak"] > best_f1:
            best_f1 = metrics["f1_tidak"]
            best_thr = float(thr)

    return best_thr, best_f1, pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-GET-CM-PARTS] Mengambil bagian-bagian confusion matrix agar mudah dibaca: benar/salah untuk Layak dan Tidak Layak.
# ─────────────────────────────────────────────────────────────────────────────
def get_cm_parts(y_true, y_pred) -> Dict[str, int]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    benar_tidak, salah_tidak_jadi_layak, salah_layak_jadi_tidak, benar_layak = [int(v) for v in cm.ravel()]
    return {
        "benar_tidak_layak": benar_tidak,
        "tidak_layak_salah_jadi_layak": salah_tidak_jadi_layak,
        "layak_salah_jadi_tidak_layak": salah_layak_jadi_tidak,
        "benar_layak": benar_layak,
        "cm": cm,
    }


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-TRAIN-CATBOOST] Melatih CatBoostClassifier menggunakan data train internal dan validasi internal.
# ─────────────────────────────────────────────────────────────────────────────
def train_catboost(X_tr, y_tr, X_val, y_val, random_state: int = RANDOM_STATE) -> CatBoostClassifier:
    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    model = CatBoostClassifier(**params)
    model.fit(Pool(X_tr, y_tr), eval_set=Pool(X_val, y_val), plot=False)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-MAPPING-SKOR] Bagian ini mengubah nilai mentah setiap variabel menjadi skor 0-1.
# BAGIAN 1 — MAPPING 18 VARIABEL KE 4 SKOR
# ══════════════════════════════════════════════════════════════════════════════

UNKNOWN_SCORE_VALUES = []


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-CAT-SCORE] Fungsi umum mapping kategori teks menjadi skor numerik 0-1, sekaligus mencatat nilai yang tidak dikenal.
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
# [FUNGSI-MAP-TEMPAT-TINGGAL] Mapping tempat tinggal menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def map_tempat_tinggal(v: Any) -> float:
    return cat_score(v, {"milik sendiri": 0.0, "menyewa": 0.5, "menumpang": 1.0}, "tempat tinggal")


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-ATAP] Mapping kualitas atap menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def map_atap(v: Any) -> float:
    return cat_score(v, {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
    }, "atap")


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-DINDING] Mapping jenis/kualitas dinding menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def map_dinding(v: Any) -> float:
    return cat_score(v, {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
    }, "dinding")


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-DINDING-KESELURUHAN] Mapping kondisi keseluruhan dinding menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def map_dinding_keseluruhan(v: Any) -> float:
    return cat_score(v, {
        "beton": 0.0,
        "plester": 1.0,
    }, "dinding keseluruhan")


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-LANTAI] Mapping jenis lantai menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def map_lantai(v: Any) -> float:
    return cat_score(v, {
        "keramik": 0.0,
        "semen": 1.0,
    }, "lantai")


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-BAHAN-BAKAR] Mapping bahan bakar memasak menjadi skor kemampuan dasar.
# ─────────────────────────────────────────────────────────────────────────────
def map_bahan_bakar(v: Any) -> float:
    return cat_score(v, {
        "gas 3 kg": 0.5,
        "kayu bakar": 1.0,
    }, "bahan bakar memasak sehari hari", default=0.5)


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-LISTRIK] Mapping konsumsi listrik menjadi skor fasilitas/kondisi hunian.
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
# [FUNGSI-MAP-TIDAK-MAMPU] Mapping jawaban iya/tidak untuk indikator kemampuan, dengan tidak berarti lebih rentan.
# ─────────────────────────────────────────────────────────────────────────────
def map_tidak_mampu(v: Any, feature: str) -> float:
    return cat_score(v, {
        "iya": 0.0,
        "tidak": 1.0,
    }, feature)


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-FREKUENSI-MAKAN] Mapping frekuensi makan menjadi skor kemampuan dasar.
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
# [FUNGSI-MAP-PUNYA-ASET] Mapping kepemilikan aset kendaraan, punya aset bernilai lebih mampu.
# ─────────────────────────────────────────────────────────────────────────────
def map_punya_aset(v: Any, feature: str) -> float:
    return map_tidak_mampu(v, feature)


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-JUMLAH-KENDERAAN] Mapping jumlah kendaraan menjadi skor aset kendaraan.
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
# [FUNGSI-MAP-KEGUNAAN-KENDERAAN] Mapping kegunaan kendaraan menjadi skor aset kendaraan.
# ─────────────────────────────────────────────────────────────────────────────
def map_kegunaan_kenderaan(v: Any) -> float:
    return cat_score(v, {
        "tidak punya kenderaan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }, "kegunaan kenderaan")


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAP-PENDIDIKAN] Mapping pendidikan tertinggi menjadi skor pendidikan.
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
# [FUNGSI-MAP-PEKERJAAN] Mapping kategori pekerjaan menjadi skor stabilitas/kerentanan pekerjaan.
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


# [LABEL-KOMPONEN-SKOR] Struktur ini menentukan komponen pembentuk setiap skor komposit.
# Setiap komponen dimapping ke 0-1, lalu dirata-ratakan dan dikali 100.
SCORE_COMPONENTS = {
    # 1. Kemampuan dasar:
    # Mengukur pemenuhan kebutuhan hidup paling dasar:
    # pangan, kesehatan, bahan bakar memasak, dan sandang.
    "skor_kemampuan_dasar": [
        ("frekuensi makan per hari", map_frekuensi_makan),
        ("mampu beli makan yang bergizi", lambda v: map_tidak_mampu(v, "mampu beli makan yang bergizi")),
        ("mampu berobat", lambda v: map_tidak_mampu(v, "mampu berobat")),
        ("bahan bakar memasak sehari hari", map_bahan_bakar),
        ("mampu beli baju 2x setahun", lambda v: map_tidak_mampu(v, "mampu beli baju 2x setahun")),
    ],

    # 2. Pendidikan dan pekerjaan:
    # Menggambarkan kapasitas pendidikan keluarga dan stabilitas pekerjaan.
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
    # Menilai kualitas fisik rumah dan fasilitas dasar hunian.
    "skor_kondisi_hunian": [
        ("tempat tinggal", map_tempat_tinggal),
        ("atap", map_atap),
        ("dinding", map_dinding),
        ("dinding keseluruhan", map_dinding_keseluruhan),
        ("lantai", map_lantai),
        ("konsumsi listrik", map_listrik),
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-CREATE-4-SCORES] Membentuk 4 skor komposit dari 18 variabel bersih, serta membuat detail dan mapping per komponen.
# ─────────────────────────────────────────────────────────────────────────────
def create_4_scores(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df_input.copy()
    detail_rows = []
    mapping_rows = []

    for score_name, components in SCORE_COMPONENTS.items():
        n_components = len(components)
        weight = 1 / n_components

        for comp_name, _ in components:
            mapping_rows.append({
                "score_feature": score_name,
                "component": comp_name,
                "component_weight": weight,
                "n_components": n_components,
                "direction": "0 = lebih mampu/baik, 1 = lebih rentan/buruk",
            })

        values = []

        for row_pos, (idx, row) in enumerate(df.iterrows()):
            comp_scores = []

            for comp_name, func in components:
                input_value = row.get(comp_name)
                comp_score = float(func(input_value))
                comp_scores.append(comp_score)

                detail_rows.append({
                    "row_index": idx,
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "component": comp_name,
                    "input_value": input_value,
                    "component_score_0_1": comp_score,
                    "component_weight": weight,
                    "weighted_component_score": comp_score * weight,
                    "n_components": n_components,
                })

            values.append(round(float(np.mean(comp_scores)) * 100, 4))

        df[score_name] = values

    return df, pd.DataFrame(detail_rows), pd.DataFrame(mapping_rows)


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-PREPARE-DATASET] Bagian ini mempersiapkan dataset: load, normalisasi, cleaning, audit, dan pembentukan skor.
# BAGIAN 2 — DATA PREPARATION
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-PREPARE-DATASET] Melakukan load dataset, validasi kolom, normalisasi teks, audit data, hapus duplikat, hapus fitur, dan buat 4 skor.
# ─────────────────────────────────────────────────────────────────────────────
def prepare_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — AUDIT PIPELINE DAN PERSIAPAN DATA")

    if not os.path.exists(FILE_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {FILE_PATH}")

    df = pd.read_excel(FILE_PATH)
    n_rows_start = len(df)
    n_cols_start = df.shape[1]

    required = RAW_21_FEATURES + [TARGET_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    # Audit kategori aktual dataset.
    # Ini memastikan mapping evaluasi mengikuti kategori data, bukan kategori tambahan.
    kategori_audit_cols = RAW_21_FEATURES + [TARGET_COL]
    kategori_rows = []
    for col in kategori_audit_cols:
        if col in df.columns:
            for value, count in df[col].value_counts(dropna=False).items():
                kategori_rows.append({
                    "kolom": col,
                    "nilai": value,
                    "jumlah": int(count),
                })

    pd.DataFrame(kategori_rows).to_csv(
        os.path.join(OUTPUT_DIR, "E0_audit_kategori_aktual_dataset.csv"),
        index=False,
    )

    # Missing audit
    missing_df = df.isna().sum().reset_index()
    missing_df.columns = ["kolom", "jumlah_missing"]
    missing_df["pct_missing"] = (missing_df["jumlah_missing"] / len(df) * 100).round(4)
    missing_df.to_csv(os.path.join(OUTPUT_DIR, "E0_missing_value.csv"), index=False)

    # Duplicate audit and removal
    duplicate_count = int(df.duplicated().sum())
    df[df.duplicated()].to_csv(os.path.join(OUTPUT_DIR, "E0_data_duplikat_dihapus.csv"), index=False)

    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    n_rows_after_dup = len(df)

    # Constant audit
    constant_rows = []
    for col in RAW_21_FEATURES:
        nunique = df[col].nunique(dropna=False)
        if nunique <= 1:
            constant_rows.append({
                "kolom": col,
                "n_unique": nunique,
                "nilai_unik": ", ".join(map(str, df[col].dropna().unique().tolist())),
            })
    constant_df = pd.DataFrame(constant_rows)
    constant_df.to_csv(os.path.join(OUTPUT_DIR, "E0_kolom_konstan.csv"), index=False)

    # Drop final removed columns
    df_clean = df.drop(columns=REMOVED_LEAKAGE_COLS + REMOVED_CONSTANT_COLS)

    # Validate 18 raw features exist
    missing_18 = [c for c in RAW_18_FEATURES if c not in df_clean.columns]
    if missing_18:
        raise RuntimeError("Kolom 18 variabel bersih tidak ditemukan: " + str(missing_18))

    # Score grouping audit
    flat_components = []
    for score_name, components in SCORE_COMPONENTS.items():
        for comp_name, _ in components:
            flat_components.append({"score_feature": score_name, "component": comp_name})

    component_df = pd.DataFrame(flat_components)
    component_counts = component_df["component"].value_counts().reset_index()
    component_counts.columns = ["component", "count_in_score_groups"]

    raw18_set = set(RAW_18_FEATURES)
    comp_set = set(component_df["component"])

    missing_from_score = sorted(raw18_set - comp_set)
    extra_in_score = sorted(comp_set - raw18_set)
    duplicated_in_score = sorted(component_counts.loc[component_counts["count_in_score_groups"] > 1, "component"].tolist())

    score_audit = pd.DataFrame([{
        "n_rows_start": n_rows_start,
        "n_cols_start": n_cols_start,
        "duplicate_count_removed": duplicate_count,
        "n_rows_after_duplicate_removal": n_rows_after_dup,
        "removed_leakage_cols": ", ".join(REMOVED_LEAKAGE_COLS),
        "removed_constant_cols": ", ".join(REMOVED_CONSTANT_COLS),
        "n_raw_features_after_cleaning": len(RAW_18_FEATURES),
        "n_score_features": len(SCORE_FEATURES),
        "missing_components_from_18_features": ", ".join(missing_from_score),
        "extra_components_not_in_18_features": ", ".join(extra_in_score),
        "duplicated_components_in_score_groups": ", ".join(duplicated_in_score),
        "is_18_variable_grouping_complete": len(missing_from_score) == 0 and len(extra_in_score) == 0 and len(duplicated_in_score) == 0,
    }])
    score_audit.to_csv(os.path.join(OUTPUT_DIR, "E0_pipeline_audit.csv"), index=False)

    df_score, detail_score_df, mapping_score_df = create_4_scores(df_clean)

    detail_score_df.to_csv(os.path.join(OUTPUT_DIR, "E0_detail_perhitungan_4_skor.csv"), index=False)
    mapping_score_df.to_csv(os.path.join(OUTPUT_DIR, "E0_mapping_komponen_4_skor.csv"), index=False)

    unknown_df = pd.DataFrame(UNKNOWN_SCORE_VALUES).drop_duplicates()
    unknown_df.to_csv(os.path.join(OUTPUT_DIR, "E0_unknown_values_mapping_skor.csv"), index=False)

    df_clean[RAW_18_FEATURES + [TARGET_COL]].to_csv(os.path.join(OUTPUT_DIR, "E0_dataset_18_variabel_bersih.csv"), index=False)
    df_score[SCORE_FEATURES + [TARGET_COL]].to_csv(os.path.join(OUTPUT_DIR, "E0_dataset_4_skor.csv"), index=False)

    ensure_no_forbidden_features(list(df_score.columns))
    ensure_no_forbidden_features(SCORE_FEATURES)

    print(f"\n  Dataset awal                 : {n_rows_start} baris × {n_cols_start} kolom")
    print(f"  Duplikasi dihapus            : {duplicate_count}")
    print(f"  Data setelah duplikasi       : {n_rows_after_dup}")
    print(f"  Gaji dibuang                 : {REMOVED_LEAKAGE_COLS}")
    print(f"  Kolom konstan dibuang        : {REMOVED_CONSTANT_COLS}")
    print(f"  Sisa variabel bersih         : {len(RAW_18_FEATURES)}")
    print(f"  Fitur model                  : {SCORE_FEATURES}")
    print(f"  Validasi grouping 18 variabel: {score_audit['is_18_variable_grouping_complete'].iloc[0]}")
    print(f"  Unknown mapping values       : {len(unknown_df)}")

    return df_clean, df_score, detail_score_df, mapping_score_df


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-LOAD-MODEL] Bagian ini membaca model final dan metadata training. Jika tidak cocok, model evaluasi dilatih ulang.
# BAGIAN 3 — LOAD MODEL DAN METADATA
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-LOAD-MODEL-METADATA-OR-TRAIN] Memuat model dan metadata. Jika tidak tersedia atau tidak kompatibel, melatih ulang model untuk kebutuhan evaluasi.
# ─────────────────────────────────────────────────────────────────────────────
def load_model_metadata_or_train(df_score: pd.DataFrame):
    sep("BAGIAN 2 — LOAD MODEL FINAL DAN METADATA TRAINING")

    metadata = None
    metadata_source = None

    for p in [METADATA_PATH, TRAINING_META_PATH]:
        if os.path.exists(p):
            try:
                metadata = joblib.load(p)
                metadata_source = p
                break
            except Exception as e:
                print(f"  [WARN] Gagal load metadata {p}: {e}")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score[TARGET_COL].map(LABEL_MAP).copy()

    if metadata is not None:
        feature_cols = metadata.get("feature_cols", metadata.get("score_features", SCORE_FEATURES))
        selected_threshold = float(metadata.get("selected_threshold", 0.50))

        if list(feature_cols) != list(SCORE_FEATURES):
            print("  [WARN] feature_cols metadata berbeda dari SCORE_FEATURES evaluasi.")
            print(f"         metadata: {feature_cols}")
            print(f"         evaluasi: {SCORE_FEATURES}")
            print("         Evaluasi tetap memakai SCORE_FEATURES final terbaru.")

        if "X_test" in metadata and "y_test" in metadata:
            X_train = metadata.get("X_train")
            y_train = metadata.get("y_train")
            X_test = metadata.get("X_test")
            y_test = metadata.get("y_test")
            X_tr = metadata.get("X_tr", None)
            y_tr = metadata.get("y_tr", None)
            X_val = metadata.get("X_val", None)
            y_val = metadata.get("y_val", None)

            # Jika X_test dari metadata bukan 4 skor terbaru, pakai split ulang.
            if not all(c in X_test.columns for c in SCORE_FEATURES):
                print("  [WARN] Metadata X_test tidak sesuai 4 skor final. Split akan dibuat ulang.")
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
                )
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_train, y_train, test_size=VAL_SIZE_FROM_TRAIN, random_state=RANDOM_STATE, stratify=y_train
                )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
            )
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=VAL_SIZE_FROM_TRAIN, random_state=RANDOM_STATE, stratify=y_train
            )

        print(f"  Metadata ditemukan          : {metadata_source}")
        print(f"  Selected threshold metadata : {selected_threshold:.2f}")
    else:
        selected_threshold = 0.50
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SIZE_FROM_TRAIN, random_state=RANDOM_STATE, stratify=y_train
        )
        print("  [WARN] Metadata tidak ditemukan. Split dibuat ulang.")

    # Pastikan kolom dan urutan final
    X_train = X_train[SCORE_FEATURES].copy()
    X_test = X_test[SCORE_FEATURES].copy()
    if X_tr is None or X_val is None:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SIZE_FROM_TRAIN, random_state=RANDOM_STATE, stratify=y_train
        )
    else:
        X_tr = X_tr[SCORE_FEATURES].copy()
        X_val = X_val[SCORE_FEATURES].copy()

    # Load model final jika ada dan kompatibel. Kalau tidak, training ulang untuk evaluasi.
    model = None
    model_source = None
    if os.path.exists(MODEL_PATH):
        try:
            model = CatBoostClassifier()
            model.load_model(MODEL_PATH)
            # Smoke test
            _ = model.predict_proba(Pool(X_test.head(3)))
            model_source = MODEL_PATH
        except Exception as e:
            print(f"  [WARN] Gagal load model final atau tidak kompatibel: {e}")
            model = None

    if model is None:
        print("  Model final tidak tersedia/kompatibel. Melatih ulang model evaluasi.")
        model = train_catboost(X_tr, y_tr, X_val, y_val, RANDOM_STATE)
        model_source = "retrained_in_evaluation"

        prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
        selected_threshold, _, _ = tune_threshold_f1_tidak(y_val, prob_val)

    print(f"  Model source                : {model_source}")
    print(f"  Train full                  : {len(X_train)}")
    print(f"  Train internal              : {len(X_tr)}")
    print(f"  Validasi internal           : {len(X_val)}")
    print(f"  Test hold-out               : {len(X_test)}")
    print(f"  Final threshold             : {selected_threshold:.2f}")
    print(f"  Urutan fitur evaluasi       : {SCORE_FEATURES}")
    print(f"  Urutan kolom X_test         : {list(X_test.columns)}")

    return {
        "model": model,
        "metadata": metadata,
        "metadata_source": metadata_source,
        "model_source": model_source,
        "selected_threshold": selected_threshold,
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
# [LABEL-EVALUASI-TEST] Bagian ini mengevaluasi model pada train/test, baik threshold default maupun threshold final.
# BAGIAN 4 — EVALUASI TEST SET
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-EVALUATE-TEST-SET] Mengevaluasi model pada data train dan test dengan threshold default 0.50 dan threshold final.
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_test_set(bundle: Dict[str, Any]) -> Dict[str, Any]:
    sep("BAGIAN 3 — EVALUASI UTAMA TEST SET")

    model = bundle["model"]
    threshold = bundle["selected_threshold"]
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    prob_train = model.predict_proba(Pool(X_train, y_train))[:, 1]
    prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]

    pred_train_default = pred_from_threshold(prob_train, 0.50)
    pred_test_default = pred_from_threshold(prob_test, 0.50)

    pred_train_tuned = pred_from_threshold(prob_train, threshold)
    pred_test_tuned = pred_from_threshold(prob_test, threshold)

    train_default = compute_metrics(y_train, pred_train_default, prob_train)
    test_default = compute_metrics(y_test, pred_test_default, prob_test)
    train_tuned = compute_metrics(y_train, pred_train_tuned, prob_train)
    test_tuned = compute_metrics(y_test, pred_test_tuned, prob_test)

    cm_parts = get_cm_parts(y_test, pred_test_tuned)

    rows = []
    for split_name, mode_name, metrics in [
        ("train", "default_0.50", train_default),
        ("test", "default_0.50", test_default),
        ("train", f"tuned_{threshold:.2f}", train_tuned),
        ("test", f"tuned_{threshold:.2f}", test_tuned),
    ]:
        row = {
            "split": split_name,
            "prediction_mode": mode_name,
            "threshold": 0.50 if "default" in mode_name else threshold,
        }
        row.update(metrics)
        if split_name == "test" and "tuned" in mode_name:
            row.update({k: v for k, v in cm_parts.items() if k != "cm"})
        rows.append(row)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "E1_metrik_test_set_dan_train.csv"), index=False)

    report_text = classification_report(
        y_test,
        pred_test_tuned,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )
    with open(os.path.join(OUTPUT_DIR, "E1_classification_report_test_tuned.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        y_test,
        pred_test_tuned,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report_dict).T.to_csv(os.path.join(OUTPUT_DIR, "E1_classification_report_test_tuned.csv"))

    print("\n  METRIK TEST SET — TUNED THRESHOLD")
    for k, v in test_tuned.items():
        print(f"    {k:<28}: {v:.4f}")

    print("\n  CONFUSION MATRIX TEST — labels [Tidak Layak=0, Layak=1]")
    print(f"    Benar Tidak Layak              : {cm_parts['benar_tidak_layak']}")
    print(f"    Tidak Layak salah jadi Layak   : {cm_parts['tidak_layak_salah_jadi_layak']}")
    print(f"    Layak salah jadi Tidak Layak   : {cm_parts['layak_salah_jadi_tidak_layak']}")
    print(f"    Benar Layak                    : {cm_parts['benar_layak']}")

    print("\n  CLASSIFICATION REPORT")
    print(report_text)

    return {
        "prob_train": prob_train,
        "prob_test": prob_test,
        "pred_train_default": pred_train_default,
        "pred_test_default": pred_test_default,
        "pred_train_tuned": pred_train_tuned,
        "pred_test_tuned": pred_test_tuned,
        "train_default": train_default,
        "test_default": test_default,
        "train_tuned": train_tuned,
        "test_tuned": test_tuned,
        "cm": cm_parts["cm"],
        "cm_parts": cm_parts,
        "report_text": report_text,
    }


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-BASELINE-THRESHOLD] Bagian ini membandingkan CatBoost dengan baseline dan menganalisis sensitivitas threshold.
# BAGIAN 5 — BASELINE DAN THRESHOLD
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-BASELINE-DUMMY] Membandingkan performa CatBoost dengan DummyClassifier sebagai baseline sederhana.
# ─────────────────────────────────────────────────────────────────────────────
def baseline_dummy(bundle: Dict[str, Any], eval_result: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 4 — BASELINE DUMMY CLASSIFIER")

    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)

    pred_dummy = dummy.predict(X_test)
    prob_dummy = dummy.predict_proba(X_test)[:, 1]

    dummy_metrics = compute_metrics(y_test, pred_dummy, prob_dummy)
    dummy_cm = get_cm_parts(y_test, pred_dummy)

    row_model = {"model": "CatBoost_4Skor_Final", **eval_result["test_tuned"]}
    row_model.update({k: v for k, v in eval_result["cm_parts"].items() if k != "cm"})

    row_dummy = {"model": "Dummy_most_frequent", **dummy_metrics}
    row_dummy.update({k: v for k, v in dummy_cm.items() if k != "cm"})

    out = pd.DataFrame([row_model, row_dummy])
    out.to_csv(os.path.join(OUTPUT_DIR, "E2_baseline_dummy_comparison.csv"), index=False)

    print(out[["model", "accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]].round(4).to_string(index=False))

    return out


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-THRESHOLD-SENSITIVITY] Menganalisis perubahan metrik pada berbagai nilai threshold dan menyimpan grafik threshold sensitivity.
# ─────────────────────────────────────────────────────────────────────────────
def threshold_sensitivity(bundle: Dict[str, Any]) -> Tuple[float, float, pd.DataFrame]:
    sep("BAGIAN 5 — THRESHOLD SENSITIVITY")

    model = bundle["model"]
    X_val = bundle["X_val"]
    y_val = bundle["y_val"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
    val_best_thr, val_best_f1, val_thr_df = tune_threshold_f1_tidak(y_val, prob_val)
    val_thr_df["source"] = "validation"

    prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]
    _, _, test_thr_df = tune_threshold_f1_tidak(y_test, prob_test)
    test_thr_df["source"] = "test_reference_only"

    out = pd.concat([val_thr_df, test_thr_df], ignore_index=True)
    out.to_csv(os.path.join(OUTPUT_DIR, "E3_threshold_sensitivity.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    val_df = out[out["source"] == "validation"]
    test_df = out[out["source"] == "test_reference_only"]

    ax.plot(val_df["threshold"], val_df["f1_tidak"], label="Validation F1 Tidak", linewidth=2, color=C["biru"])
    ax.plot(test_df["threshold"], test_df["f1_tidak"], label="Test F1 Tidak (referensi)", linewidth=2, color=C["merah"], alpha=0.8)
    ax.axvline(val_best_thr, linestyle="--", color=C["hijau"], label=f"Best Val Thr={val_best_thr:.2f}")
    ax.axhline(TARGET_METRIC, linestyle=":", color=C["abu"], label=f"Target {TARGET_METRIC:.2f}")
    ax.set_title("Threshold Sensitivity — F1 Kelas Tidak Layak", fontweight="bold")
    ax.set_xlabel("Threshold P(Layak)")
    ax.set_ylabel("F1 Tidak Layak")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    save_plot(fig, "E3_threshold_sensitivity.png")

    print(f"  Best threshold validation : {val_best_thr:.2f}")
    print(f"  Best F1 Tidak validation : {val_best_f1:.4f}")

    return val_best_thr, val_best_f1, out


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-VISUALISASI] Bagian ini membuat dashboard gambar evaluasi utama: confusion matrix, metrik, ROC, PR curve, dan distribusi probabilitas.
# BAGIAN 6 — VISUALISASI UTAMA
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-PLOT-MAIN-EVALUATION] Membuat visualisasi evaluasi utama dalam satu gambar besar: confusion matrix, metrik per kelas, ROC, PR curve, distribusi probabilitas, dan ringkasan.
# ─────────────────────────────────────────────────────────────────────────────
def plot_main_evaluation(bundle: Dict[str, Any], eval_result: Dict[str, Any]) -> None:
    sep("BAGIAN 6 — VISUALISASI EVALUASI UTAMA")

    y_test = bundle["y_test"]
    prob_test = eval_result["prob_test"]
    pred_test = eval_result["pred_test_tuned"]
    threshold = bundle["selected_threshold"]
    m = eval_result["test_tuned"]
    cm = eval_result["cm"]
    cm_parts = eval_result["cm_parts"]

    fig = plt.figure(figsize=(20, 14))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35)

    # Confusion matrix
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_title("Confusion Matrix\n(Test Set Tuned)", fontweight="bold")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pred Tidak", "Pred Layak"])
    ax1.set_yticklabels(["True Tidak", "True Layak"])
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Metrics per class
    ax2 = fig.add_subplot(gs[0, 1])
    labels = ["Precision", "Recall", "F1"]
    layak_vals = [m["precision_layak"], m["recall_layak"], m["f1_layak"]]
    tidak_vals = [m["precision_tidak"], m["recall_tidak"], m["f1_tidak"]]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax2.bar(x - w/2, layak_vals, width=w, color=C["hijau"], label="Layak", edgecolor="white")
    b2 = ax2.bar(x + w/2, tidak_vals, width=w, color=C["merah"], label="Tidak Layak", edgecolor="white")
    ax2.axhline(TARGET_METRIC, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIC:.2f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 1.15)
    ax2.set_title("Metrik per Kelas", fontweight="bold")
    ax2.legend(fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8, fontweight="bold")

    # Overall metrics
    ax3 = fig.add_subplot(gs[0, 2])
    overall_labels = ["Accuracy", "ROC-AUC", "F1 Macro", "F1 Weighted", "F1 Tidak"]
    overall_vals = [m["accuracy"], m["roc_auc"], m["f1_macro"], m["f1_weighted"], m["f1_tidak"]]
    colors = [C["hijau"] if v >= TARGET_METRIC else C["oranye"] for v in overall_vals]
    bars = ax3.bar(overall_labels, overall_vals, color=colors, edgecolor="white")
    ax3.axhline(TARGET_METRIC, linestyle="--", color=C["abu"], label=f"Target {TARGET_METRIC:.2f}")
    ax3.set_ylim(0, 1.15)
    ax3.set_title("Metrik Keseluruhan", fontweight="bold")
    ax3.tick_params(axis="x", rotation=15)
    for bar, v in zip(bars, overall_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax3.legend(fontsize=8)

    # ROC
    ax4 = fig.add_subplot(gs[1, 0])
    fpr, tpr, _ = roc_curve(y_test, prob_test)
    ax4.plot(fpr, tpr, color=C["biru"], linewidth=2.5, label=f"AUC={m['roc_auc']:.4f}")
    ax4.plot([0, 1], [0, 1], "--", color=C["abu"], label="Random")
    ax4.fill_between(fpr, tpr, alpha=0.1, color=C["biru"])
    ax4.set_title("ROC Curve", fontweight="bold")
    ax4.set_xlabel("False Positive Rate")
    ax4.set_ylabel("True Positive Rate")
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1.05)
    ax4.legend(fontsize=8)

    # PR curve for Tidak Layak
    ax5 = fig.add_subplot(gs[1, 1])
    prob_tidak = 1 - prob_test
    prec, rec, _ = precision_recall_curve(y_test, prob_tidak, pos_label=0)
    ap = average_precision_score(y_test, prob_tidak, pos_label=0)
    baseline = (y_test == 0).mean()
    ax5.plot(rec, prec, color=C["merah"], linewidth=2.5, label=f"AP={ap:.4f}")
    ax5.axhline(baseline, linestyle="--", color=C["abu"], label=f"Baseline={baseline:.2f}")
    ax5.fill_between(rec, prec, alpha=0.1, color=C["merah"])
    ax5.set_title("Precision-Recall Curve\nKelas Tidak Layak", fontweight="bold")
    ax5.set_xlabel("Recall Tidak Layak")
    ax5.set_ylabel("Precision Tidak Layak")
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1.05)
    ax5.legend(fontsize=8)

    # Probability distribution
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.hist(prob_test[y_test == 1], bins=15, alpha=0.7, color=C["hijau"], edgecolor="white", label="Aktual Layak")
    ax6.hist(prob_test[y_test == 0], bins=15, alpha=0.7, color=C["merah"], edgecolor="white", label="Aktual Tidak Layak")
    ax6.axvline(threshold, linestyle="--", color="black", label=f"Threshold={threshold:.2f}")
    ax6.set_title("Distribusi Probabilitas P(Layak)", fontweight="bold")
    ax6.set_xlabel("P(Layak)")
    ax6.set_ylabel("Frekuensi")
    ax6.legend(fontsize=8)

    # CM detail
    ax7 = fig.add_subplot(gs[2, 0])
    cm_labels = ["Benar\nTidak", "Tidak→\nLayak", "Layak→\nTidak", "Benar\nLayak"]
    cm_vals = [
        cm_parts["benar_tidak_layak"],
        cm_parts["tidak_layak_salah_jadi_layak"],
        cm_parts["layak_salah_jadi_tidak_layak"],
        cm_parts["benar_layak"],
    ]
    cm_colors = [C["hijau"], C["merah"], C["oranye"], C["hijau"]]
    bars = ax7.bar(cm_labels, cm_vals, color=cm_colors, edgecolor="white")
    ax7.set_title("Detail Kesalahan", fontweight="bold")
    ax7.set_ylabel("Jumlah")
    for bar, v in zip(bars, cm_vals):
        ax7.text(bar.get_x() + bar.get_width()/2, v + 0.3, str(v), ha="center", fontsize=11, fontweight="bold")

    # Heatmap
    ax8 = fig.add_subplot(gs[2, 1])
    heat = np.array([
        [m["precision_layak"], m["recall_layak"], m["f1_layak"]],
        [m["precision_tidak"], m["recall_tidak"], m["f1_tidak"]],
    ])
    im = ax8.imshow(heat, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax8.set_xticks([0, 1, 2])
    ax8.set_xticklabels(["Precision", "Recall", "F1"])
    ax8.set_yticks([0, 1])
    ax8.set_yticklabels(["Layak", "Tidak Layak"])
    for i in range(2):
        for j in range(3):
            v = heat[i, j]
            ax8.text(j, i, f"{v:.3f}", ha="center", va="center", fontweight="bold",
                     color="white" if v < 0.7 else "black")
    fig.colorbar(im, ax=ax8, shrink=0.85)
    ax8.set_title("Heatmap Metrik per Kelas", fontweight="bold")

    # Summary text
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis("off")
    all_pass = m["accuracy"] >= TARGET_METRIC and m["f1_tidak"] >= TARGET_METRIC and m["roc_auc"] >= TARGET_METRIC
    box_color = C["hijau"] if all_pass else C["oranye"]

    txt = (
        "RINGKASAN TEST SET\n"
        "────────────────────────────\n\n"
        f"n test               : {len(y_test)}\n"
        f"Threshold            : {threshold:.2f}\n\n"
        f"Accuracy             : {m['accuracy']:.4f}\n"
        f"F1 Tidak Layak       : {m['f1_tidak']:.4f}\n"
        f"ROC-AUC              : {m['roc_auc']:.4f}\n"
        f"AP Tidak Layak       : {m['average_precision_tidak']:.4f}\n"
        f"Brier Score          : {m['brier_score']:.4f}\n"
        f"Log Loss             : {m['log_loss']:.4f}\n\n"
        f"Benar Tidak Layak    : {cm_parts['benar_tidak_layak']}\n"
        f"Tidak→Layak          : {cm_parts['tidak_layak_salah_jadi_layak']}\n"
        f"Layak→Tidak          : {cm_parts['layak_salah_jadi_tidak_layak']}\n"
        f"Benar Layak          : {cm_parts['benar_layak']}\n\n"
        f"Status utama         : {'LULUS' if all_pass else 'PERLU REVIEW'}"
    )
    ax9.text(0.04, 0.97, txt, transform=ax9.transAxes, va="top", fontsize=9,
             fontfamily="monospace", bbox=dict(boxstyle="round,pad=0.6",
                                               facecolor=box_color + "22",
                                               edgecolor=box_color,
                                               linewidth=2))

    fig.suptitle(
        "Evaluasi Utama Model CatBoost Final — 4 Skor Komposit SKTM",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_plot(fig, "E1_evaluasi_utama_final_4skor.png")


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-KFOLD] Bagian ini menjalankan Stratified K-Fold Cross Validation.
# BAGIAN 7 — K-FOLD
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-RUN-KFOLD] Menjalankan Stratified K-Fold Cross Validation untuk menguji konsistensi performa model.
# ─────────────────────────────────────────────────────────────────────────────
def run_kfold(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 7 — STRATIFIED K-FOLD CROSS-VALIDATION")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score[TARGET_COL].map(LABEL_MAP).copy()

    skf = StratifiedKFold(n_splits=K_FOLD, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    print(f"  {'Fold':>4} {'n_train':>8} {'n_test':>7} {'Thr':>5} {'Acc':>7} {'F1 Tdk':>8} {'AUC':>8} {'Gap?':>8}")

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SIZE_FROM_TRAIN,
            random_state=RANDOM_STATE + fold, stratify=y_train
        )

        model = train_catboost(X_tr, y_tr, X_val, y_val, RANDOM_STATE + fold)

        prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
        best_thr, best_val_f1, _ = tune_threshold_f1_tidak(y_val, prob_val)

        prob_train = model.predict_proba(Pool(X_train, y_train))[:, 1]
        prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]

        pred_train = pred_from_threshold(prob_train, best_thr)
        pred_test = pred_from_threshold(prob_test, best_thr)

        train_m = compute_metrics(y_train, pred_train, prob_train)
        test_m = compute_metrics(y_test, pred_test, prob_test)
        cm_parts = get_cm_parts(y_test, pred_test)

        gap_f1 = abs(train_m["f1_tidak"] - test_m["f1_tidak"])

        row = {
            "fold": fold,
            "n_train": len(y_train),
            "n_test": len(y_test),
            "n_tidak_test": int((y_test == 0).sum()),
            "n_layak_test": int((y_test == 1).sum()),
            "threshold": best_thr,
            "best_val_f1_tidak": best_val_f1,
            **test_m,
            "train_f1_tidak": train_m["f1_tidak"],
            "gap_f1_tidak": gap_f1,
            "best_iteration": model.get_best_iteration(),
        }
        row.update({k: v for k, v in cm_parts.items() if k != "cm"})
        rows.append(row)

        print(f"  {fold:>4} {len(y_train):>8} {len(y_test):>7} {best_thr:>5.2f} "
              f"{test_m['accuracy']:>7.4f} {test_m['f1_tidak']:>8.4f} {test_m['roc_auc']:>8.4f} {gap_f1:>8.4f}")

    df_folds = pd.DataFrame(rows)
    df_folds.to_csv(os.path.join(OUTPUT_DIR, "E4_kfold_per_fold.csv"), index=False)

    agg_rows = []
    for metric in [
        "accuracy",
        "f1_tidak",
        "roc_auc",
        "precision_tidak",
        "recall_tidak",
        "f1_layak",
        "f1_macro",
        "average_precision_tidak",
        "brier_score",
        "log_loss",
        "gap_f1_tidak",
    ]:
        vals = df_folds[metric]
        agg_rows.append({
            "metric": metric,
            "mean": vals.mean(),
            "std": vals.std(),
            "min": vals.min(),
            "max": vals.max(),
        })

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "E4_kfold_agregat.csv"), index=False)

    # Plot
    fig = plt.figure(figsize=(18, 11))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.30)
    x = np.arange(1, K_FOLD + 1)

    plot_metrics = [
        ("accuracy", "Accuracy", C["biru"]),
        ("f1_tidak", "F1 Tidak Layak", C["merah"]),
        ("roc_auc", "ROC-AUC", C["hijau"]),
        ("precision_tidak", "Precision Tidak", C["oranye"]),
        ("recall_tidak", "Recall Tidak", C["ungu"]),
        ("gap_f1_tidak", "Gap F1 Tidak", C["abu"]),
    ]

    for idx, (metric, title, color) in enumerate(plot_metrics):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        vals = df_folds[metric].values
        bars = ax.bar(x, vals, color=color, edgecolor="white", alpha=0.85)
        ax.axhline(vals.mean(), linestyle="--", color="black", label=f"Mean={vals.mean():.4f}")
        if metric != "gap_f1_tidak":
            ax.axhline(TARGET_METRIC, linestyle=":", color=C["abu"], label=f"Target={TARGET_METRIC:.2f}")
            ax.set_ylim(max(0, vals.min() - 0.1), 1.08)
        else:
            ax.set_ylim(0, max(0.15, vals.max() + 0.05))
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"F{i}" for i in x])
        ax.legend(fontsize=8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.3f}",
                    ha="center", fontsize=8, fontweight="bold")

    fig.suptitle("Stratified K-Fold Validation — Model 4 Skor Final", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, "E4_kfold_validation_final_4skor.png")

    print("\n  K-Fold aggregate:")
    print(agg_df.round(4).to_string(index=False))

    return df_folds, agg_df


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-MULTIRS] Bagian ini menjalankan pengujian stabilitas pada banyak random state.
# BAGIAN 8 — MULTI RANDOM STATE
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-RUN-MULTI-RS] Menjalankan repeated hold-out pada banyak random state untuk menguji stabilitas model terhadap variasi split data.
# ─────────────────────────────────────────────────────────────────────────────
def run_multi_rs(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 8 — MULTI-RANDOM-STATE REPEATED HOLD-OUT")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score[TARGET_COL].map(LABEL_MAP).copy()

    rows = []

    print(f"  {'RS':>4} {'Thr':>5} {'Acc':>7} {'F1 Tdk':>8} {'AUC':>8} {'Gap F1':>8}")

    for rs in MULTI_RS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=rs, stratify=y
        )
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SIZE_FROM_TRAIN, random_state=rs, stratify=y_train
        )

        model = train_catboost(X_tr, y_tr, X_val, y_val, rs)

        prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
        best_thr, best_val_f1, _ = tune_threshold_f1_tidak(y_val, prob_val)

        prob_train = model.predict_proba(Pool(X_train, y_train))[:, 1]
        prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]

        pred_train = pred_from_threshold(prob_train, best_thr)
        pred_test = pred_from_threshold(prob_test, best_thr)

        train_m = compute_metrics(y_train, pred_train, prob_train)
        test_m = compute_metrics(y_test, pred_test, prob_test)
        cm_parts = get_cm_parts(y_test, pred_test)

        gap_f1 = abs(train_m["f1_tidak"] - test_m["f1_tidak"])

        row = {
            "random_state": rs,
            "threshold": best_thr,
            "best_val_f1_tidak": best_val_f1,
            **test_m,
            "train_accuracy": train_m["accuracy"],
            "train_f1_tidak": train_m["f1_tidak"],
            "train_roc_auc": train_m["roc_auc"],
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": gap_f1,
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            "best_iteration": model.get_best_iteration(),
        }
        row.update({k: v for k, v in cm_parts.items() if k != "cm"})
        rows.append(row)

        print(f"  {rs:>4} {best_thr:>5.2f} {test_m['accuracy']:>7.4f} {test_m['f1_tidak']:>8.4f} "
              f"{test_m['roc_auc']:>8.4f} {gap_f1:>8.4f}")

    detail_df = pd.DataFrame(rows)
    detail_df.to_csv(os.path.join(OUTPUT_DIR, "E5_multi_rs_detail.csv"), index=False)

    summary_rows = []
    for metric in [
        "accuracy",
        "f1_tidak",
        "roc_auc",
        "precision_tidak",
        "recall_tidak",
        "f1_layak",
        "f1_macro",
        "average_precision_tidak",
        "brier_score",
        "log_loss",
        "gap_accuracy",
        "gap_f1_tidak",
        "gap_roc_auc",
    ]:
        vals = detail_df[metric]
        summary_rows.append({
            "metric": metric,
            "mean": vals.mean(),
            "std": vals.std(),
            "min": vals.min(),
            "max": vals.max(),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "E5_multi_rs_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(detail_df["random_state"], detail_df["f1_tidak"], marker="o", linewidth=2, label="F1 Tidak")
    ax.plot(detail_df["random_state"], detail_df["roc_auc"], marker="s", linewidth=2, label="ROC-AUC")
    ax.plot(detail_df["random_state"], detail_df["accuracy"], marker="^", linewidth=2, label="Accuracy")
    ax.axhline(TARGET_METRIC, linestyle="--", color=C["abu"], label=f"Target={TARGET_METRIC:.2f}")
    ax.set_title("Multi-Random-State Stability — Repeated Hold-out", fontweight="bold")
    ax.set_xlabel("Random State")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    save_plot(fig, "E5_multi_rs_stability.png")

    print("\n  Multi-RS summary:")
    print(summary_df.round(4).to_string(index=False))

    return detail_df, summary_df


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-GAP-FI-DISTRIBUSI] Bagian ini menghitung train-test gap, feature importance, dan distribusi skor.
# BAGIAN 9 — GAP, FI, DISTRIBUSI SKOR
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-TRAIN-TEST-GAP] Membandingkan metrik train dan test untuk melihat indikasi overfitting.
# ─────────────────────────────────────────────────────────────────────────────
def train_test_gap(eval_result: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 9 — TRAIN-TEST GAP DAN INDIKASI OVERFITTING")

    rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        train_v = eval_result["train_tuned"][metric]
        test_v = eval_result["test_tuned"][metric]
        gap = abs(train_v - test_v)
        status = "BAIK" if gap <= 0.05 else "PERLU REVIEW" if gap <= 0.10 else "TINGGI"
        rows.append({
            "metric": metric,
            "train": train_v,
            "test": test_v,
            "gap_abs": gap,
            "status": status,
        })

    gap_df = pd.DataFrame(rows)
    gap_df.to_csv(os.path.join(OUTPUT_DIR, "E6_train_test_gap.csv"), index=False)

    print(gap_df.round(4).to_string(index=False))

    return gap_df


# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-FEATURE-IMPORTANCE-AND-SCORE-DISTRIBUTION] Menghasilkan feature importance CatBoost dan visualisasi distribusi empat skor komposit per kelas target.
# ─────────────────────────────────────────────────────────────────────────────
def feature_importance_and_score_distribution(bundle: Dict[str, Any], df_score: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 10 — FEATURE IMPORTANCE DAN DISTRIBUSI SKOR")

    model = bundle["model"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    fi = model.get_feature_importance(Pool(X_test, y_test), type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "feature": list(X_test.columns),
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total = fi_df["importance"].sum()
    if total > 0:
        fi_df["importance_pct"] = fi_df["importance"] / total * 100
    else:
        fi_df["importance_pct"] = 0.0

    fi_df["rank"] = np.arange(1, len(fi_df) + 1)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "E7_feature_importance_4_skor.csv"), index=False)

    # Plot FI
    fig, ax = plt.subplots(figsize=(11, 6))
    temp = fi_df.sort_values("importance")
    ax.barh(temp["feature"], temp["importance"], color=C["biru"], edgecolor="white")
    ax.set_title("Feature Importance — Model 4 Skor Final", fontweight="bold")
    ax.set_xlabel("Importance")
    max_v = max(temp["importance"].max(), 1e-6)
    for i, v in enumerate(temp["importance"]):
        ax.text(v + max_v * 0.015, i, f"{v:.3f}", va="center", fontweight="bold")
    fig.tight_layout()
    save_plot(fig, "E7_feature_importance_4_skor.png")

    # Distribution scores by target
    y = df_score[TARGET_COL].map(LABEL_MAP)
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    for idx, col in enumerate(SCORE_FEATURES):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        ax.hist(df_score.loc[y == 1, col], bins=15, alpha=0.65, color=C["hijau"], edgecolor="white", label="Layak")
        ax.hist(df_score.loc[y == 0, col], bins=15, alpha=0.65, color=C["merah"], edgecolor="white", label="Tidak Layak")
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("Skor 0-100")
        ax.set_ylabel("Frekuensi")
        ax.legend(fontsize=8)

    fig.suptitle("Distribusi 4 Skor Komposit per Kelas Target", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, "E8_distribusi_4_skor_per_kelas.png")

    # Score stats by class
    rows = []
    for col in SCORE_FEATURES:
        for label_value, label_name in [(1, "Layak"), (0, "Tidak Layak")]:
            vals = df_score.loc[y == label_value, col]
            rows.append({
                "score_feature": col,
                "kelas": label_name,
                "n": len(vals),
                "mean": vals.mean(),
                "median": vals.median(),
                "std": vals.std(),
                "min": vals.min(),
                "max": vals.max(),
            })
    score_stats = pd.DataFrame(rows)
    score_stats.to_csv(os.path.join(OUTPUT_DIR, "E8_statistik_4_skor_per_kelas.csv"), index=False)

    print(fi_df.round(4).to_string(index=False))

    return fi_df


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-RINGKASAN] Bagian ini menyusun ringkasan final evaluasi ke file teks.
# BAGIAN 10 — RINGKASAN FINAL
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAKE-FINAL-SUMMARY] Menyusun ringkasan akhir evaluasi dalam bentuk teks, termasuk metrik test, K-Fold, multi-RS, gap, feature importance, dan verdict.
# ─────────────────────────────────────────────────────────────────────────────
def make_final_summary(
    bundle: Dict[str, Any],
    eval_result: Dict[str, Any],
    baseline_df: pd.DataFrame,
    kfold_agg: pd.DataFrame,
    multi_summary: pd.DataFrame,
    gap_df: pd.DataFrame,
    fi_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 11 — RINGKASAN FINAL EVALUASI")

    def get_agg(df, metric):
        row = df[df["metric"] == metric]
        if row.empty:
            return np.nan, np.nan
        return float(row["mean"].iloc[0]), float(row["std"].iloc[0])

    test = eval_result["test_tuned"]
    cm = eval_result["cm_parts"]

    kf_acc_m, kf_acc_s = get_agg(kfold_agg, "accuracy")
    kf_f1_m, kf_f1_s = get_agg(kfold_agg, "f1_tidak")
    kf_auc_m, kf_auc_s = get_agg(kfold_agg, "roc_auc")

    rs_acc_m, rs_acc_s = get_agg(multi_summary, "accuracy")
    rs_f1_m, rs_f1_s = get_agg(multi_summary, "f1_tidak")
    rs_auc_m, rs_auc_s = get_agg(multi_summary, "roc_auc")
    rs_gap_f1_m, rs_gap_f1_s = get_agg(multi_summary, "gap_f1_tidak")

    max_gap = gap_df["gap_abs"].max()
    top_feature = fi_df.iloc[0]["feature"]
    top_importance_pct = fi_df.iloc[0]["importance_pct"]

    pass_test = test["accuracy"] >= TARGET_METRIC and test["f1_tidak"] >= TARGET_METRIC and test["roc_auc"] >= TARGET_METRIC
    stable_kfold = kf_f1_s <= 0.08 and kf_auc_s <= 0.06
    stable_rs = rs_f1_s <= 0.08 and rs_auc_s <= 0.06
    gap_ok = max_gap <= 0.10

    if pass_test and stable_kfold and stable_rs and gap_ok:
        verdict = "LAYAK DILANJUTKAN"
        verdict_note = "Model memenuhi evaluasi utama, validasi silang, stabilitas random-state, dan gap train-test masih terkendali."
    elif pass_test and (stable_kfold or stable_rs):
        verdict = "CUKUP LAYAK, PERLU CATATAN"
        verdict_note = "Model kuat pada test set, tetapi masih perlu catatan pada salah satu aspek stabilitas."
    else:
        verdict = "PERLU REVIEW"
        verdict_note = "Ada metrik utama atau stabilitas yang belum cukup kuat."

    summary = []
    summary.append("RINGKASAN EVALUASI FINAL MODEL 4 SKOR")
    summary.append("=" * 92)
    summary.append("")
    summary.append("A. MODEL YANG DIEVALUASI")
    summary.append("-" * 92)
    summary.append("Model              : CatBoost Final 4 Skor")
    summary.append("Input model         : skor_kondisi_hunian, skor_kemampuan_dasar, skor_aset_kendaraan, skor_pendidikan_pekerjaan")
    summary.append("Fitur mentah        : 18 variabel hanya menjadi komponen skor")
    summary.append("Double reading      : tidak ada")
    summary.append(f"Model source        : {bundle['model_source']}")
    summary.append(f"Metadata source     : {bundle['metadata_source']}")
    summary.append(f"Threshold           : {bundle['selected_threshold']:.2f}")
    summary.append("")
    summary.append("B. TEST SET TUNED")
    summary.append("-" * 92)
    summary.append(f"Accuracy            : {test['accuracy']:.4f}")
    summary.append(f"F1 Tidak Layak      : {test['f1_tidak']:.4f}")
    summary.append(f"ROC-AUC             : {test['roc_auc']:.4f}")
    summary.append(f"Precision Tidak     : {test['precision_tidak']:.4f}")
    summary.append(f"Recall Tidak        : {test['recall_tidak']:.4f}")
    summary.append(f"AP Tidak Layak      : {test['average_precision_tidak']:.4f}")
    summary.append(f"Brier Score         : {test['brier_score']:.4f}")
    summary.append(f"Log Loss            : {test['log_loss']:.4f}")
    summary.append(f"Benar Tidak Layak   : {cm['benar_tidak_layak']}")
    summary.append(f"Tidak→Layak         : {cm['tidak_layak_salah_jadi_layak']}")
    summary.append(f"Layak→Tidak         : {cm['layak_salah_jadi_tidak_layak']}")
    summary.append(f"Benar Layak         : {cm['benar_layak']}")
    summary.append("")
    summary.append("C. K-FOLD VALIDATION")
    summary.append("-" * 92)
    summary.append(f"Accuracy            : {kf_acc_m:.4f} ± {kf_acc_s:.4f}")
    summary.append(f"F1 Tidak Layak      : {kf_f1_m:.4f} ± {kf_f1_s:.4f}")
    summary.append(f"ROC-AUC             : {kf_auc_m:.4f} ± {kf_auc_s:.4f}")
    summary.append("")
    summary.append("D. MULTI-RANDOM-STATE")
    summary.append("-" * 92)
    summary.append(f"Accuracy            : {rs_acc_m:.4f} ± {rs_acc_s:.4f}")
    summary.append(f"F1 Tidak Layak      : {rs_f1_m:.4f} ± {rs_f1_s:.4f}")
    summary.append(f"ROC-AUC             : {rs_auc_m:.4f} ± {rs_auc_s:.4f}")
    summary.append(f"Gap F1 Tidak        : {rs_gap_f1_m:.4f} ± {rs_gap_f1_s:.4f}")
    summary.append("")
    summary.append("E. TRAIN-TEST GAP")
    summary.append("-" * 92)
    for _, row in gap_df.iterrows():
        summary.append(f"{row['metric']:<20}: train={row['train']:.4f}, test={row['test']:.4f}, gap={row['gap_abs']:.4f}, status={row['status']}")
    summary.append("")
    summary.append("F. FEATURE IMPORTANCE")
    summary.append("-" * 92)
    for _, row in fi_df.iterrows():
        summary.append(f"{int(row['rank'])}. {row['feature']:<32} importance={row['importance']:.4f} | pct={row['importance_pct']:.2f}%")
    summary.append("")
    summary.append("G. VERDICT")
    summary.append("-" * 92)
    summary.append(f"Status              : {verdict}")
    summary.append(f"Catatan             : {verdict_note}")
    summary.append(f"Top feature         : {top_feature} ({top_importance_pct:.2f}%)")
    summary.append("")
    summary.append("H. FILE OUTPUT PENTING")
    summary.append("-" * 92)
    summary.append("- E0_pipeline_audit.csv")
    summary.append("- E1_metrik_test_set_dan_train.csv")
    summary.append("- E1_classification_report_test_tuned.txt")
    summary.append("- E1_evaluasi_utama_final_4skor.png")
    summary.append("- E2_baseline_dummy_comparison.csv")
    summary.append("- E3_threshold_sensitivity.csv")
    summary.append("- E4_kfold_per_fold.csv")
    summary.append("- E4_kfold_agregat.csv")
    summary.append("- E5_multi_rs_detail.csv")
    summary.append("- E5_multi_rs_summary.csv")
    summary.append("- E6_train_test_gap.csv")
    summary.append("- E7_feature_importance_4_skor.csv")
    summary.append("- E8_statistik_4_skor_per_kelas.csv")

    summary_text = "\n".join(summary)

    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_EVALUASI_FINAL_4SKOR.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


# ══════════════════════════════════════════════════════════════════════════════
# [LABEL-MAIN] Bagian ini adalah alur utama yang memanggil semua proses evaluasi secara berurutan.
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# [FUNGSI-MAIN] Fungsi utama yang menjalankan seluruh pipeline evaluasi dari awal sampai ringkasan akhir.
# ─────────────────────────────────────────────────────────────────────────────
def main():
    start = time.time()
    sep("MULAI EVALUASI VALIDASI MODEL FINAL 4 SKOR")

    # [MAIN-01] Persiapan data: load dataset, cleaning, audit, dan pembentukan 4 skor.
    df_clean, df_score, detail_score_df, mapping_score_df = prepare_dataset()
    # [MAIN-02] Load model CatBoost final dan metadata split/threshold dari training.
    bundle = load_model_metadata_or_train(df_score)

    # [MAIN-03] Evaluasi utama pada train dan test set, termasuk confusion matrix.
    eval_result = evaluate_test_set(bundle)
    # [MAIN-04] Bandingkan model CatBoost dengan baseline DummyClassifier.
    baseline_df = baseline_dummy(bundle, eval_result)
    # [MAIN-05] Uji sensitivitas threshold untuk kelas Tidak Layak.
    threshold_best, threshold_f1, threshold_df = threshold_sensitivity(bundle)

    # [MAIN-06] Buat gambar evaluasi utama untuk laporan/Bab 4.
    plot_main_evaluation(bundle, eval_result)

    # [MAIN-07] Jalankan Stratified K-Fold Cross Validation.
    kfold_df, kfold_agg = run_kfold(df_score)
    # [MAIN-08] Jalankan Multi-Random-State untuk menguji stabilitas model.
    multi_detail, multi_summary = run_multi_rs(df_score)

    # [MAIN-09] Hitung selisih performa train dan test untuk indikasi overfitting.
    gap_df = train_test_gap(eval_result)
    # [MAIN-10] Hitung feature importance dan distribusi 4 skor per kelas.
    fi_df = feature_importance_and_score_distribution(bundle, df_score)

    # [MAIN-11] Susun ringkasan akhir evaluasi ke file teks.
    make_final_summary(
        bundle=bundle,
        eval_result=eval_result,
        baseline_df=baseline_df,
        kfold_agg=kfold_agg,
        multi_summary=multi_summary,
        gap_df=gap_df,
        fi_df=fi_df,
    )

    # Metadata evaluasi ringan
    eval_meta = {
        "script": "evaluasi_validasi_model_final_4skor.py",
        "dataset": FILE_PATH,
        "model_path": MODEL_PATH,
        "metadata_path": METADATA_PATH,
        "score_features": SCORE_FEATURES,
        "raw_18_features": RAW_18_FEATURES,
        "removed_leakage_cols": REMOVED_LEAKAGE_COLS,
        "removed_constant_cols": REMOVED_CONSTANT_COLS,
        "random_state": RANDOM_STATE,
        "k_fold": K_FOLD,
        "multi_rs": MULTI_RS,
        "duration_seconds": round(time.time() - start, 2),
    }
    with open(os.path.join(OUTPUT_DIR, "metadata_evaluasi_final_4skor.json"), "w", encoding="utf-8") as f:
        json.dump(eval_meta, f, ensure_ascii=False, indent=4, default=str)

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Durasi        : {time.time() - start:.1f} detik")
    print("\n  File utama yang harus dibaca:")
    print("  - Z_RINGKASAN_EVALUASI_FINAL_4SKOR.txt")
    print("  - E1_evaluasi_utama_final_4skor.png")
    print("  - E4_kfold_agregat.csv")
    print("  - E5_multi_rs_summary.csv")
    print("  - E6_train_test_gap.csv")
    print("  - E7_feature_importance_4_skor.csv")


# [ENTRY-POINT] Script mulai dijalankan dari sini ketika file dieksekusi langsung.
if __name__ == "__main__":
    main()
