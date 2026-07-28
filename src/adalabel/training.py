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
║      outputs/training/                                                        ║
║      models/catboost_final.cbm                                                ║
║      models/model_metadata.pkl                                                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# [LABEL] INDEKS CEPAT UNTUK TES CODING / CTRL+F
# [LABEL] 01_IMPORT_KONFIGURASI     : import library, path output, dataset, target, fitur, parameter CatBoost.
# [LABEL] 02_UTILITAS_UMUM          : fungsi bantu print, simpan plot, metrik, threshold, dan validasi.
# [LABEL] 03_MAPPING_SKOR           : mapping 18 variabel sosial-ekonomi ke skor 0-1.
# [LABEL] 04_CLEANING_DATA          : baca Excel, audit kolom, missing value, duplikasi, dan hapus fitur.
# [LABEL] 05_FEATURE_ENGINEERING    : pembentukan 4 skor komposit.
# [LABEL] 06_TARGET_SPLIT           : encoding target dan pembagian train, validasi, test.
# [LABEL] 07_TRAINING_CATBOOST      : training model CatBoost final.
# [LABEL] 08_THRESHOLD_EVALUASI     : threshold tuning, confusion matrix, ROC, feature importance.
# [LABEL] 09_ROBUSTNESS_RINGKAS     : K-Fold, Multi-Random-State, dan Train-Test Gap.
# [LABEL] 10_SIMPAN_MODEL_METADATA  : simpan model, metadata, dan ringkasan training.
# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY DAN KONFIGURASI
# [LABEL] bagian awal untuk import library, konstanta, parameter model, dan warna visualisasi.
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

# [LABEL] menonaktifkan warning agar output terminal training lebih bersih.
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Direktori
# ─────────────────────────────────────────────────────────────────────────────
# [LABEL] menentukan folder utama penyimpanan output training.
OUTPUT_DIR = os.path.join("outputs", "training")
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset dan target
# ─────────────────────────────────────────────────────────────────────────────
# [LABEL] menentukan file dataset Excel yang akan digunakan untuk training.
FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
TARGET_COL = "status kelayakan"

# [LABEL] mengubah label target teks menjadi angka: Layak=1 dan Tidak Layak=0.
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
# [LABEL] daftar 21 variabel awal sebelum seleksi fitur dan cleaning.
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

# [LABEL] kolom yang dihapus karena berpotensi menyebabkan data leakage.
REMOVED_LEAKAGE_COLS = [
    "gaji",
]

# [LABEL] kolom yang dihapus karena konstan atau tidak informatif.
REMOVED_CONSTANT_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

# [LABEL] daftar 18 variabel bersih setelah penghapusan leakage dan kolom konstan.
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

# [LABEL] empat skor komposit final yang menjadi satu-satunya input model CatBoost.
SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

# [LABEL] daftar fitur terlarang agar skor total tidak terbaca oleh model.
FORBIDDEN_FEATURES = [
    "skor_kerentanan_total",
    "skor_total",
    "skor_kerentanan",
]


# ─────────────────────────────────────────────────────────────────────────────
# Split dan parameter model
# ─────────────────────────────────────────────────────────────────────────────
# [LABEL] konfigurasi pembagian data agar hasil training dapat direplikasi.
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20

# Threshold dipilih dari validation set untuk memaksimalkan F1 kelas Tidak Layak.
# [LABEL] daftar kandidat threshold yang diuji saat threshold tuning.
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

# [LABEL] parameter utama model CatBoostClassifier final.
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
# [LABEL] palet warna untuk seluruh visualisasi output training.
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
# [LABEL] kumpulan fungsi bantu untuk print, simpan plot, evaluasi, threshold, dan validasi tambahan.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] FUNGSI sep: mencetak judul besar di terminal agar tahapan training mudah dibaca.
def sep(title: str, width: int = 92) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


# [LABEL] FUNGSI sub: mencetak subjudul kecil di terminal untuk bagian detail proses.
def sub(title: str, width: int = 84) -> None:
    print("\n" + "─" * width)
    print(f"  {title}")
    print("─" * width)


# [LABEL] FUNGSI simpan_plot: menyimpan visualisasi matplotlib ke folder outputs/training.
def simpan_plot(fig, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return path


# [LABEL] FUNGSI save_simple_table_image: mengubah DataFrame ringkas menjadi gambar tabel untuk kebutuhan laporan Bab 3/Bab 4.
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


# [LABEL] FUNGSI train_catboost_for_check: melatih CatBoost mini untuk validasi tambahan seperti K-Fold dan Multi-Random-State.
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


# [LABEL] FUNGSI normalisasi_teks: membersihkan teks input dengan strip dan lowercase agar mapping kategori konsisten.
def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


# [LABEL] FUNGSI cek_kolom_wajib: memastikan semua kolom dataset yang dibutuhkan tersedia sebelum training dijalankan.
def cek_kolom_wajib(df: pd.DataFrame) -> None:
    wajib = RAW_21_FEATURES + [TARGET_COL]
    missing = [c for c in wajib if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))


# [LABEL] FUNGSI pastikan_tanpa_skor_total: menjaga agar skor total/kerentanan total tidak ikut dipakai sebagai fitur model.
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


# [LABEL] FUNGSI pred_from_threshold: mengubah probabilitas P(Layak) menjadi label prediksi berdasarkan threshold.
def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    """
    prob_layak = probabilitas kelas Layak (1).
    Jika prob_layak >= threshold -> Layak.
    Jika prob_layak < threshold  -> Tidak Layak.
    """
    return (prob_layak >= threshold).astype(int)


# [LABEL] FUNGSI tune_threshold_f1_tidak: mencari threshold terbaik dengan fokus F1-score kelas Tidak Layak.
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


# [LABEL] FUNGSI safe_roc_auc: menghitung ROC-AUC dengan penanganan error agar script tetap aman.
def safe_roc_auc(y_true, prob_layak) -> float:
    try:
        return roc_auc_score(y_true, prob_layak)
    except Exception:
        return np.nan


# [LABEL] FUNGSI hitung_metrik: menghitung metrik evaluasi utama seperti accuracy, precision, recall, F1, dan ROC-AUC.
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
# [LABEL] aturan mapping domain untuk mengubah variabel sosial-ekonomi menjadi skor 0-1.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] menampung kategori yang tidak ditemukan dalam mapping skor.
UNKNOWN_SCORE_VALUES = []


# [LABEL] FUNGSI cat_score: fungsi dasar mapping kategori teks menjadi skor numerik 0 sampai 1.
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


# [LABEL] FUNGSI map_tempat_tinggal: mapping tempat tinggal menjadi skor kerentanan hunian.
def map_tempat_tinggal(v: Any) -> float:
    return cat_score(v, {
        "milik sendiri": 0.0,
        "menyewa": 0.5,
        "menumpang": 1.0,
    }, "tempat tinggal")


# [LABEL] FUNGSI map_atap: mapping kualitas atap menjadi skor kerentanan hunian.
def map_atap(v: Any) -> float:
    return cat_score(v, {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
    }, "atap")


# [LABEL] FUNGSI map_dinding: mapping jenis/kualitas dinding menjadi skor kerentanan hunian.
def map_dinding(v: Any) -> float:
    return cat_score(v, {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
    }, "dinding")


# [LABEL] FUNGSI map_dinding_keseluruhan: mapping kondisi dinding keseluruhan menjadi skor kerentanan hunian.
def map_dinding_keseluruhan(v: Any) -> float:
    return cat_score(v, {
        "beton": 0.0,
        "plester": 1.0,
    }, "dinding keseluruhan")


# [LABEL] FUNGSI map_unit_dinding: fungsi kompatibilitas lama untuk penggabungan dinding, tidak dipakai pada versi final.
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


# [LABEL] FUNGSI map_lantai: mapping jenis lantai menjadi skor kerentanan hunian.
def map_lantai(v: Any) -> float:
    return cat_score(v, {
        "keramik": 0.0,
        "semen": 1.0,
    }, "lantai")


# [LABEL] FUNGSI map_bahan_bakar: mapping bahan bakar memasak menjadi skor kemampuan dasar.
def map_bahan_bakar(v: Any) -> float:
    return cat_score(v, {
        "gas 3 kg": 0.5,
        "kayu bakar": 1.0,
    }, "bahan bakar memasak sehari hari", default=0.5)


# [LABEL] FUNGSI map_listrik: mapping konsumsi listrik menjadi skor kondisi hunian.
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


# [LABEL] FUNGSI map_tidak_mampu: mapping jawaban iya/tidak untuk variabel kemampuan, iya berarti lebih mampu dan tidak berarti lebih rentan.
def map_tidak_mampu(v: Any, feature: str) -> float:
    return cat_score(v, {
        "iya": 0.0,
        "tidak": 1.0,
    }, feature)


# [LABEL] FUNGSI map_frekuensi_makan: mapping frekuensi makan per hari menjadi skor kemampuan dasar.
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


# [LABEL] FUNGSI map_punya_aset: mapping kepemilikan aset kendaraan, tidak punya aset berarti lebih rentan.
def map_punya_aset(v: Any, feature: str) -> float:
    """
    Untuk aset:
    - iya punya aset = lebih mampu = 0
    - tidak punya aset = lebih rentan = 1
    """
    return map_tidak_mampu(v, feature)


# [LABEL] FUNGSI map_jumlah_kenderaan: mapping jumlah kendaraan menjadi skor aset kendaraan.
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


# [LABEL] FUNGSI map_kegunaan_kenderaan: mapping kegunaan kendaraan menjadi skor aset kendaraan.
def map_kegunaan_kenderaan(v: Any) -> float:
    return cat_score(v, {
        "tidak punya kenderaan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }, "kegunaan kenderaan")


# [LABEL] FUNGSI map_pendidikan: mapping pendidikan terakhir menjadi skor pendidikan-pekerjaan.
def map_pendidikan(v: Any) -> float:
    return cat_score(v, {
        "sd": 1.0,
        "smp": 0.667,
        "sma": 0.333,
        "smk": 0.333,
        "d3": 0.0,
        "s1": 0.0,
    }, "pendidikan tertinggi")


# [LABEL] FUNGSI map_pekerjaan: mapping kategori pekerjaan menjadi skor pendidikan-pekerjaan.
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


# [LABEL] struktur komponen yang menentukan 18 variabel diringkas menjadi 4 skor komposit.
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

# [LABEL] FUNGSI buat_4_skor: membentuk 4 skor komposit dari 18 variabel bersih sebelum masuk ke CatBoost.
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
# [LABEL] proses membaca dataset, audit data, hapus duplikasi, dan seleksi kolom.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] mulai eksekusi: membaca dataset dan memvalidasi struktur kolom.
sep("BAGIAN 1 — LOAD DATASET DAN VALIDASI STRUKTUR")

# [LABEL] cek apakah file dataset tersedia sebelum proses training dilanjutkan.
if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {FILE_PATH}\n"
        f"Letakkan file Excel di folder yang sama dengan script ini."
    )

# [LABEL] membaca file Excel dataset ke dalam DataFrame pandas.
df = pd.read_excel(FILE_PATH)
n_rows_awal = len(df)
n_cols_awal = df.shape[1]

# [LABEL] validasi kolom wajib dataset sebelum cleaning.
cek_kolom_wajib(df)

print(f"\n  Dataset berhasil dibaca: {FILE_PATH}")
print(f"  Ukuran awal             : {df.shape[0]} baris × {df.shape[1]} kolom")
print(f"  Ekspektasi struktur     : 22 kolom = 21 variabel + 1 target")

# [LABEL] memberi peringatan jika jumlah kolom tidak sesuai ekspektasi awal.
if df.shape[1] != 22:
    print(f"  [PERINGATAN] Jumlah kolom aktual {df.shape[1]}, bukan 22.")
    print("  Script tetap jalan selama semua kolom wajib tersedia.")

print("\n  Daftar kolom awal:")
for i, col in enumerate(df.columns, 1):
    print(f"    {i:>2}. {col}")

# Normalisasi teks
# [LABEL] normalisasi semua kolom teks agar mapping tidak gagal karena kapital/spasi.
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(normalisasi_teks)

print("\n  ✔ Nilai teks dinormalisasi: strip + lowercase.")


# Audit nilai kategori aktual pada dataset.
# Tujuannya memastikan mapping skor hanya mengikuti kategori yang memang ada di data,
# bukan kategori tambahan yang tidak ada pada dataset.
# [LABEL] daftar kolom yang diaudit nilai kategorinya sebelum mapping skor.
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

# [LABEL] membangun tabel audit nilai kategori aktual dalam dataset.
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


# [LABEL] mulai audit missing value, duplikasi, dan kolom konstan.
sep("BAGIAN 2 — AUDIT CLEANING DATA")

# Missing value
# [LABEL] menghitung jumlah missing value pada setiap kolom.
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
# [LABEL] mendeteksi baris duplikat pada dataset.
duplicate_mask = df.duplicated()
duplicate_count = int(duplicate_mask.sum())
duplicate_rows = df[duplicate_mask].copy()
duplicate_rows.to_csv(os.path.join(OUTPUT_DIR, "02_data_duplikat_dihapus.csv"), index=False)

print(f"  Baris duplikat      : {duplicate_count}")

# Hapus duplikasi
# [LABEL] menghapus baris duplikat jika ditemukan.
if duplicate_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)

n_rows_after_dup = len(df)

# Cek kolom konstan
# [LABEL] mendeteksi kolom yang nilainya konstan atau tidak informatif.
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


# [LABEL] mulai seleksi fitur dengan menghapus leakage dan kolom konstan.
sep("BAGIAN 3 — HAPUS KOLOM SESUAI DESAIN FINAL")

print("\n  Alur kolom:")
print("    Awal     : 21 variabel + 1 target")
print("    Hapus    : gaji")
print("    Hapus    : gaji untuk makan")
print("    Hapus    : anggota keluarga penerima beasiswa")
print("    Sisa     : 18 variabel bersih + 1 target")
print("    Model    : 4 skor komposit")

# [LABEL] menghapus kolom leakage/proxy ekonomi kuat dari dataset.
for col in REMOVED_LEAKAGE_COLS:
    print(f"\n  Hapus leakage/proxy ekonomi kuat: {col}")
    df.drop(columns=[col], inplace=True)

# [LABEL] menghapus kolom konstan/tidak informatif dari dataset.
for col in REMOVED_CONSTANT_COLS:
    print(f"  Hapus kolom konstan/tidak informatif: {col}")
    df.drop(columns=[col], inplace=True)

# [LABEL] memastikan dataset akhir masih memiliki 18 variabel bersih dan target.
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

# [LABEL] membuat ringkasan proses cleaning untuk disimpan sebagai CSV.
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
# [LABEL] membuat tabel gambar ringkasan pembersihan data.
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
# [LABEL] membuat tabel gambar ringkasan seleksi variabel.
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
# [LABEL] proses pembentukan fitur utama model dari 18 variabel menjadi 4 skor.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] mulai feature engineering dari 18 variabel bersih menjadi 4 skor komposit.
sep("BAGIAN 4 — FEATURE ENGINEERING: 18 VARIABEL MENJADI 4 SKOR")

# [LABEL] menjalankan fungsi pembentukan 4 skor komposit.
df_skor, detail_skor_df, mapping_skor_df = buat_4_skor(df)

# [LABEL] validasi agar tidak ada fitur skor total dalam dataset model.
pastikan_tanpa_skor_total(list(df_skor.columns))
pastikan_tanpa_skor_total(SCORE_FEATURES)

detail_skor_df.to_csv(os.path.join(OUTPUT_DIR, "05_detail_perhitungan_4_skor.csv"), index=False)
mapping_skor_df.to_csv(os.path.join(OUTPUT_DIR, "06_mapping_komponen_4_skor.csv"), index=False)

# [LABEL] menyimpan kategori yang tidak dikenali oleh mapping skor.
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

# Visualisasi distribusi skor
# [LABEL] membuat visualisasi distribusi empat skor komposit.
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()
for ax, col in zip(axes, SCORE_FEATURES):
    ax.hist(df_skor[col], bins=15, color=WARNA["primer"], edgecolor="white", alpha=0.85)
    ax.set_title(f"Distribusi {col}", fontweight="bold")
    ax.set_xlabel("Skor 0–100")
    ax.set_ylabel("Frekuensi")
fig.suptitle("Distribusi 4 Skor Komposit Final", fontsize=13, fontweight="bold")
fig.tight_layout()
simpan_plot(fig, "04_distribusi_4_skor.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — TARGET DAN SPLIT DATA
# [LABEL] proses encoding target Layak/Tidak Layak dan pembagian train-validasi-test.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] mulai proses encoding target dan pembagian data.
sep("BAGIAN 5 — TARGET DAN SPLIT DATA")

# [LABEL] mengubah target teks menjadi angka sesuai LABEL_MAP.
df_skor["target"] = df_skor[TARGET_COL].map(LABEL_MAP)

if df_skor["target"].isna().any():
    bad_values = df_skor.loc[df_skor["target"].isna(), TARGET_COL].unique().tolist()
    raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad_values))

# [LABEL] menentukan X, yaitu empat skor komposit sebagai fitur model.
X = df_skor[SCORE_FEATURES].copy()
# [LABEL] menentukan y, yaitu target kelayakan yang akan diprediksi.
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
# [LABEL] membuat data jumlah target untuk visualisasi distribusi kelas.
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

# Split train-test
# [LABEL] membagi data menjadi train dan test hold-out secara stratified.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Split validasi internal
# [LABEL] membagi data training menjadi train internal dan validasi internal.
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

# [LABEL] membuat tabel ringkasan pembagian data.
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
simpan_plot(fig, "05_pembagian_data_train_test_validasi.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — TRAINING CATBOOST
# [LABEL] proses pelatihan CatBoost final dengan input empat skor komposit.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] mulai training model CatBoost menggunakan empat skor komposit.
sep("BAGIAN 6 — TRAINING CATBOOST DENGAN 4 SKOR")

# [LABEL] membuat Pool CatBoost untuk data train internal.
pool_train = Pool(X_tr, y_tr)
pool_val = Pool(X_val, y_val)
pool_test = Pool(X_test, y_test)

print("\n  Parameter CatBoost:")
for k, v in CB_PARAMS.items():
    print(f"    {k:<24}: {v}")

start_time = time.time()

# [LABEL] membuat objek model CatBoostClassifier dengan parameter final.
model = CatBoostClassifier(**CB_PARAMS)
# [LABEL] menjalankan proses training CatBoost dengan eval_set validasi internal.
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


# Kurva training
try:
# [LABEL] mengambil riwayat evaluasi training untuk membuat kurva F1.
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
        simpan_plot(fig, "06_kurva_training_f1.png")
except Exception as e:
    print(f"  [INFO] Kurva training dilewati: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — THRESHOLD TUNING DAN EVALUASI AWAL HOLD-OUT
# [LABEL] proses memilih threshold dan mengevaluasi model pada data test.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] mulai threshold tuning dan evaluasi hold-out test.
sep("BAGIAN 7 — THRESHOLD TUNING DAN EVALUASI AWAL")

# [LABEL] mengambil probabilitas Layak pada data validasi internal.
prob_val = model.predict_proba(pool_val)[:, 1]
# [LABEL] memilih threshold terbaik berdasarkan F1 kelas Tidak Layak.
best_threshold, best_val_f1_tidak, threshold_df = tune_threshold_f1_tidak(y_val, prob_val)
threshold_df.to_csv(os.path.join(OUTPUT_DIR, "11_threshold_tuning_validasi.csv"), index=False)

# Visualisasi threshold tuning F1 Tidak Layak
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(
    threshold_df["threshold"],
    threshold_df["f1_tidak"],
    marker="o",
    markersize=3,
    linewidth=2,
    color=WARNA["primer"],
    label="F1 Tidak Layak",
)
ax.plot(
    threshold_df["threshold"],
    threshold_df["precision_tidak"],
    linestyle="--",
    linewidth=1.5,
    color=WARNA["oranye"],
    label="Precision Tidak Layak",
)
ax.plot(
    threshold_df["threshold"],
    threshold_df["recall_tidak"],
    linestyle="--",
    linewidth=1.5,
    color=WARNA["layak"],
    label="Recall Tidak Layak",
)
ax.axvline(best_threshold, color=WARNA["tidak"], linestyle="--", linewidth=2, label=f"Threshold terbaik = {best_threshold:.2f}")
ax.scatter([best_threshold], [best_val_f1_tidak], s=80, color=WARNA["tidak"], zorder=5)
ax.set_title("Threshold Tuning Berdasarkan F1 Tidak Layak", fontweight="bold")
ax.set_xlabel("Threshold P(Layak)")
ax.set_ylabel("Nilai Metrik")
ax.set_ylim(0, 1.05)
ax.legend()
ax.text(
    best_threshold,
    min(best_val_f1_tidak + 0.06, 1.02),
    f"F1={best_val_f1_tidak:.4f}",
    ha="center",
    fontweight="bold",
    color=WARNA["tidak"],
)
fig.tight_layout()
simpan_plot(fig, "07_threshold_tuning_f1_tidak_layak.png")

print(f"\n  Threshold default       : 0.50")
print(f"  Threshold terbaik       : {best_threshold:.2f}")
print(f"  Best validation F1 Tidak: {best_val_f1_tidak:.4f}")

# [LABEL] mengambil probabilitas Layak pada data train full.
prob_train = model.predict_proba(Pool(X_train, y_train))[:, 1]
# [LABEL] mengambil probabilitas Layak pada data test hold-out.
prob_test = model.predict_proba(pool_test)[:, 1]

pred_train_default = pred_from_threshold(prob_train, 0.50)
pred_test_default = pred_from_threshold(prob_test, 0.50)

pred_train_tuned = pred_from_threshold(prob_train, best_threshold)
pred_test_tuned = pred_from_threshold(prob_test, best_threshold)

# [LABEL] menghitung metrik train dengan threshold default 0.50.
train_metrics_default = hitung_metrik(y_train, pred_train_default, prob_train)
# [LABEL] menghitung metrik test dengan threshold default 0.50.
test_metrics_default = hitung_metrik(y_test, pred_test_default, prob_test)
# [LABEL] menghitung metrik train dengan threshold hasil tuning.
train_metrics_tuned = hitung_metrik(y_train, pred_train_tuned, prob_train)
# [LABEL] menghitung metrik test dengan threshold hasil tuning.
test_metrics_tuned = hitung_metrik(y_test, pred_test_tuned, prob_test)

# [LABEL] membuat confusion matrix test set dengan urutan label Tidak Layak dan Layak.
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

# [LABEL] membuat classification report untuk data test.
report_text = classification_report(
    y_test,
    pred_test_tuned,
    target_names=["Tidak Layak", "Layak"],
    digits=4,
    zero_division=0,
)
with open(os.path.join(OUTPUT_DIR, "13_classification_report_test.txt"), "w", encoding="utf-8") as f:
    f.write(report_text)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_title("Confusion Matrix — Test Set Tuned", fontweight="bold")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred Tidak", "Pred Layak"])
ax.set_yticklabels(["True Tidak", "True Layak"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                fontsize=14, fontweight="bold")
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
simpan_plot(fig, "08_confusion_matrix_test.png")

# Plot ROC Curve test set
# [LABEL] menghitung data ROC Curve pada test set.
fpr, tpr, roc_thresholds = roc_curve(y_test, prob_test)
roc_auc_value = safe_roc_auc(y_test, prob_test)
roc_df = pd.DataFrame({
    "fpr": fpr,
    "tpr": tpr,
    "threshold": roc_thresholds,
})
roc_df.to_csv(os.path.join(OUTPUT_DIR, "17_roc_curve_test_data.csv"), index=False)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color=WARNA["primer"], linewidth=2.5, label=f"ROC-AUC = {roc_auc_value:.4f}")
ax.plot([0, 1], [0, 1], color=WARNA["abu"], linestyle="--", linewidth=1.5, label="Random baseline")
ax.set_title("ROC Curve — Test Set", fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.legend(loc="lower right")
fig.tight_layout()
simpan_plot(fig, "09_roc_curve_test.png")

# Feature importance
# [LABEL] menghitung feature importance CatBoost berdasarkan empat skor komposit.
fi = model.get_feature_importance(pool_test, type="PredictionValuesChange")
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
simpan_plot(fig, "10_feature_importance_4_skor.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8B — VALIDASI TAMBAHAN UNTUK OUTPUT INFORMASI TRAINING
# [LABEL] pengujian tambahan: K-Fold, Multi-Random-State, dan Train-Test Gap.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] mulai validasi tambahan untuk mengecek robustness model.
sep("BAGIAN 8B — VALIDASI TAMBAHAN: K-FOLD, MULTI-RS, DAN GAP")

# K-Fold validation ringkas
# [LABEL] konfigurasi jumlah fold untuk K-Fold Cross Validation.
K_FOLD = 5
skf = StratifiedKFold(n_splits=K_FOLD, shuffle=True, random_state=RANDOM_STATE)
kfold_rows = []

# [LABEL] loop K-Fold untuk menguji konsistensi model pada beberapa pembagian data.
for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
    X_train_fold = X.iloc[train_idx].copy()
    X_test_fold = X.iloc[test_idx].copy()
    y_train_fold = y.iloc[train_idx].copy()
    y_test_fold = y.iloc[test_idx].copy()

    res_fold = train_catboost_for_check(
        X_train_fold,
        y_train_fold,
        X_test_fold,
        y_test_fold,
        random_state=RANDOM_STATE + fold,
    )

    row = {"fold": fold, "threshold": res_fold["threshold"], "best_val_f1_tidak": res_fold["best_val_f1_tidak"]}
    row.update(res_fold["test_metrics"])
    kfold_rows.append(row)

kfold_df = pd.DataFrame(kfold_rows)
kfold_df.to_csv(os.path.join(OUTPUT_DIR, "18_kfold_validation_detail.csv"), index=False)

kfold_summary = pd.DataFrame([
    {"metric": "accuracy", "mean": kfold_df["accuracy"].mean(), "std": kfold_df["accuracy"].std(ddof=1), "min": kfold_df["accuracy"].min(), "max": kfold_df["accuracy"].max()},
    {"metric": "f1_tidak", "mean": kfold_df["f1_tidak"].mean(), "std": kfold_df["f1_tidak"].std(ddof=1), "min": kfold_df["f1_tidak"].min(), "max": kfold_df["f1_tidak"].max()},
    {"metric": "roc_auc", "mean": kfold_df["roc_auc"].mean(), "std": kfold_df["roc_auc"].std(ddof=1), "min": kfold_df["roc_auc"].min(), "max": kfold_df["roc_auc"].max()},
])
kfold_summary.to_csv(os.path.join(OUTPUT_DIR, "19_kfold_validation_summary.csv"), index=False)

fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(kfold_df))
width = 0.25
ax.bar(x - width, kfold_df["accuracy"], width, label="Accuracy", color=WARNA["primer"], edgecolor="white")
ax.bar(x, kfold_df["f1_tidak"], width, label="F1 Tidak Layak", color=WARNA["oranye"], edgecolor="white")
ax.bar(x + width, kfold_df["roc_auc"], width, label="ROC-AUC", color=WARNA["layak"], edgecolor="white")
ax.set_title("K-Fold Validation Metrics", fontweight="bold")
ax.set_xlabel("Fold")
ax.set_ylabel("Nilai")
ax.set_xticks(x)
ax.set_xticklabels([f"Fold {i}" for i in kfold_df["fold"]])
ax.set_ylim(0, 1.08)
ax.legend()
for i, row in kfold_df.iterrows():
    for offset, metric in [(-width, "accuracy"), (0, "f1_tidak"), (width, "roc_auc")]:
        ax.text(i + offset, row[metric] + 0.012, f"{row[metric]:.2f}", ha="center", fontsize=7, fontweight="bold")
fig.tight_layout()
simpan_plot(fig, "11_kfold_validation_metrics.png")

# Multi-random-state distribution ringkas
# [LABEL] daftar random state untuk pengujian stabilitas model.
MULTI_RS = list(range(1, 31))
multi_rows = []

# [LABEL] loop Multi-Random-State untuk melihat stabilitas performa model.
for rs in MULTI_RS:
    X_train_rs, X_test_rs, y_train_rs, y_test_rs = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=rs, stratify=y,
    )
    res_rs = train_catboost_for_check(X_train_rs, y_train_rs, X_test_rs, y_test_rs, random_state=rs)
    row = {"random_state": rs, "threshold": res_rs["threshold"], "best_val_f1_tidak": res_rs["best_val_f1_tidak"]}
    row.update(res_rs["test_metrics"])
    multi_rows.append(row)

multi_df = pd.DataFrame(multi_rows)
multi_df.to_csv(os.path.join(OUTPUT_DIR, "20_multi_random_state_detail.csv"), index=False)

multi_summary = pd.DataFrame([
    {"metric": "accuracy", "mean": multi_df["accuracy"].mean(), "std": multi_df["accuracy"].std(ddof=1), "min": multi_df["accuracy"].min(), "max": multi_df["accuracy"].max()},
    {"metric": "f1_tidak", "mean": multi_df["f1_tidak"].mean(), "std": multi_df["f1_tidak"].std(ddof=1), "min": multi_df["f1_tidak"].min(), "max": multi_df["f1_tidak"].max()},
    {"metric": "roc_auc", "mean": multi_df["roc_auc"].mean(), "std": multi_df["roc_auc"].std(ddof=1), "min": multi_df["roc_auc"].min(), "max": multi_df["roc_auc"].max()},
])
multi_summary.to_csv(os.path.join(OUTPUT_DIR, "21_multi_random_state_summary.csv"), index=False)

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
ax.set_title("Distribusi Performa Multi-Random-State", fontweight="bold")
ax.set_ylabel("Nilai Metrik")
ax.set_ylim(0, 1.08)
ax.grid(axis="y", alpha=0.25)
for i, vals in enumerate(box_data, start=1):
    ax.text(i, min(vals.mean() + 0.05, 1.04), f"mean={vals.mean():.3f}\nstd={vals.std(ddof=1):.3f}", ha="center", fontsize=8, fontweight="bold")
fig.tight_layout()
simpan_plot(fig, "12_multi_random_state_distribution.png")

# Train-test gap analysis untuk model final
# Gap dihitung sebagai selisih absolut antara metrik train dan test pada model final tuned.
# [LABEL] membuat analisis gap antara performa train dan test.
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
    gap_rows.append({"metric": metric, "train_score": train_val, "test_score": test_val, "gap_abs": gap, "status_gap": status})

gap_df = pd.DataFrame(gap_rows)
gap_df.to_csv(os.path.join(OUTPUT_DIR, "22_train_test_gap_analysis.csv"), index=False)

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(gap_df))
width = 0.35
ax.bar(x - width/2, gap_df["train_score"], width, label="Train", color=WARNA["primer"], edgecolor="white")
ax.bar(x + width/2, gap_df["test_score"], width, label="Test", color=WARNA["oranye"], edgecolor="white")
ax.set_title("Train-Test Gap Analysis", fontweight="bold")
ax.set_ylabel("Nilai Metrik")
ax.set_xticks(x)
ax.set_xticklabels(gap_df["metric"], rotation=20, ha="right")
ax.set_ylim(0, 1.08)
ax.legend()
for i, row in gap_df.iterrows():
    y_pos = max(row["train_score"], row["test_score"]) + 0.025
    ax.text(i, min(y_pos, 1.04), f"gap={row['gap_abs']:.3f}\n{row['status_gap']}", ha="center", fontsize=8, fontweight="bold")
fig.tight_layout()
simpan_plot(fig, "13_train_test_gap_analysis.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — SIMPAN MODEL, METADATA, DAN RINGKASAN
# [LABEL] penyimpanan model final, metadata pipeline, dan ringkasan hasil training.
# ══════════════════════════════════════════════════════════════════════════════

# [LABEL] mulai penyimpanan model final, metadata, dan ringkasan training.
sep("BAGIAN 8 — SIMPAN MODEL DAN METADATA")

# [LABEL] menentukan lokasi penyimpanan model arsip training.
model_path = os.path.join(OUTPUT_DIR, "catboost_model_4skor.cbm")
# [LABEL] menentukan lokasi penyimpanan model final untuk aplikasi Streamlit.
final_model_path = os.path.join(MODEL_DIR, "catboost_final.cbm")

# [LABEL] menyimpan model CatBoost ke folder outputs/training.
model.save_model(model_path)
# [LABEL] menyimpan model final ke folder models agar bisa dipakai app.py.
model.save_model(final_model_path)

print(f"\n  [MODEL] Arsip training : {model_path}")
print(f"  [MODEL] Model final    : {final_model_path}")

# [LABEL] membuat daftar fitur final model.
fitur_final_df = pd.DataFrame({
    "urutan": range(1, len(SCORE_FEATURES) + 1),
    "fitur": SCORE_FEATURES,
    "tipe": "numerik_skor",
    "asal": "18 variabel bersih yang diringkas menjadi 4 skor",
})
fitur_final_df.to_csv(os.path.join(OUTPUT_DIR, "15_fitur_final_4_skor.csv"), index=False)

# Metadata dibuat cukup lengkap agar app.py, evaluasi, SHAP, robustness, dan ablation
# nanti bisa membaca pipeline yang sama.
# [LABEL] membuat metadata lengkap pipeline training untuk evaluasi, SHAP, robustness, ablation, dan aplikasi.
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

# [LABEL] menyimpan metadata lengkap ke outputs/training.
joblib.dump(meta, meta_path)
# [LABEL] menyimpan metadata final ke folder models untuk aplikasi.
joblib.dump(meta, final_meta_path)

print(f"  [META] Arsip metadata : {meta_path}")
print(f"  [META] Metadata final : {final_meta_path}")

# Simpan metadata ringan JSON tanpa dataframe besar
# [LABEL] membuat metadata ringkas format JSON tanpa objek besar seperti DataFrame.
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
# [LABEL] menyusun ringkasan akhir training dalam file TXT.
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
summary_lines.append("- models/catboost_final.cbm")
summary_lines.append("- models/model_metadata.pkl")
summary_lines.append("- outputs/training/pipeline_meta.pkl")
summary_lines.append("- outputs/training/00_cleaning_summary.csv")
summary_lines.append("- outputs/training/04_dataset_18_variabel_bersih.csv")
summary_lines.append("- outputs/training/06_mapping_komponen_4_skor.csv")
summary_lines.append("- outputs/training/09_dataset_final_4_skor.csv")
summary_lines.append("- outputs/training/12_metrik_awal_holdout.csv")
summary_lines.append("- outputs/training/13_classification_report_test.txt")
summary_lines.append("- outputs/training/14_feature_importance_4_skor.csv")
summary_lines.append("")
summary_lines.append("H. OUTPUT VISUAL TAMBAHAN")
summary_lines.append("-" * 92)
summary_lines.append("- 01_distribusi_target.png")
summary_lines.append("- 02_ringkasan_pembersihan_data.png")
summary_lines.append("- 03_ringkasan_seleksi_variabel.png")
summary_lines.append("- 04_distribusi_4_skor.png")
summary_lines.append("- 05_pembagian_data_train_test_validasi.png")
summary_lines.append("- 06_kurva_training_f1.png")
summary_lines.append("- 07_threshold_tuning_f1_tidak_layak.png")
summary_lines.append("- 08_confusion_matrix_test.png")
summary_lines.append("- 09_roc_curve_test.png")
summary_lines.append("- 10_feature_importance_4_skor.png")
summary_lines.append("- 11_kfold_validation_metrics.png")
summary_lines.append("- 12_multi_random_state_distribution.png")
summary_lines.append("- 13_train_test_gap_analysis.png")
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

# [LABEL] menggabungkan seluruh baris ringkasan akhir training.
summary_text = "\n".join(summary_lines)
with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_TRAINING_FINAL_4SKOR.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)

print("\n" + summary_text)

# [LABEL] menandai bahwa seluruh pipeline training sudah selesai dijalankan.
sep("SELESAI")
print(f"  Model final        : {final_model_path}")
print(f"  Metadata final     : {final_meta_path}")
print(f"  Output training    : {OUTPUT_DIR}")
print("\n  Langkah berikutnya:")
print("  1. Jalankan evaluasi_validasi_model.py yang nanti kita revisi untuk 4 skor")
print("  2. Jalankan pengujian_robustness_model.py yang nanti kita revisi untuk 4 skor")
print("  3. Jalankan interpretasi_shap.py yang nanti kita revisi untuk 4 skor")
print("  4. Baru update app.py Streamlit")
