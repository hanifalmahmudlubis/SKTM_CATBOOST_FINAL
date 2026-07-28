"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    eksperimentrainingoutlier.py                              ║
║  Eksperimen Training CatBoost dengan Preprocessing Outlier                  ║
║  Alur: preprocessing Bab III → IQR outlier → 4 skor → CatBoost              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  PREPROCESSING DATA SESUAI BAB III                                           ║
║   1. Load dataset.                                                           ║
║   2. Validasi struktur dataset dan kolom wajib.                              ║
║   3. Pemeriksaan jumlah kolom.                                               ║
║   4. Validasi tipe data.                                                     ║
║   5. Normalisasi data teks.                                                  ║
║   6. Pemeriksaan missing value.                                              ║
║   7. Deteksi data duplikat.                                                  ║
║   8. Penghapusan 28 data duplikat.                                           ║
║   9. Pemeriksaan kolom konstan.                                              ║
║  10. Penghapusan fitur yang berpotensi menyebabkan data leakage.            ║
║  11. Penghapusan dua kolom konstan.                                          ║
║  12. Validasi 18 variabel final.                                             ║
║  13. Mapping kategori menjadi nilai numerik.                                 ║
║  14. Pemeriksaan unknown/unmapped values.                                    ║
║  15. Pembentukan skor kondisi hunian.                                        ║
║  16. Pembentukan skor kemampuan dasar.                                       ║
║  17. Pembentukan skor aset kendaraan.                                        ║
║  18. Pembentukan skor pendidikan dan pekerjaan.                              ║
║  19. Encoding target.                                                        ║
║  20. Penyimpanan dataset hasil preprocessing.                                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  CATATAN EKSPERIMEN OUTLIER                                                  ║
║  - Outlier diperiksa dengan metode IQR 1,5 pada variabel numerik final.      ║
║  - Baris yang memiliki sedikitnya satu outlier dihapus untuk eksperimen.     ║
║  - Parameter model, random state, split, mapping, dan threshold tetap.       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan: python eksperimentrainingoutlier.py                               ║
║  Output: outputs/eksperimen/eksperimentrainingoutlier/                       ║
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
OUTPUT_DIR = r"C:\Users\MSIGAMING\Documents\POLMED\SKRIPSI\PROGRAM\SKTM_CATBOOST_FINAL\outputs\eksperimen\eksperimentrainingoutlier"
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
# Konfigurasi validasi tipe data (audit-only, tanpa mengubah DataFrame)
# ─────────────────────────────────────────────────────────────────────────────
EXPECTED_NUMERIC_COLS = [
    "gaji",
    "konsumsi listrik",
    "frekuensi makan per hari",
    "jumlah kenderaan",
]

EXPECTED_CATEGORICAL_COLS = [
    col for col in (RAW_21_FEATURES + [TARGET_COL])
    if col not in EXPECTED_NUMERIC_COLS
]

EXPECTED_DUPLICATE_COUNT = 28

# Konfigurasi eksperimen preprocessing outlier.
# Outlier diperiksa setelah 18 variabel final terbentuk dan sebelum mapping skor.
OUTLIER_PREPROCESSING_APPLIED = True
OUTLIER_METHOD = "IQR"
OUTLIER_IQR_FACTOR = 1.5
OUTLIER_ACTION = "remove"
OUTLIER_NUMERIC_COLS = [
    "konsumsi listrik",
    "frekuensi makan per hari",
    "jumlah kenderaan",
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


def validasi_tipe_data(df_input: pd.DataFrame) -> pd.DataFrame:
    """
    Memeriksa tipe data setiap kolom tanpa mengubah isi DataFrame.

    Prinsip audit-only:
    - Tidak melakukan astype(), fillna(), imputasi, atau konversi permanen.
    - Kolom numerik yang tersimpan sebagai object tetap diperiksa apakah seluruh
      nilai non-null dapat dibaca sebagai angka.
    - Hasil pemeriksaan hanya dicetak dan disimpan sebagai laporan CSV.

    Karena fungsi ini tidak memodifikasi data, hasil mapping, pembentukan skor,
    split data, training CatBoost, threshold, dan akurasi tidak berubah.
    """
    rows = []

    for col in df_input.columns:
        series = df_input[col]
        actual_dtype = str(series.dtype)
        non_null = series.dropna()
        sample_values = non_null.astype(str).head(5).tolist()

        if col in EXPECTED_NUMERIC_COLS:
            expected_type = "numerik"
            converted = pd.to_numeric(non_null, errors="coerce")
            invalid_count = int(converted.isna().sum())
            convertible_count = int(len(non_null) - invalid_count)

            if pd.api.types.is_numeric_dtype(series):
                status = "sesuai"
                note = "Kolom telah terbaca sebagai tipe numerik."
            elif invalid_count == 0:
                status = "sesuai_secara_nilai"
                note = (
                    "Kolom tersimpan sebagai non-numerik, tetapi seluruh nilai "
                    "non-null dapat dibaca sebagai angka. Tidak dilakukan konversi."
                )
            else:
                status = "perlu_perhatian"
                note = (
                    f"Terdapat {invalid_count} nilai non-null yang tidak dapat "
                    "dibaca sebagai angka. Data tidak diubah oleh audit ini."
                )
        elif col in EXPECTED_CATEGORICAL_COLS:
            expected_type = "kategorikal/teks"
            invalid_count = 0
            convertible_count = int(len(non_null))
            is_text_like = (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
                or pd.api.types.is_bool_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)
            )

            if is_text_like:
                status = "sesuai"
                note = "Kolom terbaca sebagai kategorikal/teks."
            else:
                status = "perlu_perhatian"
                note = (
                    "Kolom yang secara konsep kategorikal terbaca sebagai tipe "
                    "non-teks. Audit tidak mengubah tipe data."
                )
        else:
            expected_type = "tidak_didefinisikan"
            invalid_count = 0
            convertible_count = int(len(non_null))
            status = "kolom_tambahan"
            note = "Kolom tidak termasuk struktur wajib yang didefinisikan."

        rows.append({
            "kolom": col,
            "tipe_diharapkan": expected_type,
            "dtype_aktual": actual_dtype,
            "status_validasi": status,
            "jumlah_data": int(len(series)),
            "jumlah_non_null": int(series.notna().sum()),
            "jumlah_missing": int(series.isna().sum()),
            "jumlah_nilai_unik": int(series.nunique(dropna=True)),
            "jumlah_nilai_valid_atau_convertible": convertible_count,
            "jumlah_nilai_tidak_valid": invalid_count,
            "contoh_nilai": " | ".join(sample_values),
            "keterangan": note,
        })

    return pd.DataFrame(rows)



def deteksi_outlier_iqr(
    df_input: pd.DataFrame,
    columns: List[str],
    factor: float = 1.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Mendeteksi outlier dengan metode Interquartile Range (IQR).

    Rumus:
        IQR = Q3 - Q1
        batas_bawah = Q1 - factor × IQR
        batas_atas  = Q3 + factor × IQR

    Prinsip eksperimen:
    - Hanya variabel numerik final yang tetap digunakan dalam pembentukan skor
      yang diperiksa.
    - Kolom gaji tidak digunakan karena telah dihapus sebagai fitur leakage.
    - Jika IQR = 0, deteksi pada kolom tersebut dilewati agar kategori numerik
      diskrit dengan variasi sangat rendah tidak menghapus data secara berlebihan.
    - Fungsi mengembalikan laporan, detail baris outlier, mask baris outlier,
      dan matriks indikator outlier per kolom.
    """
    indicator_df = pd.DataFrame(False, index=df_input.index, columns=columns)
    summary_rows = []

    for col in columns:
        if col not in df_input.columns:
            raise ValueError(f"Kolom outlier tidak ditemukan: {col}")

        numeric = pd.to_numeric(df_input[col], errors="coerce")
        valid = numeric.dropna()

        if valid.empty:
            q1 = q3 = iqr = lower = upper = np.nan
            col_mask = pd.Series(False, index=df_input.index)
            status = "dilewati_tanpa_data_numerik"
        else:
            q1 = float(valid.quantile(0.25))
            q3 = float(valid.quantile(0.75))
            iqr = float(q3 - q1)

            if np.isclose(iqr, 0.0):
                lower = q1
                upper = q3
                col_mask = pd.Series(False, index=df_input.index)
                status = "dilewati_iqr_nol"
            else:
                lower = float(q1 - factor * iqr)
                upper = float(q3 + factor * iqr)
                col_mask = ((numeric < lower) | (numeric > upper)).fillna(False)
                status = "diperiksa"

        indicator_df[col] = col_mask.astype(bool)

        outlier_values = numeric[col_mask].dropna()
        summary_rows.append({
            "kolom": col,
            "metode": OUTLIER_METHOD,
            "faktor_iqr": factor,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "batas_bawah": lower,
            "batas_atas": upper,
            "jumlah_data_numerik": int(valid.shape[0]),
            "jumlah_outlier": int(col_mask.sum()),
            "persentase_outlier": round(float(col_mask.mean() * 100), 4),
            "nilai_min_outlier": float(outlier_values.min()) if not outlier_values.empty else np.nan,
            "nilai_max_outlier": float(outlier_values.max()) if not outlier_values.empty else np.nan,
            "status": status,
        })

    row_outlier_mask = indicator_df.any(axis=1)

    detail_df = df_input.loc[row_outlier_mask].copy()
    detail_df.insert(0, "row_index_sebelum_outlier", detail_df.index)

    for col in columns:
        detail_df[f"is_outlier__{col}"] = (
            indicator_df.loc[row_outlier_mask, col].astype(int).values
        )

    detail_df["jumlah_kolom_outlier"] = (
        indicator_df.loc[row_outlier_mask].sum(axis=1).astype(int).values
    )

    return (
        pd.DataFrame(summary_rows),
        detail_df,
        row_outlier_mask,
        indicator_df,
    )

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
# BAGIAN 4 — PREPROCESSING DATA: 20 TAHAP SESUAI BAB III
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 4 — PREPROCESSING DATA SESUAI BAB III")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 1/20 — LOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 1/20 — LOAD DATASET")

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {FILE_PATH}\n"
        f"Letakkan file Excel di folder yang sama dengan script ini."
    )

df = pd.read_excel(FILE_PATH)
n_rows_awal = len(df)
n_cols_awal = df.shape[1]

print(f"\n  Dataset berhasil dibaca: {FILE_PATH}")
print(f"  Ukuran awal             : {df.shape[0]} baris × {df.shape[1]} kolom")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 2/20 — VALIDASI STRUKTUR DATASET DAN KOLOM WAJIB
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 2/20 — VALIDASI STRUKTUR DATASET DAN KOLOM WAJIB")
cek_kolom_wajib(df)
print("\n  ✔ Seluruh 21 variabel administrasi dan 1 target tersedia.")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 3/20 — PEMERIKSAAN JUMLAH KOLOM
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 3/20 — PEMERIKSAAN JUMLAH KOLOM")
print(f"\n  Jumlah kolom aktual     : {df.shape[1]}")
print("  Jumlah kolom diharapkan : 22 kolom = 21 variabel + 1 target")

if df.shape[1] != 22:
    print(f"  [PERINGATAN] Jumlah kolom aktual {df.shape[1]}, bukan 22.")
    print("  Script tetap berjalan selama semua kolom wajib tersedia.")
else:
    print("  ✔ Jumlah kolom sesuai struktur dataset penelitian.")

print("\n  Daftar kolom awal:")
for i, col in enumerate(df.columns, 1):
    print(f"    {i:>2}. {col}")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 4/20 — VALIDASI TIPE DATA
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 4/20 — VALIDASI TIPE DATA")
dtype_validation_df = validasi_tipe_data(df)
dtype_validation_path = os.path.join(OUTPUT_DIR, "00_validasi_tipe_data.csv")
dtype_validation_df.to_csv(dtype_validation_path, index=False)

print("\n  Validasi tipe data selesai (audit-only, tanpa mengubah data).")
print(f"  [AUDIT] {dtype_validation_path}")
print("\n  Ringkasan status validasi tipe data:")
print(dtype_validation_df["status_validasi"].value_counts(dropna=False).to_string())

attention_dtype = dtype_validation_df[
    dtype_validation_df["status_validasi"].isin(["perlu_perhatian", "kolom_tambahan"])
]
if not attention_dtype.empty:
    print("\n  [PERINGATAN] Terdapat kolom yang perlu diperiksa pada laporan tipe data:")
    print(attention_dtype[["kolom", "tipe_diharapkan", "dtype_aktual", "status_validasi"]].to_string(index=False))
else:
    print("\n  ✔ Seluruh tipe data sesuai atau dapat dibaca sesuai kebutuhan pemrosesan.")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 5/20 — NORMALISASI DATA TEKS
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 5/20 — NORMALISASI DATA TEKS")
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(normalisasi_teks)

print("\n  ✔ Nilai teks dinormalisasi: strip + lowercase.")


# AUDIT PENDUKUNG — NILAI KATEGORI AKTUAL PADA DATASET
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
print(f"  [AUDIT] {os.path.join(OUTPUT_DIR, '00_audit_kategori_aktual_dataset.csv')}")


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 6/20 — PEMERIKSAAN MISSING VALUE
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 6/20 — PEMERIKSAAN MISSING VALUE")
missing_df = (
    df.isna().sum()
    .reset_index()
    .rename(columns={"index": "kolom", 0: "jumlah_missing"})
)
missing_df["persentase_missing"] = (missing_df["jumlah_missing"] / len(df) * 100).round(4)
missing_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

missing_total = int(missing_df["jumlah_missing"].sum())
print(f"\n  Missing value total : {missing_total}")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 7/20 — DETEKSI DATA DUPLIKAT
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 7/20 — DETEKSI DATA DUPLIKAT")
duplicate_mask = df.duplicated()
duplicate_count = int(duplicate_mask.sum())
duplicate_rows = df[duplicate_mask].copy()
duplicate_rows.to_csv(os.path.join(OUTPUT_DIR, "02_data_duplikat_dihapus.csv"), index=False)

print(f"  Baris duplikat      : {duplicate_count}")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 8/20 — PENGHAPUSAN 28 DATA DUPLIKAT
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 8/20 — PENGHAPUSAN 28 DATA DUPLIKAT")
if duplicate_count == EXPECTED_DUPLICATE_COUNT:
    print(f"\n  ✔ Jumlah duplikat sesuai Bab III: {EXPECTED_DUPLICATE_COUNT} baris.")
else:
    print(
        f"\n  [PERINGATAN] Bab III menyebut {EXPECTED_DUPLICATE_COUNT} duplikat, "
        f"sedangkan file yang dibaca menemukan {duplicate_count} duplikat."
    )
    print("  Penghapusan tetap berdasarkan hasil deteksi aktual agar tidak menghapus data valid.")

if duplicate_count > 0:
    df = df.drop_duplicates().reset_index(drop=True)

n_rows_after_dup = len(df)
print(f"  ✔ Data setelah penghapusan duplikat: {n_rows_after_dup} baris.")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 9/20 — PEMERIKSAAN KOLOM KONSTAN
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 9/20 — PEMERIKSAAN KOLOM KONSTAN")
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


print("\n  Alur seleksi kolom:")
print("    Awal     : 21 variabel + 1 target")
print("    Hapus    : gaji")
print("    Hapus    : gaji untuk makan")
print("    Hapus    : anggota keluarga penerima beasiswa")
print("    Sisa     : 18 variabel bersih + 1 target")
print("    Model    : 4 skor komposit")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 10/20 — PENGHAPUSAN FITUR DATA LEAKAGE
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 10/20 — PENGHAPUSAN FITUR DATA LEAKAGE")
for col in REMOVED_LEAKAGE_COLS:
    print(f"\n  Hapus leakage/proxy ekonomi kuat: {col}")
    df.drop(columns=[col], inplace=True)

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 11/20 — PENGHAPUSAN DUA KOLOM KONSTAN
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 11/20 — PENGHAPUSAN DUA KOLOM KONSTAN")
for col in REMOVED_CONSTANT_COLS:
    print(f"  Hapus kolom konstan/tidak informatif: {col}")
    df.drop(columns=[col], inplace=True)

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 12/20 — VALIDASI 18 VARIABEL FINAL
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 12/20 — VALIDASI 18 VARIABEL FINAL")
remaining_expected = RAW_18_FEATURES + [TARGET_COL]
missing_after_drop = [c for c in remaining_expected if c not in df.columns]
extra_after_drop = [c for c in df.columns if c not in remaining_expected]

if missing_after_drop:
    raise RuntimeError("Kolom final hilang setelah cleaning: " + str(missing_after_drop))
if extra_after_drop:
    print("  [PERINGATAN] Terdapat kolom tambahan setelah cleaning: " + str(extra_after_drop))

if len(RAW_18_FEATURES) != 18:
    raise RuntimeError(f"Konfigurasi RAW_18_FEATURES berjumlah {len(RAW_18_FEATURES)}, bukan 18.")

print(f"\n  Ukuran setelah cleaning: {df.shape[0]} baris × {df.shape[1]} kolom")
print(f"  Fitur bersih           : {len(RAW_18_FEATURES)} variabel")
print(f"  Target                 : {TARGET_COL}")
print("  ✔ Seluruh 18 variabel final tersedia.")

# Simpan dataset sebelum preprocessing outlier sebagai pembanding eksperimen.
dataset_before_outlier_path = os.path.join(
    OUTPUT_DIR,
    "04a_dataset_18_variabel_sebelum_outlier.csv",
)
df[RAW_18_FEATURES + [TARGET_COL]].to_csv(
    dataset_before_outlier_path,
    index=False,
)

# ─────────────────────────────────────────────────────────────────────────────
# EKSPERIMEN OUTLIER — PEMERIKSAAN DAN PENGHAPUSAN DENGAN METODE IQR
# ─────────────────────────────────────────────────────────────────────────────
sub("EKSPERIMEN OUTLIER — PEMERIKSAAN DAN PENGHAPUSAN IQR")

n_rows_before_outlier = len(df)

(
    outlier_summary_df,
    outlier_detail_df,
    outlier_row_mask,
    outlier_indicator_df,
) = deteksi_outlier_iqr(
    df,
    columns=OUTLIER_NUMERIC_COLS,
    factor=OUTLIER_IQR_FACTOR,
)

outlier_summary_path = os.path.join(
    OUTPUT_DIR,
    "04b_ringkasan_pemeriksaan_outlier_iqr.csv",
)
outlier_detail_path = os.path.join(
    OUTPUT_DIR,
    "04c_data_outlier_terdeteksi.csv",
)
outlier_indicator_path = os.path.join(
    OUTPUT_DIR,
    "04d_indikator_outlier_per_baris.csv",
)

outlier_summary_df.to_csv(outlier_summary_path, index=False)
outlier_detail_df.to_csv(outlier_detail_path, index=False)

outlier_indicator_output = outlier_indicator_df.astype(int).copy()
outlier_indicator_output.insert(0, "row_index_sebelum_outlier", outlier_indicator_output.index)
outlier_indicator_output["is_outlier_any"] = outlier_row_mask.astype(int).values
outlier_indicator_output.to_csv(outlier_indicator_path, index=False)

outlier_count_detected = int(outlier_row_mask.sum())
print(f"\n  Metode outlier               : {OUTLIER_METHOD}")
print(f"  Faktor IQR                   : {OUTLIER_IQR_FACTOR}")
print(f"  Kolom yang diperiksa         : {OUTLIER_NUMERIC_COLS}")
print(f"  Baris sebelum outlier        : {n_rows_before_outlier}")
print(f"  Baris terdeteksi outlier     : {outlier_count_detected}")
print(f"  [AUDIT] {outlier_summary_path}")
print(f"  [AUDIT] {outlier_detail_path}")

if OUTLIER_ACTION == "remove" and outlier_count_detected > 0:
    df = df.loc[~outlier_row_mask].reset_index(drop=True)
    print("  ✔ Baris outlier dihapus untuk eksperimen training.")
elif OUTLIER_ACTION == "remove":
    df = df.reset_index(drop=True)
    print("  ✔ Tidak ada baris outlier yang perlu dihapus.")
else:
    raise ValueError(f"OUTLIER_ACTION tidak dikenali: {OUTLIER_ACTION}")

n_rows_after_outlier = len(df)
outlier_count_removed = n_rows_before_outlier - n_rows_after_outlier

print(f"  Baris dihapus karena outlier : {outlier_count_removed}")
print(f"  Baris setelah outlier        : {n_rows_after_outlier}")

dataset_after_outlier_path = os.path.join(
    OUTPUT_DIR,
    "04e_dataset_18_variabel_setelah_outlier.csv",
)
df[RAW_18_FEATURES + [TARGET_COL]].to_csv(
    dataset_after_outlier_path,
    index=False,
)

# Nama kompatibel dengan file training lama, tetapi isinya adalah dataset
# 18 variabel setelah preprocessing outlier.
df[RAW_18_FEATURES + [TARGET_COL]].to_csv(
    os.path.join(OUTPUT_DIR, "04_dataset_18_variabel_bersih.csv"),
    index=False,
)

# Visualisasi boxplot sebelum dan sesudah preprocessing outlier.
df_before_outlier_plot = pd.read_csv(dataset_before_outlier_path)
fig, axes = plt.subplots(
    len(OUTLIER_NUMERIC_COLS),
    2,
    figsize=(12, 4 * len(OUTLIER_NUMERIC_COLS)),
)
if len(OUTLIER_NUMERIC_COLS) == 1:
    axes = np.array([axes])

for row_idx, col in enumerate(OUTLIER_NUMERIC_COLS):
    before_values = pd.to_numeric(df_before_outlier_plot[col], errors="coerce").dropna()
    after_values = pd.to_numeric(df[col], errors="coerce").dropna()

    axes[row_idx, 0].boxplot(before_values)
    axes[row_idx, 0].set_title(f"Sebelum Outlier — {col}", fontweight="bold")
    axes[row_idx, 0].set_ylabel("Nilai")

    axes[row_idx, 1].boxplot(after_values)
    axes[row_idx, 1].set_title(f"Setelah Outlier — {col}", fontweight="bold")
    axes[row_idx, 1].set_ylabel("Nilai")

fig.suptitle(
    "Perbandingan Distribusi Sebelum dan Setelah Preprocessing Outlier IQR",
    fontsize=13,
    fontweight="bold",
)
fig.tight_layout()
simpan_plot(fig, "04f_boxplot_sebelum_setelah_outlier.png")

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
    "dtype_validation_report": dtype_validation_path,
    "dtype_validation_attention_count": int(len(attention_dtype)),
    "outlier_preprocessing_applied": OUTLIER_PREPROCESSING_APPLIED,
    "outlier_method": OUTLIER_METHOD,
    "outlier_iqr_factor": OUTLIER_IQR_FACTOR,
    "outlier_action": OUTLIER_ACTION,
    "outlier_numeric_cols": ", ".join(OUTLIER_NUMERIC_COLS),
    "n_rows_before_outlier": n_rows_before_outlier,
    "outlier_count_detected": outlier_count_detected,
    "outlier_count_removed": outlier_count_removed,
    "n_rows_after_outlier": n_rows_after_outlier,
    "outlier_summary_report": outlier_summary_path,
    "outlier_detail_report": outlier_detail_path,
    "dataset_before_outlier": dataset_before_outlier_path,
    "dataset_after_outlier": dataset_after_outlier_path,
}])
cleaning_summary.to_csv(os.path.join(OUTPUT_DIR, "00_cleaning_summary.csv"), index=False)

# Visualisasi ringkasan pembersihan data
cleaning_plot_df = pd.DataFrame([
    ["Data awal", f"{n_rows_awal} baris", f"{n_cols_awal} kolom"],
    ["Duplikasi dihapus", f"{duplicate_count} baris", "-"],
    ["Data setelah duplikasi", f"{n_rows_after_dup} baris", "-"],
    ["Kolom leakage dibuang", ", ".join(REMOVED_LEAKAGE_COLS), f"{len(REMOVED_LEAKAGE_COLS)} kolom"],
    ["Kolom konstan dibuang", ", ".join(REMOVED_CONSTANT_COLS), f"{len(REMOVED_CONSTANT_COLS)} kolom"],
    ["Outlier IQR terdeteksi", f"{outlier_count_detected} baris", f"Faktor {OUTLIER_IQR_FACTOR}"],
    ["Outlier dihapus", f"{outlier_count_removed} baris", "Eksperimen preprocessing outlier"],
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
# BAGIAN 5 — MAPPING DAN PEMBENTUKAN 4 SKOR KOMPOSIT
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 13/20 — MAPPING KATEGORI MENJADI NILAI NUMERIK
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 13/20 — MAPPING KATEGORI MENJADI NILAI NUMERIK")
print("\n  Mapping kategori menggunakan fungsi map_* yang telah dipertahankan dari file asli.")
print("  Skala komponen: 0 = lebih mampu/baik, 1 = lebih rentan/buruk.")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 14/20 — AKTIVASI PENCATATAN UNKNOWN/UNMAPPED VALUES
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 14/20 — PEMERIKSAAN UNKNOWN/UNMAPPED VALUES")
print("\n  Nilai yang tidak dikenali akan dicatat otomatis selama proses mapping.")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 15-18/20 — PEMBENTUKAN EMPAT SKOR KOMPOSIT
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 15/20 — PEMBENTUKAN SKOR KONDISI HUNIAN")
print("  Komponen: tempat tinggal, atap, dinding, dinding keseluruhan, lantai, listrik.")
sub("PREPROCESSING 16/20 — PEMBENTUKAN SKOR KEMAMPUAN DASAR")
print("  Komponen: makan, gizi, berobat, bahan bakar memasak, dan sandang.")
sub("PREPROCESSING 17/20 — PEMBENTUKAN SKOR ASET KENDARAAN")
print("  Komponen: mobil, motor, jumlah kendaraan, dan kegunaan kendaraan.")
sub("PREPROCESSING 18/20 — PEMBENTUKAN SKOR PENDIDIKAN DAN PEKERJAAN")
print("  Komponen: pekerjaan, pendidikan tertinggi, dan kemampuan menyekolahkan anak.")

df_skor, detail_skor_df, mapping_skor_df = buat_4_skor(df)

pastikan_tanpa_skor_total(list(df_skor.columns))
pastikan_tanpa_skor_total(SCORE_FEATURES)

detail_skor_df.to_csv(os.path.join(OUTPUT_DIR, "05_detail_perhitungan_4_skor.csv"), index=False)
mapping_skor_df.to_csv(os.path.join(OUTPUT_DIR, "06_mapping_komponen_4_skor.csv"), index=False)

unknown_df = pd.DataFrame(UNKNOWN_SCORE_VALUES).drop_duplicates()
unknown_df.to_csv(os.path.join(OUTPUT_DIR, "07_unknown_values_mapping_skor.csv"), index=False)
print(f"  [AUDIT] {os.path.join(OUTPUT_DIR, '07_unknown_values_mapping_skor.csv')}")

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

# Simpan statistik dan dataset 4 skor sebelum encoding target.
# File ini dipertahankan agar kompatibel dengan alur/output training sebelumnya.
df_skor[SCORE_FEATURES].describe().round(4).to_csv(
    os.path.join(OUTPUT_DIR, "08_statistik_4_skor.csv")
)
df_skor[SCORE_FEATURES + [TARGET_COL]].to_csv(
    os.path.join(OUTPUT_DIR, "09_dataset_final_4_skor.csv"),
    index=False,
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
simpan_plot(fig, "04_distribusi_4_skor.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — ENCODING TARGET DAN PENYIMPANAN DATASET HASIL PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 19/20 — ENCODING TARGET
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 19/20 — ENCODING TARGET")
df_skor["target"] = df_skor[TARGET_COL].map(LABEL_MAP)

if df_skor["target"].isna().any():
    bad_values = df_skor.loc[df_skor["target"].isna(), TARGET_COL].unique().tolist()
    raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad_values))

print(f"\n  Mapping target: {LABEL_MAP}")
print("  ✔ Target berhasil diubah menjadi nilai numerik 0 dan 1.")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING 20/20 — PENYIMPANAN DATASET HASIL PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
sub("PREPROCESSING 20/20 — PENYIMPANAN DATASET HASIL PREPROCESSING")
preprocessed_dataset_path = os.path.join(
    OUTPUT_DIR,
    "09_dataset_hasil_preprocessing_dengan_target_encoded.csv",
)
df_skor[SCORE_FEATURES + [TARGET_COL, "target"]].to_csv(
    preprocessed_dataset_path,
    index=False,
)
print(f"\n  [DATASET] {preprocessed_dataset_path}")
print("  ✔ Seluruh 20 tahap preprocessing telah selesai.")
print("  ✔ Preprocessing outlier IQR telah diterapkan pada file eksperimen ini.")

sep("PREPROCESSING SELESAI — KODE TRAINING DIMULAI DI BAWAH INI")

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — PERSIAPAN DATA TRAINING DAN SPLIT DATA
# ══════════════════════════════════════════════════════════════════════════════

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
simpan_plot(fig, "05_pembagian_data_train_test_validasi.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — TRAINING CATBOOST (KODE MODEL TETAP)
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 8 — TRAINING CATBOOST DENGAN 4 SKOR")

pool_train = Pool(X_tr, y_tr)
pool_val = Pool(X_val, y_val)
pool_test = Pool(X_test, y_test)

print("\n  Parameter CatBoost:")
for k, v in CB_PARAMS.items():
    print(f"    {k:<24}: {v}")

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
        simpan_plot(fig, "06_kurva_training_f1.png")
except Exception as e:
    print(f"  [INFO] Kurva training dilewati: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — THRESHOLD TUNING DAN EVALUASI AWAL HOLD-OUT
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 7 — THRESHOLD TUNING DAN EVALUASI AWAL")

prob_val = model.predict_proba(pool_val)[:, 1]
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
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 8B — VALIDASI TAMBAHAN: K-FOLD, MULTI-RS, DAN GAP")

# K-Fold validation ringkas
K_FOLD = 5
skf = StratifiedKFold(n_splits=K_FOLD, shuffle=True, random_state=RANDOM_STATE)
kfold_rows = []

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
MULTI_RS = list(range(1, 31))
multi_rows = []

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
# ══════════════════════════════════════════════════════════════════════════════

sep("BAGIAN 9 — SIMPAN MODEL DAN METADATA EKSPERIMEN")

model_path = os.path.join(OUTPUT_DIR, "catboost_model_4skor_outlier.cbm")
final_model_path = os.path.join(MODEL_DIR, "catboost_eksperimen_outlier.cbm")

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
    "model_variant": "CatBoost Eksperimen 4 Skor dengan Preprocessing Outlier IQR",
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
        "dtype_validation_report": dtype_validation_path,
        "dtype_validation_attention_count": int(len(attention_dtype)),
        "outlier_preprocessing_applied": OUTLIER_PREPROCESSING_APPLIED,
        "outlier_method": OUTLIER_METHOD,
        "outlier_iqr_factor": OUTLIER_IQR_FACTOR,
        "outlier_action": OUTLIER_ACTION,
        "outlier_numeric_cols": OUTLIER_NUMERIC_COLS,
        "n_rows_before_outlier": n_rows_before_outlier,
        "outlier_count_detected": outlier_count_detected,
        "outlier_count_removed": outlier_count_removed,
        "n_rows_after_outlier": n_rows_after_outlier,
        "outlier_summary_report": outlier_summary_path,
        "outlier_detail_report": outlier_detail_path,
        "dataset_before_outlier": dataset_before_outlier_path,
        "dataset_after_outlier": dataset_after_outlier_path,
        "preprocessed_dataset_path": preprocessed_dataset_path,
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

meta_path = os.path.join(OUTPUT_DIR, "pipeline_meta_outlier.pkl")
final_meta_path = os.path.join(MODEL_DIR, "model_metadata_eksperimen_outlier.pkl")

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
summary_lines.append("RINGKASAN EKSPERIMEN TRAINING OUTLIER — 4 SKOR")
summary_lines.append("=" * 92)
summary_lines.append("")
summary_lines.append("A. ALUR DATA")
summary_lines.append("-" * 92)
summary_lines.append(f"Dataset awal                    : {n_rows_awal} baris × {n_cols_awal} kolom")
summary_lines.append(f"Laporan validasi tipe data      : {dtype_validation_path}")
summary_lines.append(f"Kolom perlu perhatian dtype     : {len(attention_dtype)}")
summary_lines.append(f"Preprocessing outlier           : Diterapkan ({OUTLIER_METHOD}, faktor {OUTLIER_IQR_FACTOR})")
summary_lines.append(f"Kolom pemeriksaan outlier       : {', '.join(OUTLIER_NUMERIC_COLS)}")
summary_lines.append(f"Data sebelum outlier            : {n_rows_before_outlier} baris")
summary_lines.append(f"Outlier terdeteksi              : {outlier_count_detected} baris")
summary_lines.append(f"Outlier dihapus                 : {outlier_count_removed} baris")
summary_lines.append(f"Data setelah outlier            : {n_rows_after_outlier} baris")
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
summary_lines.append(f"- {final_model_path}")
summary_lines.append(f"- {final_meta_path}")
summary_lines.append(f"- {meta_path}")
summary_lines.append(f"- {os.path.join(OUTPUT_DIR, '00_cleaning_summary.csv')}")
summary_lines.append(f"- {outlier_summary_path}")
summary_lines.append(f"- {outlier_detail_path}")
summary_lines.append(f"- {dataset_before_outlier_path}")
summary_lines.append(f"- {dataset_after_outlier_path}")
summary_lines.append(f"- {os.path.join(OUTPUT_DIR, '09_dataset_final_4_skor.csv')}")
summary_lines.append(f"- {os.path.join(OUTPUT_DIR, '12_metrik_awal_holdout.csv')}")
summary_lines.append(f"- {os.path.join(OUTPUT_DIR, '13_classification_report_test.txt')}")
summary_lines.append(f"- {os.path.join(OUTPUT_DIR, '14_feature_importance_4_skor.csv')}")
summary_lines.append("")
summary_lines.append("H. OUTPUT VISUAL TAMBAHAN")
summary_lines.append("-" * 92)
summary_lines.append("- 01_distribusi_target.png")
summary_lines.append("- 02_ringkasan_pembersihan_data.png")
summary_lines.append("- 03_ringkasan_seleksi_variabel.png")
summary_lines.append("- 04_distribusi_4_skor.png")
summary_lines.append("- 04f_boxplot_sebelum_setelah_outlier.png")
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
summary_lines.append("Outlier diperiksa pada variabel numerik final menggunakan metode IQR 1,5.")
summary_lines.append("Baris yang memiliki sedikitnya satu outlier dihapus hanya pada file eksperimen ini.")
summary_lines.append("Model eksperimen tidak menggunakan 18 variabel mentah secara langsung.")
summary_lines.append("Model eksperimen hanya menggunakan 4 skor komposit.")
summary_lines.append("Dengan demikian, tidak terjadi double reading antara fitur mentah dan skor.")
summary_lines.append("Gaji tetap dibuang karena berisiko leakage/proxy target ekonomi.")
summary_lines.append("Atap dan mampu beli baju 2x setahun masuk kembali sebagai komponen skor,")
summary_lines.append("bukan sebagai fitur mentah langsung.")

summary_text = "\n".join(summary_lines)
with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_EKSPERIMEN_TRAINING_OUTLIER.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)

print("\n" + summary_text)

sep("SELESAI")
print(f"  Model final        : {final_model_path}")
print(f"  Metadata final     : {final_meta_path}")
print(f"  Output eksperimen  : {OUTPUT_DIR}")
print("\n  Langkah berikutnya:")
print("  1. Jalankan evaluasi_validasi_model.py yang nanti kita revisi untuk 4 skor")
print("  2. Jalankan pengujian_robustness_model.py yang nanti kita revisi untuk 4 skor")
print("  3. Jalankan interpretasi_shap.py yang nanti kita revisi untuk 4 skor")
print("  4. Baru update app.py Streamlit")
