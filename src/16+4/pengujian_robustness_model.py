"""
pengujian_robustness_model.py
==============================
Validasi Reliabilitas dan Kestabilan Model — CatBoostClassifier SKTM
====================================================================

Tujuan file:
    Menguji apakah performa model CatBoost SKTM stabil, konsisten, dan
    tidak hanya terlihat tinggi karena data leakage, pemilihan random_state
    yang kebetulan bagus, atau overfitting. Ya, model yang terlalu sempurna
    kadang bukan pintar, cuma curang dengan cara yang rapi.

Cakupan:
    BAGIAN 1 — Audit Data Leakage
               - Korelasi fitur terhadap target
               - One-node Decision Tree leakage detection
               - Visualisasi leakage
    BAGIAN 2 — Persiapan Dataset Bersih + 4 Skor Komposit untuk Robustness Test
    BAGIAN 3 — Baseline Robustness: Train vs Test Gap
    BAGIAN 4 — Learning Curve
    BAGIAN 5 — Stability Test Multi-Random-State
               - Checkpoint jumlah RS: 1, 5, 10, 20, 50, 70, 100
               - Mean Accuracy, Mean F1-score, Mean ROC-AUC
               - Standar deviasi antar random state
               - Train vs Test Gap
    BAGIAN 6 — Analisis Tren Stabilitas Performa Model
               - Apakah performa semakin stabil saat jumlah RS bertambah
               - Perubahan standar deviasi seiring peningkatan jumlah RS
               - Konsistensi generalisasi model
    BAGIAN 7 — Robustness Summary per Checkpoint RS
    BAGIAN 8 — Simpan Output CSV, TXT, dan Grafik

Catatan penting:
    Metrik accuracy, F1-score, dan ROC-AUC di file ini dipakai hanya dalam
    konteks robustness, stabilitas, dan konsistensi model. Evaluasi performa
    utama tetap berada di evaluasi_validasi_model.py.

Dataset:
    DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx

Output:
    outputs/robustness/

Model final yang diuji:
    CatBoost regularized dengan 16 fitur asli bersih + 4 skor komposit.
    skor_kerentanan_total tidak digunakan agar tidak terjadi overlap bertingkat.

Jalankan:
    python pengujian_robustness_model.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — IMPORT LIBRARY & KONFIGURASI GLOBAL
# ══════════════════════════════════════════════════════════════════════════════

import os
import time
import warnings
from math import sqrt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from catboost import CatBoostClassifier, Pool

try:
    from scipy.stats import chi2_contingency
except Exception:
    chi2_contingency = None

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Path dan kolom utama
# ─────────────────────────────────────────────────────────────────────────────
FILE_PATH = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_NAMES = ["Tidak Layak (0)", "Layak (1)"]

# Kolom yang tidak informatif karena nilainya konstan
KONSTAN_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

# Kolom yang telah ditandai sebagai leakage pada training.py
LEAKAGE_COLS = [
    "gaji",
    "atap",
    "mampu beli baju 2x setahun",
]

# Empat skor komposit final yang mengikuti training.py terbaru.
# Catatan: skor_kerentanan_total sengaja TIDAK dipakai agar tidak terjadi
# overlap bertingkat antara skor total dan skor penyusunnya.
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

# Parameter model dibuat sama arahnya dengan training.py/evaluasi_validasi_model.py
CB_PARAMS = {
    "iterations": 700,
    "learning_rate": 0.05,
    "depth": 4,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 60,
    "l2_leaf_reg": 8,
    "random_strength": 2,
    "rsm": 0.8,
    "verbose": False,
}

RANDOM_STATE_BASELINE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20
TARGET_METRIK = 0.85

# Checkpoint jumlah random state yang diminta
CHECKPOINT_RS = [1, 5, 10, 20, 50, 70, 100]
RANDOM_STATES = list(range(1, max(CHECKPOINT_RS) + 1))

# Ukuran training untuk learning curve
LEARNING_CURVE_SIZES = [0.20, 0.40, 0.60, 0.80, 1.00]

# Folder output
OUTPUT_DIR = os.path.join("outputs", "robustness")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Palet warna konsisten dengan file sebelumnya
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
# FUNGSI UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

def sep(teks, lebar=78):
    """Cetak separator bagian utama."""
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)


def sub(teks):
    """Cetak separator sub-bagian."""
    print(f"\n  {'─' * 70}")
    print(f"  {teks}")
    print(f"  {'─' * 70}")


def simpan_plot(fig, nama_file):
    """Simpan figure ke folder output."""
    path = os.path.join(OUTPUT_DIR, nama_file)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] -> {path}")
    return path


def simpan_csv(df, nama_file):
    """Simpan dataframe ke CSV."""
    path = os.path.join(OUTPUT_DIR, nama_file)
    df.to_csv(path, index=False)
    print(f"  [CSV]  -> {path}")
    return path


def normalisasi_teks(x):
    """Rapikan nilai teks agar mapping skor dan target konsisten."""
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def skor_nilai(value, mapping, default=0.0):
    """Ambil skor dari mapping, aman untuk nilai string/numerik."""
    if pd.isna(value):
        return default

    if value in mapping:
        return mapping[value]

    value_str = str(value).strip().lower()
    return mapping.get(value_str, default)


def normalisasi_skor(nilai, maksimum):
    """Normalisasi skor mentah ke rentang 0–100."""
    if maksimum <= 0:
        return 0.0
    return round((nilai / maksimum) * 100, 4)


def skor_listrik(value):
    """Skor konsumsi listrik. Semakin kecil daya, semakin rentan."""
    try:
        v = float(value)
    except Exception:
        return 0.0

    if v <= 450:
        return 2.0
    if v <= 900:
        return 1.0
    return 0.0


def skor_jumlah_kenderaan(value):
    """Skor jumlah kendaraan. Semakin sedikit kendaraan, semakin rentan."""
    try:
        v = int(value)
    except Exception:
        return 0.0

    if v <= 0:
        return 2.0
    if v == 1:
        return 1.0
    return 0.0


def pastikan_tanpa_skor_total(dataframe, daftar_fitur=None):
    """
    Validasi keras agar skor_kerentanan_total atau skor total lain tidak ikut
    masuk ke pipeline robustness final.
    """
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


def tambah_4_skor_komposit(df_input):
    """
    Membuat 4 skor komposit final:
    1. skor_kondisi_hunian
    2. skor_kemampuan_dasar
    3. skor_aset_kendaraan
    4. skor_pendidikan_pekerjaan

    Tidak membuat skor_kerentanan_total.
    """
    df_skor = df_input.copy()

    # Mapping skor kondisi hunian
    map_tempat_tinggal = {
        "menumpang": 3.0,
        "menyewa": 2.0,
        "milik sendiri": 0.0,
    }
    map_dinding = {
        "kayu": 3.0,
        "tembok kualitas rendah": 2.0,
        "tembok kualitas baik": 0.0,
    }
    map_dinding_keseluruhan = {
        "plester": 1.0,
        "beton": 0.0,
    }
    map_lantai = {
        "semen": 2.0,
        "keramik": 0.0,
    }
    map_bahan_bakar = {
        "kayu bakar": 2.0,
        "gas 3 kg": 1.0,
    }

    # Mapping skor kemampuan dasar
    map_tidak_iya = {
        "tidak": 2.0,
        "iya": 0.0,
    }
    map_frekuensi_makan = {
        2: 2.0,
        3: 0.0,
        "2": 2.0,
        "3": 0.0,
    }

    # Mapping skor aset kendaraan
    map_punya_mobil = {
        "tidak": 2.0,
        "iya": 0.0,
    }
    map_punya_motor = {
        "tidak": 1.0,
        "iya": 0.0,
    }
    map_kegunaan_kenderaan = {
        "tidak punya kenderaan": 2.0,
        "untuk bekerja": 1.0,
        "untuk mobilitas": 0.0,
    }

    # Mapping skor pendidikan dan pekerjaan
    map_pendidikan = {
        "sd": 3.0,
        "smp": 2.0,
        "sma": 1.0,
        "smk": 1.0,
        "d3": 0.0,
        "s1": 0.0,
    }
    map_pekerjaan = {
        "pemulung": 3.0,
        "pekerja lepas": 3.0,
        "buruh": 2.0,
        "tukang": 2.0,
        "pengemudi": 2.0,
        "sektor agro": 2.0,
        "pekerja jasa": 1.0,
        "pedagang": 1.0,
        "keamanan": 1.0,
        "karyawan": 0.0,
        "mandor": 0.0,
    }

    skor_kondisi_hunian = []
    skor_kemampuan_dasar = []
    skor_aset_kendaraan = []
    skor_pendidikan_pekerjaan = []

    for _, row in df_skor.iterrows():
        # A. Skor kondisi hunian, maksimum 11
        raw_hunian = 0.0
        raw_hunian += skor_nilai(row.get("tempat tinggal"), map_tempat_tinggal)
        raw_hunian += skor_nilai(row.get("dinding"), map_dinding)
        raw_hunian += skor_nilai(row.get("dinding keseluruhan"), map_dinding_keseluruhan)
        raw_hunian += skor_nilai(row.get("lantai"), map_lantai)
        raw_hunian += skor_nilai(row.get("bahan bakar memasak sehari hari"), map_bahan_bakar)
        skor_kondisi_hunian.append(normalisasi_skor(raw_hunian, 11.0))

        # B. Skor kemampuan dasar, maksimum 10
        raw_dasar = 0.0
        raw_dasar += skor_nilai(row.get("mampu berobat"), map_tidak_iya)
        raw_dasar += skor_nilai(row.get("mampu menyekolahkan anak"), map_tidak_iya)
        raw_dasar += skor_nilai(row.get("mampu beli makan yang bergizi"), map_tidak_iya)
        raw_dasar += skor_nilai(row.get("frekuensi makan per hari"), map_frekuensi_makan)
        raw_dasar += skor_listrik(row.get("konsumsi listrik"))
        skor_kemampuan_dasar.append(normalisasi_skor(raw_dasar, 10.0))

        # C. Skor aset kendaraan, maksimum 7
        raw_kend = 0.0
        raw_kend += skor_nilai(row.get("punya mobil"), map_punya_mobil)
        raw_kend += skor_nilai(row.get("punya motor"), map_punya_motor)
        raw_kend += skor_jumlah_kenderaan(row.get("jumlah kenderaan"))
        raw_kend += skor_nilai(row.get("kegunaan kenderaan"), map_kegunaan_kenderaan)
        skor_aset_kendaraan.append(normalisasi_skor(raw_kend, 7.0))

        # D. Skor pendidikan dan pekerjaan, maksimum 6
        raw_pendidikan_pekerjaan = 0.0
        raw_pendidikan_pekerjaan += skor_nilai(row.get("pendidikan tertinggi"), map_pendidikan)
        raw_pendidikan_pekerjaan += skor_nilai(row.get("pekerjaan"), map_pekerjaan)
        skor_pendidikan_pekerjaan.append(normalisasi_skor(raw_pendidikan_pekerjaan, 6.0))

    df_skor["skor_kondisi_hunian"] = skor_kondisi_hunian
    df_skor["skor_kemampuan_dasar"] = skor_kemampuan_dasar
    df_skor["skor_aset_kendaraan"] = skor_aset_kendaraan
    df_skor["skor_pendidikan_pekerjaan"] = skor_pendidikan_pekerjaan

    pastikan_tanpa_skor_total(df_skor)
    return df_skor


def safe_roc_auc(y_true, y_prob):
    """ROC-AUC aman jika hanya ada satu kelas pada subset tertentu."""
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


def hitung_metrik(y_true, y_pred, y_prob):
    """
    Metrik yang dipakai khusus untuk robustness:
    - Accuracy
    - F1-score kelas tidak layak (kelas 0/minoritas)
    - ROC-AUC dengan probabilitas kelas layak (kelas 1)
    """
    y_pred = np.asarray(y_pred).astype(int).ravel()
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()

    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_tidak": round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "roc_auc": round(safe_roc_auc(y_true, y_prob), 4),
    }


def status_gap(nilai_gap):
    """Interpretasi sederhana untuk gap train-test."""
    nilai_gap = abs(nilai_gap)
    if nilai_gap <= 0.03:
        return "Sangat kecil"
    if nilai_gap <= 0.07:
        return "Masih wajar"
    return "Perlu dicermati"


def status_std(acc_std, f1_std, auc_std):
    """Status kestabilan berdasarkan standar deviasi antar random state."""
    if acc_std <= 0.015 and f1_std <= 0.050 and auc_std <= 0.015:
        return "STABIL"
    if acc_std <= 0.030 and f1_std <= 0.080 and auc_std <= 0.030:
        return "CUKUP STABIL"
    return "PERLU REVIEW"


def status_robust(row):
    """Ringkasan robustness per checkpoint."""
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


def cramers_v(x, y):
    """Cramer's V untuk mengukur asosiasi fitur kategorikal terhadap target."""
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


def korelasi_fitur_target(df_raw, y):
    """
    Hitung indikasi hubungan fitur-target:
    - Numerik: Pearson correlation absolut
    - Kategorikal: Cramer's V

    Catatan waras: korelasi tinggi bukan otomatis leakage, tetapi fitur dengan
    hubungan sangat ekstrem wajib diaudit. Karena rupanya komputer belum bisa
    membedakan 'fitur prediktif sah' dan 'label yang menyamar pakai jas'.
    """
    rows = []
    for col in [c for c in df_raw.columns if c != TARGET_COL]:
        s = df_raw[col]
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
            "ditandai_leakage_training": col in LEAKAGE_COLS,
            "ditandai_konstan_training": col in KONSTAN_COLS,
            "is_score_feature": col in SCORE_FEATURES,
        })

    return pd.DataFrame(rows).sort_values("target_association", ascending=False)


def one_node_leakage_detection(df_raw, y, n_splits=5):
    """
    Audit leakage dengan DecisionTreeClassifier max_depth=1.

    Makna:
        Jika satu fitur saja, dengan satu percabangan pohon, sudah menghasilkan
        accuracy/F1/AUC sangat tinggi, fitur itu patut dicurigai sebagai leakage
        atau aturan label yang terlalu langsung.
    """
    rows = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE_BASELINE)

    for col in [c for c in df_raw.columns if c != TARGET_COL]:
        s = df_raw[col]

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
            "ditandai_leakage_training": col in LEAKAGE_COLS,
            "ditandai_konstan_training": col in KONSTAN_COLS,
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


def siapkan_dataset_bersih(df_raw):
    """
    Hapus kolom konstan dan leakage, lalu tambahkan 4 skor komposit.
    Output final mengikuti training.py terbaru:
        16 fitur asli bersih + 4 skor komposit.
    """
    df = df_raw.copy()

    # Normalisasi teks agar mapping skor stabil.
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    df.drop(columns=[c for c in KONSTAN_COLS if c in df.columns], inplace=True)
    df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns], inplace=True)

    # Tambah 4 skor komposit setelah leakage dibuang.
    df = tambah_4_skor_komposit(df)

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    cat_features = [c for c in feature_cols if str(df[c].dtype) in ("object", "string", "str")]
    num_features = [c for c in feature_cols if c not in cat_features]

    pastikan_tanpa_skor_total(df, feature_cols)

    X = df[feature_cols].copy()
    y = df[TARGET_COL].map(LABEL_MAP).copy()

    return df, X, y, feature_cols, cat_features, num_features


def train_model(X_train, y_train, X_test, y_test, cat_features, random_state):
    """Train CatBoost dengan validasi internal dan kembalikan metrik train/test."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE,
        random_state=random_state,
        stratify=y_train,
    )

    pool_tr = Pool(X_tr, y_tr, cat_features=cat_features)
    pool_val = Pool(X_val, y_val, cat_features=cat_features)
    pool_test = Pool(X_test, y_test, cat_features=cat_features)

    params = CB_PARAMS.copy()
    params["random_seed"] = random_state

    model = CatBoostClassifier(**params)
    model.fit(pool_tr, eval_set=pool_val, plot=False)

    pred_tr = model.predict(pool_tr)
    prob_tr = model.predict_proba(pool_tr)[:, 1]
    pred_te = model.predict(pool_test)
    prob_te = model.predict_proba(pool_test)[:, 1]

    m_train = hitung_metrik(y_tr, pred_tr, prob_tr)
    m_test = hitung_metrik(y_test, pred_te, prob_te)

    best_score = model.get_best_score()
    best_val_f1 = np.nan
    if isinstance(best_score, dict):
        best_val_f1 = best_score.get("validation", {}).get("F1", np.nan)

    return {
        "model": model,
        "best_iteration": model.get_best_iteration(),
        "best_val_f1": round(float(best_val_f1), 4) if pd.notna(best_val_f1) else np.nan,
        "train_accuracy": m_train["accuracy"],
        "train_f1_tidak": m_train["f1_tidak"],
        "train_roc_auc": m_train["roc_auc"],
        "test_accuracy": m_test["accuracy"],
        "test_f1_tidak": m_test["f1_tidak"],
        "test_roc_auc": m_test["roc_auc"],
        "gap_accuracy": round(m_train["accuracy"] - m_test["accuracy"], 4),
        "gap_f1_tidak": round(m_train["f1_tidak"] - m_test["f1_tidak"], 4),
        "gap_roc_auc": round(m_train["roc_auc"] - m_test["roc_auc"], 4),
    }


def agregasi_checkpoint(df_rs):
    """Agregasi hasil individual RS menjadi ringkasan checkpoint."""
    rows = []

    for n_rs in CHECKPOINT_RS:
        part = df_rs[df_rs["random_state"] <= n_rs].copy()

        row = {
            "checkpoint": f"{n_rs}x RS",
            "n_random_state": n_rs,
            "rs_min": int(part["random_state"].min()),
            "rs_max": int(part["random_state"].max()),
        }

        for metric in ["accuracy", "f1_tidak", "roc_auc"]:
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

        row["stability_status"] = status_std(
            row["accuracy_std"], row["f1_tidak_std"], row["roc_auc_std"]
        )
        row["robustness_status"] = status_robust(row)
        rows.append(row)

    out = pd.DataFrame(rows)

    # Analisis perubahan standar deviasi antar checkpoint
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
        "trend_accuracy_std", "trend_f1_tidak_std", "trend_roc_auc_std"
    ]] = "baseline"

    return out


def tulis_laporan_txt(
    df_corr,
    df_one_node,
    baseline_rows,
    df_lc,
    df_rs,
    df_checkpoint,
):
    """Buat laporan naratif TXT agar hasil tidak cuma angka yang menatap kosong."""
    path = os.path.join(OUTPUT_DIR, "R_laporan_analisis_robustness.txt")

    last = df_checkpoint.iloc[-1]
    first = df_checkpoint.iloc[0]

    std_acc_change = last["accuracy_std"] - first["accuracy_std"]
    std_f1_change = last["f1_tidak_std"] - first["f1_tidak_std"]
    std_auc_change = last["roc_auc_std"] - first["roc_auc_std"]

    if last["stability_status"] == "STABIL":
        stability_sentence = "Model menunjukkan kestabilan yang baik pada checkpoint terbesar."
    elif last["stability_status"] == "CUKUP STABIL":
        stability_sentence = "Model cukup stabil, tetapi tetap perlu dibaca bersama gap train-test."
    else:
        stability_sentence = "Model belum cukup stabil; variasi antar random state masih perlu dicermati."

    if max(abs(last["gap_accuracy_mean"]), abs(last["gap_f1_tidak_mean"]), abs(last["gap_roc_auc_mean"])) <= 0.07:
        generalization_sentence = "Gap train-test relatif kecil, sehingga generalisasi model dapat dianggap konsisten."
    else:
        generalization_sentence = "Gap train-test masih cukup besar; ada potensi model terlalu menyesuaikan data training."

    top_leak = df_one_node.head(5)[[
        "fitur", "one_node_acc_mean", "one_node_f1_tidak_mean", "one_node_auc_mean", "indikasi"
    ]]
    top_corr = df_corr.head(5)[["fitur", "corr_type", "target_association"]]

    with open(path, "w", encoding="utf-8") as f:
        f.write("LAPORAN ANALISIS ROBUSTNESS MODEL CATBOOST SKTM\n")
        f.write("=" * 72 + "\n\n")

        f.write("1. Audit Data Leakage\n")
        f.write("-" * 72 + "\n")
        f.write("Fitur dengan asosiasi tertinggi terhadap target:\n")
        f.write(top_corr.to_string(index=False))
        f.write("\n\n")
        f.write("Fitur dengan performa one-node decision tree tertinggi:\n")
        f.write(top_leak.to_string(index=False))
        f.write("\n\n")
        f.write(
            "Interpretasi: fitur yang sangat tinggi pada uji one-node patut dicurigai "
            "karena satu percabangan sederhana saja sudah dapat mendekati label. "
            "Pada penelitian ini, fitur yang sudah ditandai leakage tetap dihapus "
            "sebelum robustness test utama.\n\n"
        )

        f.write("2. Baseline Train vs Test Gap\n")
        f.write("-" * 72 + "\n")
        f.write(pd.DataFrame(baseline_rows).to_string(index=False))
        f.write("\n\n")

        f.write("3. Learning Curve\n")
        f.write("-" * 72 + "\n")
        f.write(df_lc.to_string(index=False))
        f.write("\n\n")
        f.write(
            "Interpretasi: learning curve dibaca dari perubahan skor train dan test "
            "ketika porsi data training dinaikkan. Jika skor train sangat tinggi tetapi "
            "skor test tertahan jauh di bawahnya, itu sinyal overfitting. Jika keduanya "
            "mendekat dan stabil, model lebih layak dipercaya.\n\n"
        )

        f.write("4. Stability Test Multi-Random-State\n")
        f.write("-" * 72 + "\n")
        f.write(df_checkpoint.to_string(index=False))
        f.write("\n\n")

        f.write("5. Analisis Standar Deviasi antar Random State\n")
        f.write("-" * 72 + "\n")
        f.write(f"Perubahan std Accuracy dari checkpoint awal ke 100 RS : {std_acc_change:+.4f}\n")
        f.write(f"Perubahan std F1 Tidak Layak dari checkpoint awal ke 100 RS : {std_f1_change:+.4f}\n")
        f.write(f"Perubahan std ROC-AUC dari checkpoint awal ke 100 RS : {std_auc_change:+.4f}\n")
        f.write(
            "Catatan: standar deviasi pada checkpoint 1x selalu 0 karena hanya berisi "
            "satu random state. Stabilitas yang lebih bermakna dibaca mulai 5x hingga 100x RS.\n\n"
        )

        f.write("6. Konsistensi Generalisasi Model\n")
        f.write("-" * 72 + "\n")
        f.write(stability_sentence + "\n")
        f.write(generalization_sentence + "\n")
        f.write(
            f"Checkpoint terbesar ({int(last['n_random_state'])} RS) memiliki mean Accuracy "
            f"{last['accuracy_mean']:.4f}, mean F1-score Tidak Layak {last['f1_tidak_mean']:.4f}, "
            f"dan mean ROC-AUC {last['roc_auc_mean']:.4f}. Status robustness: "
            f"{last['robustness_status']}.\n\n"
        )

        f.write("7. Ringkasan Robustness per Checkpoint\n")
        f.write("-" * 72 + "\n")
        f.write(df_checkpoint[[
            "checkpoint", "accuracy_mean", "accuracy_std", "f1_tidak_mean", "f1_tidak_std",
            "roc_auc_mean", "roc_auc_std", "gap_accuracy_mean", "gap_f1_tidak_mean",
            "gap_roc_auc_mean", "stability_status", "robustness_status"
        ]].to_string(index=False))
        f.write("\n")

    print(f"  [TXT]  -> {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — AUDIT DATA LEAKAGE
# ══════════════════════════════════════════════════════════════════════════════

def bagian_1_audit_leakage(df_raw, y_raw):
    sep("BAGIAN 1 — AUDIT DATA LEAKAGE")

    print("""
  Tujuan:
    Mendeteksi fitur yang terlalu dekat dengan target sehingga berpotensi
    membuat model terlihat sangat akurat secara semu. Ini bagian yang mencegah
    skripsi berubah menjadi iklan sulap statistik.

  Metode:
    1. Korelasi/asosiasi fitur terhadap target
       - Numerik    : |Pearson correlation|
       - Kategorikal: Cramer's V
    2. One-node Decision Tree leakage detection
       - Setiap fitur diuji sendirian dengan pohon max_depth=1
       - Jika satu fitur saja menghasilkan skor ekstrem, fitur itu dicurigai
         sebagai leakage atau aturan label yang bocor.
""")

    sub("1A — Korelasi / Asosiasi Fitur terhadap Target")
    df_corr = korelasi_fitur_target(df_raw, y_raw)
    print(df_corr[[
        "fitur", "dtype", "n_unique", "corr_type", "target_association",
        "ditandai_leakage_training", "is_score_feature"
    ]].head(15).to_string(index=False))
    simpan_csv(df_corr, "R1_korelasi_fitur_target.csv")

    sub("1B — One-node Decision Tree Leakage Detection")
    df_one = one_node_leakage_detection(df_raw, y_raw, n_splits=5)
    print(df_one[[
        "fitur", "one_node_acc_mean", "one_node_f1_tidak_mean", "one_node_auc_mean",
        "indikasi", "ditandai_leakage_training", "is_score_feature"
    ]].head(15).to_string(index=False))
    simpan_csv(df_one, "R2_one_node_leakage_detection.csv")

    sub("1C — Interpretasi Awal Leakage")
    suspect = df_one[
        (df_one["one_node_acc_mean"] >= 0.95)
        | (df_one["fitur"].isin(LEAKAGE_COLS))
    ].copy()

    if suspect.empty:
        print("  Tidak ada fitur dengan indikasi leakage ekstrem berdasarkan threshold awal.")
    else:
        print("  Fitur yang perlu dicurigai / sudah ditandai leakage:")
        for _, r in suspect.iterrows():
            print(
                f"    - {r['fitur']:<35} | "
                f"Acc 1-node={r['one_node_acc_mean']:.4f} | "
                f"F1 Tdk={r['one_node_f1_tidak_mean']:.4f} | "
                f"AUC={r['one_node_auc_mean']:.4f} | "
                f"Status={r['indikasi']}"
            )

    # Visualisasi leakage
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30)

    top_corr = df_corr.head(10).sort_values("target_association")
    ax1 = fig.add_subplot(gs[0, 0])
    colors = [C["merah"] if f in LEAKAGE_COLS else C["biru"] for f in top_corr["fitur"]]
    ax1.barh(top_corr["fitur"], top_corr["target_association"], color=colors, edgecolor="white")
    ax1.set_xlabel("Nilai asosiasi terhadap target")
    ax1.set_title("Top 10 Korelasi/Asosiasi Fitur terhadap Target", fontweight="bold")
    ax1.axvline(0.80, color=C["oranye"], linestyle="--", linewidth=1.4, label="Ambang sangat tinggi")
    ax1.legend(fontsize=8)

    top_one = df_one.head(10).sort_values("one_node_acc_mean")
    ax2 = fig.add_subplot(gs[0, 1])
    colors = [C["merah"] if f in LEAKAGE_COLS else C["hijau"] for f in top_one["fitur"]]
    ax2.barh(top_one["fitur"], top_one["one_node_acc_mean"], color=colors, edgecolor="white")
    ax2.set_xlabel("Mean Accuracy 1-node tree")
    ax2.set_title("Top 10 One-node Decision Tree Accuracy", fontweight="bold")
    ax2.axvline(0.95, color=C["oranye"], linestyle="--", linewidth=1.4, label="Indikasi kuat")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(
        df_one["one_node_acc_mean"],
        df_one["one_node_f1_tidak_mean"],
        s=70,
        color=C["ungu"],
        alpha=0.75,
        edgecolor="white",
    )
    for _, r in df_one[df_one["fitur"].isin(LEAKAGE_COLS)].iterrows():
        ax3.annotate(r["fitur"], (r["one_node_acc_mean"], r["one_node_f1_tidak_mean"]), fontsize=8)
    ax3.set_xlabel("Accuracy 1-node")
    ax3.set_ylabel("F1 Tidak Layak 1-node")
    ax3.set_title("Leakage Scatter: Accuracy vs F1 Minoritas", fontweight="bold")
    ax3.axvline(0.95, color=C["abu"], linestyle="--", linewidth=1)
    ax3.axhline(0.85, color=C["abu"], linestyle="--", linewidth=1)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    text = (
        "RINGKASAN AUDIT LEAKAGE\n"
        "─" * 34 + "\n\n"
        f"Total fitur diaudit : {df_raw.shape[1] - 1}\n"
        f"Kolom konstan       : {len(KONSTAN_COLS)}\n"
        f"Kolom leakage hapus : {len(LEAKAGE_COLS)}\n"
        f"Skor komposit final : {len(SCORE_FEATURES)}\n"
        f"Skor total          : tidak digunakan\n\n"
        "Fitur leakage yang dihapus:\n"
        + "\n".join([f"  - {c}" for c in LEAKAGE_COLS]) + "\n\n"
        "Prinsip:\n"
        "  Performa tinggi boleh.\n"
        "  Performa terlalu sempurna tanpa audit?\n"
        "  Itu undangan revisi, bukan prestasi."
    )
    ax4.text(
        0.03,
        0.95,
        text,
        transform=ax4.transAxes,
        va="top",
        fontsize=10,
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.7", facecolor=C["terang"], edgecolor=C["gelap"], linewidth=1.5),
    )

    fig.suptitle("Audit Data Leakage — Dataset SKTM", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R1_visualisasi_audit_leakage.png")

    return df_corr, df_one


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — PERSIAPAN DATASET BERSIH
# ══════════════════════════════════════════════════════════════════════════════

def bagian_2_persiapan_dataset_bersih(df_raw):
    sep("BAGIAN 2 — PERSIAPAN DATASET BERSIH + 4 SKOR KOMPOSIT UNTUK ROBUSTNESS TEST")

    df, X, y, feature_cols, cat_features, num_features = siapkan_dataset_bersih(df_raw)

    print(f"\n  Dataset awal             : {df_raw.shape[0]} baris × {df_raw.shape[1]} kolom")
    print(f"  Kolom konstan dihapus    : {KONSTAN_COLS}")
    print(f"  Kolom leakage dihapus    : {LEAKAGE_COLS}")
    print(f"  Dataset final            : {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"  Total fitur aktif        : {len(feature_cols)} (16 fitur asli + 4 skor komposit)")
    print(f"  Skor komposit            : {SCORE_FEATURES}")
    print(f"  Fitur kategorikal        : {len(cat_features)}")
    print(f"  Fitur numerik            : {len(num_features)}")
    print(f"  Distribusi target layak  : {(y == 1).sum()} data ({(y == 1).mean() * 100:.1f}%)")
    print(f"  Distribusi target tidak  : {(y == 0).sum()} data ({(y == 0).mean() * 100:.1f}%)")

    pd.DataFrame({
        "feature": feature_cols,
        "jenis": ["kategorikal" if c in cat_features else "numerik/skor" for c in feature_cols],
        "n_unique": [df[c].nunique(dropna=False) for c in feature_cols],
        "is_score_feature": [c in SCORE_FEATURES for c in feature_cols],
    }).to_csv(os.path.join(OUTPUT_DIR, "R3_fitur_aktif_setelah_cleaning.csv"), index=False)

    # Statistik 4 skor komposit untuk dicocokkan dengan training.py
    df[SCORE_FEATURES].describe().round(4).to_csv(
        os.path.join(OUTPUT_DIR, "R3_statistik_4_skor_komposit.csv")
    )

    return df, X, y, feature_cols, cat_features, num_features


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — BASELINE ROBUSTNESS: TRAIN VS TEST GAP
# ══════════════════════════════════════════════════════════════════════════════

def bagian_3_baseline_train_test_gap(X, y, cat_features):
    sep("BAGIAN 3 — BASELINE ROBUSTNESS: TRAIN VS TEST GAP")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE_BASELINE,
        stratify=y,
    )

    hasil = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        cat_features,
        random_state=RANDOM_STATE_BASELINE,
    )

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
            "best_iteration": hasil["best_iteration"],
            "best_val_f1": hasil["best_val_f1"],
        })

    df_gap = pd.DataFrame(rows)
    print("\n" + df_gap.to_string(index=False))
    simpan_csv(df_gap, "R4_baseline_train_test_gap.csv")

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
        ax.text(i, max(r["train_score"], r["test_score"]) + 0.025, f"gap={r['train_vs_test_gap']:+.4f}", ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    simpan_plot(fig, "R2_train_vs_test_gap_baseline.png")

    return df_gap, hasil


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LEARNING CURVE DAN PEMERIKSAAN OVERFITTING
# ══════════════════════════════════════════════════════════════════════════════

def bagian_4_learning_curve(X, y, cat_features):
    sep("BAGIAN 4 — LEARNING CURVE & PEMERIKSAAN POTENSI OVERFITTING")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE_BASELINE,
        stratify=y,
    )

    rows = []
    print(f"\n  {'Train Size':>10} {'n_train':>8} {'Acc Tr':>8} {'Acc Te':>8} {'F1 Tr':>8} {'F1 Te':>8} {'AUC Tr':>8} {'AUC Te':>8} {'Gap F1':>8}")
    print("  " + "-" * 88)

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

        hasil = train_model(
            X_sub,
            y_sub,
            X_test,
            y_test,
            cat_features,
            random_state=RANDOM_STATE_BASELINE,
        )

        row = {
            "train_size_ratio": ratio,
            "n_train": len(X_sub),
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
            "best_val_f1": hasil["best_val_f1"],
        }
        rows.append(row)

        print(
            f"  {ratio:>10.0%} {len(X_sub):>8} "
            f"{hasil['train_accuracy']:>8.4f} {hasil['test_accuracy']:>8.4f} "
            f"{hasil['train_f1_tidak']:>8.4f} {hasil['test_f1_tidak']:>8.4f} "
            f"{hasil['train_roc_auc']:>8.4f} {hasil['test_roc_auc']:>8.4f} "
            f"{hasil['gap_f1_tidak']:>+8.4f}"
        )

    df_lc = pd.DataFrame(rows)
    simpan_csv(df_lc, "R5_learning_curve.csv")

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df_lc["n_train"], df_lc["train_accuracy"], marker="o", label="Train Accuracy", color=C["biru"])
    ax1.plot(df_lc["n_train"], df_lc["test_accuracy"], marker="o", label="Test Accuracy", color=C["hijau"])
    ax1.set_title("Learning Curve — Accuracy", fontweight="bold")
    ax1.set_xlabel("Jumlah Data Training")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.08)
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_lc["n_train"], df_lc["train_f1_tidak"], marker="o", label="Train F1 Tidak Layak", color=C["biru"])
    ax2.plot(df_lc["n_train"], df_lc["test_f1_tidak"], marker="o", label="Test F1 Tidak Layak", color=C["merah"])
    ax2.set_title("Learning Curve — F1-score Tidak Layak", fontweight="bold")
    ax2.set_xlabel("Jumlah Data Training")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.08)
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df_lc["n_train"], df_lc["train_roc_auc"], marker="o", label="Train ROC-AUC", color=C["biru"])
    ax3.plot(df_lc["n_train"], df_lc["test_roc_auc"], marker="o", label="Test ROC-AUC", color=C["ungu"])
    ax3.set_title("Learning Curve — ROC-AUC", fontweight="bold")
    ax3.set_xlabel("Jumlah Data Training")
    ax3.set_ylabel("Score")
    ax3.set_ylim(0, 1.08)
    ax3.legend()

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(df_lc["n_train"], df_lc["gap_accuracy"].abs(), marker="o", label="|Gap Accuracy|", color=C["hijau"])
    ax4.plot(df_lc["n_train"], df_lc["gap_f1_tidak"].abs(), marker="o", label="|Gap F1 Tidak Layak|", color=C["merah"])
    ax4.plot(df_lc["n_train"], df_lc["gap_roc_auc"].abs(), marker="o", label="|Gap ROC-AUC|", color=C["ungu"])
    ax4.axhline(0.07, color=C["abu"], linestyle="--", linewidth=1.2, label="Gap 0.07")
    ax4.set_title("Pemeriksaan Potensi Overfitting — Absolute Gap", fontweight="bold")
    ax4.set_xlabel("Jumlah Data Training")
    ax4.set_ylabel("Absolute Train-Test Gap")
    ax4.legend(fontsize=8)

    fig.suptitle("Learning Curve dan Pemeriksaan Potensi Overfitting", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R3_learning_curve_overfitting.png")

    # Interpretasi singkat otomatis
    last = df_lc.iloc[-1]
    print("\n  Interpretasi learning curve:")
    print(f"    Gap Accuracy akhir     : {last['gap_accuracy']:+.4f} ({status_gap(last['gap_accuracy'])})")
    print(f"    Gap F1 Tidak akhir     : {last['gap_f1_tidak']:+.4f} ({status_gap(last['gap_f1_tidak'])})")
    print(f"    Gap ROC-AUC akhir      : {last['gap_roc_auc']:+.4f} ({status_gap(last['gap_roc_auc'])})")

    return df_lc


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — STABILITY TEST MULTI-RANDOM-STATE
# ══════════════════════════════════════════════════════════════════════════════

def bagian_5_stability_multi_rs(X, y, cat_features):
    sep("BAGIAN 5 — STABILITY TEST MULTI-RANDOM-STATE")

    print(f"""
  Konfigurasi:
    Random state individual : {RANDOM_STATES[0]} sampai {RANDOM_STATES[-1]}
    Checkpoint agregasi     : {CHECKPOINT_RS}
    Split                   : Stratified train-test 80:20
    Validasi internal       : 20% dari train untuk early stopping

  Catatan:
    Checkpoint 1x, 5x, 10x, 20x, 50x, 70x, 100x berarti jumlah random state
    yang dirata-ratakan, bukan nilai random_state tunggal. Karena tentu saja
    membaca 'RS 100' sebagai satu angka lalu menyebutnya stabil itu komedi.
""")

    records = []
    start = time.time()

    print(f"  {'RS':>4} {'Acc':>8} {'F1 Tdk':>8} {'AUC':>8} {'Gap Acc':>9} {'Gap F1':>9} {'Gap AUC':>9} {'BestIt':>7}")
    print("  " + "-" * 76)

    for rs in RANDOM_STATES:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=rs,
            stratify=y,
        )

        hasil = train_model(
            X_train,
            y_train,
            X_test,
            y_test,
            cat_features,
            random_state=rs,
        )

        rec = {
            "random_state": rs,
            **{k: v for k, v in hasil.items() if k != "model"},
        }
        records.append(rec)

        print(
            f"  {rs:>4} "
            f"{hasil['test_accuracy']:>8.4f} {hasil['test_f1_tidak']:>8.4f} {hasil['test_roc_auc']:>8.4f} "
            f"{hasil['gap_accuracy']:>+9.4f} {hasil['gap_f1_tidak']:>+9.4f} {hasil['gap_roc_auc']:>+9.4f} "
            f"{hasil['best_iteration']:>7}"
        )

    durasi = time.time() - start
    df_rs = pd.DataFrame(records)
    df_rs["runtime_total_sec"] = round(durasi, 2)

    print(f"\n  Stability test selesai dalam {durasi:.2f} detik.")
    simpan_csv(df_rs, "R6_multi_random_state_individual.csv")

    return df_rs


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — ANALISIS TREN STABILITAS PERFORMA MODEL
# ══════════════════════════════════════════════════════════════════════════════

def bagian_6_analisis_tren_stabilitas(df_rs):
    sep("BAGIAN 6 — ANALISIS TREN STABILITAS PERFORMA MODEL")

    df_checkpoint = agregasi_checkpoint(df_rs)

    kolom_tampil = [
        "checkpoint", "accuracy_mean", "accuracy_std", "f1_tidak_mean", "f1_tidak_std",
        "roc_auc_mean", "roc_auc_std", "gap_accuracy_mean", "gap_f1_tidak_mean",
        "gap_roc_auc_mean", "stability_status", "robustness_status",
    ]

    print("\n  Ringkasan checkpoint RS:")
    print(df_checkpoint[kolom_tampil].to_string(index=False))

    print("\n  Analisis perubahan standar deviasi:")
    trend_cols = [
        "checkpoint", "delta_accuracy_std", "trend_accuracy_std",
        "delta_f1_tidak_std", "trend_f1_tidak_std",
        "delta_roc_auc_std", "trend_roc_auc_std",
    ]
    print(df_checkpoint[trend_cols].to_string(index=False))

    # Grafik perkembangan stabilitas model dari RS kecil ke RS besar
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df_checkpoint["n_random_state"], df_checkpoint["accuracy_mean"], marker="o", label="Mean Accuracy", color=C["hijau"])
    ax1.plot(df_checkpoint["n_random_state"], df_checkpoint["f1_tidak_mean"], marker="o", label="Mean F1 Tidak Layak", color=C["merah"])
    ax1.plot(df_checkpoint["n_random_state"], df_checkpoint["roc_auc_mean"], marker="o", label="Mean ROC-AUC", color=C["biru"])
    ax1.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    ax1.set_title("Grafik Perkembangan Mean Performa dari RS Kecil ke RS Besar", fontweight="bold")
    ax1.set_xlabel("Jumlah Random State dalam Agregasi")
    ax1.set_ylabel("Mean Score")
    ax1.set_ylim(0, 1.08)
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_checkpoint["n_random_state"], df_checkpoint["accuracy_std"], marker="o", label="Std Accuracy", color=C["hijau"])
    ax2.plot(df_checkpoint["n_random_state"], df_checkpoint["f1_tidak_std"], marker="o", label="Std F1 Tidak Layak", color=C["merah"])
    ax2.plot(df_checkpoint["n_random_state"], df_checkpoint["roc_auc_std"], marker="o", label="Std ROC-AUC", color=C["biru"])
    ax2.set_title("Perubahan Standar Deviasi seiring Peningkatan Jumlah RS", fontweight="bold")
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
    x = np.arange(len(df_checkpoint))
    status_color = {
        "ROBUST": C["hijau"],
        "CUKUP ROBUST": C["oranye"],
        "BELUM ROBUST": C["merah"],
    }
    colors = [status_color.get(s, C["abu"]) for s in df_checkpoint["robustness_status"]]
    ax4.bar(df_checkpoint["checkpoint"], df_checkpoint["f1_tidak_mean"], color=colors, edgecolor="white")
    ax4.set_title("Ringkasan Robustness pada Setiap Checkpoint RS", fontweight="bold")
    ax4.set_xlabel("Checkpoint")
    ax4.set_ylabel("Mean F1-score Tidak Layak")
    ax4.set_ylim(0, 1.08)
    ax4.axhline(TARGET_METRIK, color=C["abu"], linestyle="--", linewidth=1.2, label=f"Target {TARGET_METRIK:.2f}")
    for i, r in df_checkpoint.iterrows():
        ax4.text(i, r["f1_tidak_mean"] + 0.015, r["robustness_status"], ha="center", fontsize=7, rotation=15, fontweight="bold")
    ax4.legend(fontsize=8)

    fig.suptitle("Analisis Tren Stabilitas Performa Model — Multi-Random-State", fontsize=14, fontweight="bold")
    simpan_plot(fig, "R4_tren_stabilitas_multi_rs.png")

    # Grafik tambahan: distribusi performa individual semua RS
    fig2, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    metric_info = [
        ("test_accuracy", "Accuracy", C["hijau"]),
        ("test_f1_tidak", "F1-score Tidak Layak", C["merah"]),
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
# BAGIAN 7 — ROBUSTNESS SUMMARY PER CHECKPOINT
# ══════════════════════════════════════════════════════════════════════════════

def bagian_7_robustness_summary(df_checkpoint):
    sep("BAGIAN 7 — ROBUSTNESS SUMMARY PER CHECKPOINT RS")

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
# MAIN EXECUTION
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start_all = time.time()

    sep("MULAI — pengujian_robustness_model.py")
    print(f"""
  File dataset     : {FILE_PATH}
  Target           : {TARGET_COL}
  Output folder    : {OUTPUT_DIR}
  Checkpoint RS    : {CHECKPOINT_RS}
  Model            : CatBoostClassifier regularized + 16 fitur asli + 4 skor komposit\n  Parameter        : depth={CB_PARAMS['depth']}, iterations={CB_PARAMS['iterations']}, lr={CB_PARAMS['learning_rate']}, rsm={CB_PARAMS.get('rsm')}
""")

    # Load dataset mentah untuk audit leakage
    df_raw = pd.read_excel(FILE_PATH)

    # Normalisasi teks agar target dan mapping skor konsisten dengan training.py
    for col in df_raw.select_dtypes(include=["object"]).columns:
        df_raw[col] = df_raw[col].apply(normalisasi_teks)

    y_raw = df_raw[TARGET_COL].map(LABEL_MAP)

    if y_raw.isnull().any():
        raise ValueError(
            "Target mengandung nilai yang tidak ada di LABEL_MAP. "
            f"Nilai unik target: {df_raw[TARGET_COL].unique().tolist()}"
        )

    # Audit leakage dilakukan pada data awal + 4 skor komposit.
    # Ini membuat skor komposit juga ikut diaudit, bukan hanya fitur mentah.
    df_raw_audit = tambah_4_skor_komposit(df_raw)

    df_corr, df_one = bagian_1_audit_leakage(df_raw_audit, y_raw)
    df_clean, X, y, feature_cols, cat_features, num_features = bagian_2_persiapan_dataset_bersih(df_raw)
    df_gap, baseline_hasil = bagian_3_baseline_train_test_gap(X, y, cat_features)
    df_lc = bagian_4_learning_curve(X, y, cat_features)
    df_rs = bagian_5_stability_multi_rs(X, y, cat_features)
    df_checkpoint = bagian_6_analisis_tren_stabilitas(df_rs)
    bagian_7_robustness_summary(df_checkpoint)

    tulis_laporan_txt(
        df_corr=df_corr,
        df_one_node=df_one,
        baseline_rows=df_gap.to_dict("records"),
        df_lc=df_lc,
        df_rs=df_rs,
        df_checkpoint=df_checkpoint,
    )

    durasi_all = time.time() - start_all

    sep("SELESAI — pengujian_robustness_model.py")
    print(f"""
  Semua pengujian robustness selesai.

  Output grafik:
    - outputs/robustness/R1_visualisasi_audit_leakage.png
    - outputs/robustness/R2_train_vs_test_gap_baseline.png
    - outputs/robustness/R3_learning_curve_overfitting.png
    - outputs/robustness/R4_tren_stabilitas_multi_rs.png
    - outputs/robustness/R5_distribusi_performa_individual_rs.png

  Output CSV/TXT:
    - outputs/robustness/R1_korelasi_fitur_target.csv
    - outputs/robustness/R2_one_node_leakage_detection.csv
    - outputs/robustness/R3_fitur_aktif_setelah_cleaning.csv
    - outputs/robustness/R3_statistik_4_skor_komposit.csv
    - outputs/robustness/R4_baseline_train_test_gap.csv
    - outputs/robustness/R5_learning_curve.csv
    - outputs/robustness/R6_multi_random_state_individual.csv
    - outputs/robustness/R7_checkpoint_summary.csv
    - outputs/robustness/R_laporan_analisis_robustness.txt

  Total durasi: {durasi_all:.2f} detik
""")


if __name__ == "__main__":
    main()
