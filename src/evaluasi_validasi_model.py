"""
evaluasi_validasi_model.py
==========================
Evaluasi dan Validasi Model — CatBoostClassifier SKTM Final 16 Fitur + 4 Skor
======================================================

Tujuan file:
    Mengukur seberapa baik performa model CatBoost dalam
    mengklasifikasikan kelayakan penerima SKTM.

Cakupan:
    BAGIAN 1 — Persiapan Data, 4 Skor Komposit & Training Model Evaluasi
    BAGIAN 2 — Evaluasi Utama pada Test Set
               (Accuracy, Precision, Recall, F1, ROC-AUC,
                Confusion Matrix, Classification Report)
    BAGIAN 3 — Visualisasi Metrik Evaluasi
    BAGIAN 4 — Stratified K-Fold Cross-Validation (k=5)
    BAGIAN 5 — Visualisasi K-Fold
    BAGIAN 6 — Ringkasan Performa Model

File ini TIDAK berisi:
    - Audit data leakage mendalam
    - Learning curve / overfitting analysis
    - Multi-random-state stability test

    Catatan: audit leakage dan robustness tetap berada di pengujian_robustness_model.py.

Catatan:
    Dataset: 500 data, 16 fitur asli bersih + 4 skor komposit
    Model  : CatBoostClassifier regularized (depth=4, lr=0.05, iterations=700)
    Output : outputs/evaluasi/ (PNG + CSV)

Jalankan (dalam venv):
    python evaluasi_validasi_model.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORT LIBRARY
# ─────────────────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI GLOBAL
# ─────────────────────────────────────────────────────────────────────────────

# Path dan kolom
FILE_PATH    = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
TARGET_COL   = "status kelayakan"
KONSTAN_COLS = ["gaji untuk makan", "anggota keluarga penerima beasiswa"]
LEAKAGE_COLS = ["gaji", "atap", "mampu beli baju 2x setahun"]

# Empat skor komposit final.
# Catatan: skor_kerentanan_total sengaja TIDAK digunakan agar tidak terjadi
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

LABEL_MAP    = {"layak": 1, "tidak layak": 0}
LABEL_NAMES  = ["Tidak Layak (0)", "Layak (1)"]

# Parameter CatBoost — identik dengan training.py
CB_PARAMS = {
    "iterations":            700,
    "learning_rate":         0.05,
    "depth":                 4,
    "auto_class_weights":    "Balanced",
    "eval_metric":           "F1",
    "early_stopping_rounds": 60,
    "l2_leaf_reg":           8,
    "random_strength":       2,
    "rsm":                   0.8,
    "verbose":               False,
}

# Random state utama
RANDOM_STATE = 42

# Folder output
OUTPUT_DIR = os.path.join("outputs", "evaluasi")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Palet warna konsisten
C = {
    "biru":   "#2980b9",
    "hijau":  "#27ae60",
    "merah":  "#e74c3c",
    "oranye": "#e67e22",
    "ungu":   "#8e44ad",
    "abu":    "#7f8c8d",
    "gelap":  "#2c3e50",
    "terang": "#ecf0f1",
}

plt.rcParams.update({
    "figure.dpi":         130,
    "figure.facecolor":   "white",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "axes.titlesize":     11,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
})


# ─────────────────────────────────────────────────────────────────────────────
# FUNGSI UTILITAS
# ─────────────────────────────────────────────────────────────────────────────

def sep(teks):
    """Cetak separator bagian utama."""
    print("\n" + "=" * 68)
    print(f"  {teks}")
    print("=" * 68)


def sub(teks):
    """Cetak separator sub-bagian."""
    print(f"\n  {'─' * 60}")
    print(f"  {teks}")
    print(f"  {'─' * 60}")


def simpan_plot(fig, nama_file):
    """Simpan figure ke folder output dan tutup."""
    path = os.path.join(OUTPUT_DIR, nama_file)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] -> {path}")
    return path


def normalisasi_teks(x):
    """Rapikan nilai teks agar mapping skor, target, dan CatBoost konsisten."""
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
    masuk ke pipeline evaluasi final.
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


def hitung_semua_metrik(y_true, y_pred, y_prob):
    """
    Hitung seluruh metrik evaluasi klasifikasi biner.
    Mengembalikan dictionary berisi semua nilai metrik.
    """
    return {
        "accuracy":    round(accuracy_score(y_true, y_pred), 4),
        "roc_auc":     round(roc_auc_score(y_true, y_prob), 4),
        "f1_macro":    round(f1_score(y_true, y_pred, average="macro",    zero_division=0), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        # Kelas 1 — Layak (mayoritas)
        "prec_layak":  round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "rec_layak":   round(recall_score   (y_true, y_pred, pos_label=1, zero_division=0), 4),
        "f1_layak":    round(f1_score       (y_true, y_pred, pos_label=1, zero_division=0), 4),
        # Kelas 0 — Tidak Layak (minoritas) → metrik utama
        "prec_tidak":  round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "rec_tidak":   round(recall_score   (y_true, y_pred, pos_label=0, zero_division=0), 4),
        "f1_tidak":    round(f1_score       (y_true, y_pred, pos_label=0, zero_division=0), 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — PERSIAPAN DATA & TRAINING MODEL EVALUASI
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 1 — PERSIAPAN DATA & TRAINING MODEL EVALUASI")

print("""
  Catatan:
    File ini melatih model CatBoost secara mandiri menggunakan
    konfigurasi yang identik dengan training.py terbaru.
    Seluruh proses pembersihan data, pembuatan 4 skor komposit,
    training, dan evaluasi dijalankan di sini agar file dapat berdiri sendiri.
""")

# ── 1A: Load dataset ──────────────────────────────────────────────────────────
sub("1A — Load & Pembersihan Dataset")

df = pd.read_excel(FILE_PATH)
print(f"\n  Dataset awal     : {df.shape[0]} baris × {df.shape[1]} kolom")

# Normalisasi nilai teks agar mapping skor dan target konsisten.
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(normalisasi_teks)
print("  Normalisasi teks : strip + lowercase")

# Hapus kolom nilai konstan
df.drop(columns=[c for c in KONSTAN_COLS if c in df.columns], inplace=True)
print(f"  Hapus konstan    : {KONSTAN_COLS}")

# Hapus kolom leakage (menyebabkan akurasi semu)
df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns], inplace=True)
print(f"  Hapus leakage    : {LEAKAGE_COLS}")

# Tambahkan 4 skor komposit final.
df = tambah_4_skor_komposit(df)

print(f"  Tambah skor      : {SCORE_FEATURES}")
print(f"  Dataset final    : {df.shape[0]} baris × {df.shape[1]} kolom")
pastikan_tanpa_skor_total(df)

# Simpan statistik skor komposit.
df[SCORE_FEATURES].describe().round(4).to_csv(
    os.path.join(OUTPUT_DIR, "E_statistik_4_skor_komposit.csv")
)
print("  [CSV] E_statistik_4_skor_komposit.csv")

# ── 1B: Identifikasi fitur & encode target ────────────────────────────────────
sub("1B — Identifikasi Fitur & Encode Target")

feature_cols = [c for c in df.columns if c != TARGET_COL]
cat_features = [c for c in feature_cols
                if str(df[c].dtype) in ("object", "string", "str")]
num_features = [c for c in feature_cols if c not in cat_features]

X = df[feature_cols].copy()
y = df[TARGET_COL].map(LABEL_MAP).copy()

print(f"\n  Total fitur      : {len(feature_cols)}")
print(f"  Kategorikal ({len(cat_features)}) : {cat_features}")
print(f"  Numerik     ({len(num_features)}) : {num_features}")
print(f"\n  Distribusi target:")
print(f"    Layak       (1) : {(y == 1).sum()} data  ({(y==1).mean()*100:.1f}%)")
print(f"    Tidak Layak (0) : {(y == 0).sum()} data  ({(y==0).mean()*100:.1f}%)")
print(f"    Rasio imbalance : {(y==1).sum()/(y==0).sum():.1f} : 1")

# Simpan daftar fitur final agar pipeline mudah diaudit.
pd.DataFrame({
    "urutan": range(1, len(feature_cols) + 1),
    "fitur": feature_cols,
    "jenis": ["kategorikal" if c in cat_features else "numerik/skor" for c in feature_cols],
    "is_score_feature": [c in SCORE_FEATURES for c in feature_cols],
    "n_unique": [df[c].nunique(dropna=False) for c in feature_cols],
}).to_csv(os.path.join(OUTPUT_DIR, "E_fitur_final_20_model.csv"), index=False)
print("  [CSV] E_fitur_final_20_model.csv")


# ── 1C: Stratified train-test split 80:20 ─────────────────────────────────────
sub("1C — Stratified Train-Test Split (80:20)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size    = 0.2,
    random_state = RANDOM_STATE,
    stratify     = y,
)

# Split validasi internal dari training set (untuk early stopping)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train,
    test_size    = 0.2,
    random_state = RANDOM_STATE,
    stratify     = y_train,
)

print(f"\n  Total data        : {len(df)}")
print(f"  Train Set         : {len(X_train)} baris")
print(f"    → Train internal : {len(X_tr)}")
print(f"    → Val internal   : {len(X_val)}")
print(f"  Test Set          : {len(X_test)} baris")
print(f"\n  Distribusi kelas test:")
print(f"    Layak (1)        : {(y_test==1).sum()}")
print(f"    Tidak Layak (0)  : {(y_test==0).sum()}")

# ── 1D: Buat Pool & Training ──────────────────────────────────────────────────
sub("1D — Buat CatBoost Pool & Training")

pool_tr   = Pool(X_tr,    y_tr,    cat_features=cat_features)
pool_val  = Pool(X_val,   y_val,   cat_features=cat_features)
pool_test = Pool(X_test,  y_test,  cat_features=cat_features)
pool_tr2  = Pool(X_tr,    y_tr,    cat_features=cat_features)  # untuk skor train

print(f"\n  Parameter CatBoost:")
for k, v in CB_PARAMS.items():
    print(f"    {k:<28} : {v}")

print(f"\n  Melatih model...")
model = CatBoostClassifier(**CB_PARAMS, random_seed=RANDOM_STATE)
model.fit(pool_tr, eval_set=pool_val, plot=False)

best_iter   = model.get_best_iteration()
best_val_f1 = model.get_best_score()["validation"]["F1"]
print(f"\n  [OK] Training selesai.")
print(f"       Best iteration  : {best_iter}")
print(f"       Best val F1     : {best_val_f1:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — EVALUASI UTAMA PADA TEST SET
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 2 — EVALUASI UTAMA PADA TEST SET (100 data)")

# ── Prediksi ──────────────────────────────────────────────────────────────────
y_pred      = model.predict(pool_test)
y_pred_prob = model.predict_proba(pool_test)[:, 1]

# ── Hitung semua metrik ───────────────────────────────────────────────────────
m = hitung_semua_metrik(y_test, y_pred, y_pred_prob)

# ── Confusion matrix ─────────────────────────────────────────────────────────
cm     = confusion_matrix(y_test, y_pred)
TN, FP = int(cm[0, 0]), int(cm[0, 1])
FN, TP = int(cm[1, 0]), int(cm[1, 1])

# ── Cetak tabel evaluasi lengkap ──────────────────────────────────────────────
print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │              HASIL EVALUASI MODEL CATBOOST — SKTM               │
  │              Test Set: 100 data  |  RS = {RANDOM_STATE}                    │
  ├────────────────────────────────┬────────────────────────────────┤
  │  METRIK KESELURUHAN            │  NILAI                         │
  ├────────────────────────────────┼────────────────────────────────┤
  │  Accuracy                      │  {m['accuracy']:.4f}  ({m['accuracy']*100:.2f}%)             │
  │  ROC-AUC                       │  {m['roc_auc']:.4f}                          │
  │  F1-Score Macro                │  {m['f1_macro']:.4f}                          │
  │  F1-Score Weighted             │  {m['f1_weighted']:.4f}                          │
  ├────────────────────────────────┼────────────────────────────────┤
  │  KELAS LAYAK (1) — Mayoritas   │                                │
  │    Precision                   │  {m['prec_layak']:.4f}                          │
  │    Recall                      │  {m['rec_layak']:.4f}                          │
  │    F1-Score                    │  {m['f1_layak']:.4f}                          │
  ├────────────────────────────────┼────────────────────────────────┤
  │  KELAS TIDAK LAYAK (0)         │                  << UTAMA >>   │
  │    Precision                   │  {m['prec_tidak']:.4f}                          │
  │    Recall                      │  {m['rec_tidak']:.4f}                          │
  │    F1-Score                    │  {m['f1_tidak']:.4f}  << METRIK UTAMA        │
  ├────────────────────────────────┼────────────────────────────────┤
  │  CONFUSION MATRIX              │                                │
  │    TP  (Layak → Layak)         │  {TP:<32}  │
  │    TN  (Tidak Layak → Tdk)     │  {TN:<32}  │
  │    FP  (Tdk Layak → Layak)     │  {FP:<32}  ← False Alarm       │
  │    FN  (Layak → Tdk Layak)     │  {FN:<32}  ← Salah Tolak       │
  └────────────────────────────────┴────────────────────────────────┘
""")

# ── Classification Report lengkap ────────────────────────────────────────────
sub("Classification Report Lengkap")
print(classification_report(
    y_test, y_pred,
    target_names = LABEL_NAMES,
    digits       = 4,
))

# ── Interpretasi metrik utama ─────────────────────────────────────────────────
sub("Interpretasi Metrik Utama")

TARGET_METRIK = 0.85
print(f"""
  Target minimum metrik  : {TARGET_METRIK * 100:.0f}%

  Accuracy    {m['accuracy']:.4f}  {'[LULUS]' if m['accuracy'] >= TARGET_METRIK else '[BELUM]'}
    → Model memprediksi {m['accuracy']*100:.2f}% dari 100 data test dengan benar.

  F1 Tidak Layak  {m['f1_tidak']:.4f}  {'[LULUS]' if m['f1_tidak'] >= TARGET_METRIK else '[BELUM]'}
    → Keseimbangan antara presisi dan recall pada kelas minoritas.
    → Nilai {m['f1_tidak']:.4f} berarti model mampu mengenali {m['rec_tidak']*100:.1f}%
      pemohon tidak layak dengan tingkat presisi {m['prec_tidak']*100:.1f}%.

  ROC-AUC     {m['roc_auc']:.4f}  {'[LULUS]' if m['roc_auc'] >= TARGET_METRIK else '[BELUM]'}
    → Kemampuan model membedakan kelas layak vs tidak layak.
    → Nilai mendekati 1.0 menunjukkan discriminative power sangat baik.

  Recall Tidak Layak  {m['rec_tidak']:.4f}
    → Model berhasil mendeteksi {m['rec_tidak']*100:.1f}% dari {(y_test==0).sum()}
      pemohon tidak layak yang ada di test set.
    → {FN} pemohon tidak layak lolos sebagai false negative (berbahaya).
""")



# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2B — PERBANDINGAN DENGAN BASELINE DUMMY CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 2B — BASELINE DUMMY CLASSIFIER (MOST FREQUENT)")

print("""
  Tujuan:
    Membandingkan model CatBoost dengan baseline paling sederhana.
    DummyClassifier(strategy='most_frequent') selalu menebak kelas mayoritas.
    Kalau CatBoost tidak jauh lebih baik dari dummy, berarti penelitian sedang
    mengenakan jas lab pada tebakan malas. Untungnya kita cek, bukan berharap.
""")

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

y_dummy = dummy.predict(X_test)
if hasattr(dummy, "predict_proba"):
    y_dummy_prob = dummy.predict_proba(X_test)[:, 1]
else:
    y_dummy_prob = np.full(len(y_test), y_train.mean())

m_dummy = hitung_semua_metrik(y_test, y_dummy, y_dummy_prob)
cm_dummy = confusion_matrix(y_test, y_dummy, labels=[0, 1])
TN_D, FP_D = int(cm_dummy[0, 0]), int(cm_dummy[0, 1])
FN_D, TP_D = int(cm_dummy[1, 0]), int(cm_dummy[1, 1])

print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │              PERBANDINGAN MODEL vs DUMMY BASELINE             │
  ├──────────────────────┬───────────────┬───────────────┬───────┤
  │ Metrik               │ CatBoost      │ Dummy         │ Delta │
  ├──────────────────────┼───────────────┼───────────────┼───────┤
  │ Accuracy             │ {m['accuracy']:<13.4f} │ {m_dummy['accuracy']:<13.4f} │ {m['accuracy'] - m_dummy['accuracy']:+.4f} │
  │ F1 Tidak Layak       │ {m['f1_tidak']:<13.4f} │ {m_dummy['f1_tidak']:<13.4f} │ {m['f1_tidak'] - m_dummy['f1_tidak']:+.4f} │
  │ ROC-AUC              │ {m['roc_auc']:<13.4f} │ {m_dummy['roc_auc']:<13.4f} │ {m['roc_auc'] - m_dummy['roc_auc']:+.4f} │
  └──────────────────────┴───────────────┴───────────────┴───────┘
""")

pd.DataFrame([
    {"model": "CatBoost_16_fitur_4_skor", **m, "TP": TP, "TN": TN, "FP": FP, "FN": FN},
    {"model": "Dummy_most_frequent", **m_dummy, "TP": TP_D, "TN": TN_D, "FP": FP_D, "FN": FN_D},
]).to_csv(os.path.join(OUTPUT_DIR, "E_baseline_dummy_comparison.csv"), index=False)
print("  [CSV] E_baseline_dummy_comparison.csv")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — VISUALISASI METRIK EVALUASI
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 3 — VISUALISASI METRIK EVALUASI")

fig_eval = plt.figure(figsize=(20, 14))
gs_eval  = gridspec.GridSpec(3, 3, figure=fig_eval, hspace=0.48, wspace=0.35)

# ── Plot 1: Confusion Matrix heatmap ─────────────────────────────────────────
ax1 = fig_eval.add_subplot(gs_eval[0, 0])
disp = ConfusionMatrixDisplay(
    confusion_matrix = cm,
    display_labels   = ["Tidak Layak\n(0)", "Layak\n(1)"],
)
disp.plot(ax=ax1, cmap="Blues", colorbar=False)
ax1.set_title("Confusion Matrix\n(Test Set — 100 data)", fontweight="bold")
ax1.set_xlabel("Prediksi", fontsize=9)
ax1.set_ylabel("Aktual", fontsize=9)
for txt in ax1.texts:
    txt.set_fontsize(16)
    txt.set_fontweight("bold")

# Tambahkan label TP/TN/FP/FN
for (r, c_), val, lbl in [
    ((1, 1), TP, "TP"), ((0, 0), TN, "TN"),
    ((0, 1), FP, "FP"), ((1, 0), FN, "FN"),
]:
    ax1.text(c_ + 0.35, r - 0.35, lbl,
             fontsize=8, color="gray", fontstyle="italic")

# ── Plot 2: Bar chart Precision / Recall / F1 per kelas ──────────────────────
ax2 = fig_eval.add_subplot(gs_eval[0, 1])
metrik_lbl = ["Precision", "Recall", "F1-Score"]
layak_v    = [m["prec_layak"],  m["rec_layak"],  m["f1_layak"]]
tidak_v    = [m["prec_tidak"],  m["rec_tidak"],  m["f1_tidak"]]
x_m = np.arange(len(metrik_lbl))
w_m = 0.35

b1 = ax2.bar(x_m - w_m/2, layak_v, width=w_m,
             color=C["hijau"], label="Layak (1)", edgecolor="white")
b2 = ax2.bar(x_m + w_m/2, tidak_v, width=w_m,
             color=C["merah"], label="Tidak Layak (0)", edgecolor="white")
ax2.axhline(TARGET_METRIK, color=C["abu"], ls="--", lw=1.5, label=f"Target {int(TARGET_METRIK*100)}%")
ax2.set_xticks(x_m)
ax2.set_xticklabels(metrik_lbl, fontsize=9)
ax2.set_ylim(0, 1.18)
ax2.set_ylabel("Skor")
ax2.set_title("Precision / Recall / F1\nper Kelas", fontweight="bold")
ax2.legend(fontsize=8)
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 0.012,
             f"{h:.3f}", ha="center", fontsize=8, fontweight="bold")

# ── Plot 3: Ringkasan metrik keseluruhan ──────────────────────────────────────
ax3 = fig_eval.add_subplot(gs_eval[0, 2])
sum_lbl = ["Accuracy", "ROC-AUC", "F1 Macro", "F1\nWeighted",
           "F1 Tidak\nLayak"]
sum_v   = [m["accuracy"], m["roc_auc"], m["f1_macro"],
           m["f1_weighted"], m["f1_tidak"]]
sum_clr = [C["hijau"] if v >= TARGET_METRIK else C["oranye"] for v in sum_v]
bars_s  = ax3.bar(sum_lbl, sum_v, color=sum_clr, edgecolor="white", width=0.55)
ax3.axhline(TARGET_METRIK, color=C["abu"], ls="--", lw=1.5, label=f"Target {int(TARGET_METRIK*100)}%")
ax3.set_ylim(0, 1.18)
ax3.set_ylabel("Skor")
ax3.set_title("Metrik Keseluruhan — Test Set", fontweight="bold")
ax3.tick_params(axis="x", labelsize=8)
ax3.legend(fontsize=8)
for bar, v in zip(bars_s, sum_v):
    ax3.text(bar.get_x() + bar.get_width()/2, v + 0.012,
             f"{v:.4f}", ha="center", fontsize=8, fontweight="bold")

# ── Plot 4: ROC Curve ─────────────────────────────────────────────────────────
ax4 = fig_eval.add_subplot(gs_eval[1, 0])
fpr, tpr, thres_roc = roc_curve(y_test, y_pred_prob)
ax4.plot(fpr, tpr, color=C["biru"], lw=2.5,
         label=f"CatBoost (AUC = {m['roc_auc']:.4f})")
ax4.plot([0, 1], [0, 1], color=C["abu"], ls="--", lw=1.2,
         label="Random Classifier")
ax4.fill_between(fpr, tpr, alpha=0.10, color=C["biru"])
# Tandai threshold 0.5
idx05 = np.argmin(np.abs(thres_roc - 0.5))
ax4.scatter(fpr[idx05], tpr[idx05], color=C["merah"], s=80, zorder=5,
            label=f"Threshold 0.5\n(FPR={fpr[idx05]:.3f}, TPR={tpr[idx05]:.3f})")
ax4.set_xlabel("False Positive Rate (FPR)")
ax4.set_ylabel("True Positive Rate (TPR)")
ax4.set_title("ROC Curve", fontweight="bold")
ax4.legend(fontsize=8)
ax4.set_xlim(0, 1); ax4.set_ylim(0, 1.05)

# ── Plot 5: Precision-Recall Curve ───────────────────────────────────────────
ax5 = fig_eval.add_subplot(gs_eval[1, 1])
prob_tidak = 1 - y_pred_prob
prec_c, rec_c, _ = precision_recall_curve(y_test, prob_tidak, pos_label=0)
ap_score          = average_precision_score(y_test, prob_tidak, pos_label=0)
baseline          = (y_test == 0).sum() / len(y_test)
ax5.plot(rec_c, prec_c, color=C["merah"], lw=2.5,
         label=f"CatBoost (AP = {ap_score:.4f})")
ax5.axhline(baseline, color=C["abu"], ls="--", lw=1.2,
            label=f"Baseline ({baseline:.2f})")
ax5.fill_between(rec_c, prec_c, alpha=0.10, color=C["merah"])
ax5.set_xlabel("Recall (Kelas Tidak Layak)")
ax5.set_ylabel("Precision (Kelas Tidak Layak)")
ax5.set_title("Precision-Recall Curve\n(Kelas Tidak Layak — Minoritas)", fontweight="bold")
ax5.legend(fontsize=8)
ax5.set_xlim(0, 1); ax5.set_ylim(0, 1.05)

# ── Plot 6: Distribusi probabilitas prediksi ──────────────────────────────────
ax6 = fig_eval.add_subplot(gs_eval[1, 2])
prob_l = y_pred_prob[y_test == 1]
prob_t = y_pred_prob[y_test == 0]
ax6.hist(prob_l, bins=15, alpha=0.7, color=C["hijau"], edgecolor="white",
         label=f"Aktual Layak (n={len(prob_l)})")
ax6.hist(prob_t, bins=15, alpha=0.7, color=C["merah"], edgecolor="white",
         label=f"Aktual Tdk Layak (n={len(prob_t)})")
ax6.axvline(0.5, color="black", ls="--", lw=1.5, label="Threshold 0.5")
ax6.set_xlabel("Probabilitas Prediksi  P(Layak)")
ax6.set_ylabel("Frekuensi")
ax6.set_title("Distribusi Probabilitas Prediksi", fontweight="bold")
ax6.legend(fontsize=8)

# ── Plot 7: Bar chart detail TP/TN/FP/FN ─────────────────────────────────────
ax7 = fig_eval.add_subplot(gs_eval[2, 0])
cm_lbl  = ["TP\n(Layak\nBenar)", "TN\n(Tdk Layak\nBenar)",
           "FP\n(False\nAlarm)", "FN\n(Salah\nTolak)"]
cm_v    = [TP, TN, FP, FN]
cm_clr  = [C["hijau"], C["hijau"], C["merah"], C["oranye"]]
bars_cm = ax7.bar(cm_lbl, cm_v, color=cm_clr, edgecolor="white", width=0.55)
ax7.set_ylabel("Jumlah")
ax7.set_title("Detail Confusion Matrix\n(TP / TN / FP / FN)", fontweight="bold")
for bar, v in zip(bars_cm, cm_v):
    ax7.text(bar.get_x() + bar.get_width()/2, v + 0.3,
             str(v), ha="center", fontsize=12, fontweight="bold")
total = TP + TN + FP + FN
ax7.text(0.98, 0.97, f"Total: {total}", transform=ax7.transAxes,
         ha="right", va="top", fontsize=8, color=C["abu"])

# ── Plot 8: Heatmap metrik per kelas ─────────────────────────────────────────
ax8 = fig_eval.add_subplot(gs_eval[2, 1])
hm_data = np.array([
    [m["prec_layak"],  m["rec_layak"],  m["f1_layak"]],
    [m["prec_tidak"], m["rec_tidak"],  m["f1_tidak"]],
])
hm_lbl_x = ["Precision", "Recall", "F1-Score"]
hm_lbl_y = ["Layak (1)", "Tidak Layak (0)"]
im = ax8.imshow(hm_data, cmap="RdYlGn", vmin=0.70, vmax=1.0, aspect="auto")
ax8.set_xticks([0, 1, 2]); ax8.set_xticklabels(hm_lbl_x, fontsize=9)
ax8.set_yticks([0, 1]);    ax8.set_yticklabels(hm_lbl_y, fontsize=9)
plt.colorbar(im, ax=ax8, shrink=0.85)
for i in range(2):
    for j in range(3):
        v = hm_data[i, j]
        ax8.text(j, i, f"{v:.4f}", ha="center", va="center",
                 fontsize=11, fontweight="bold",
                 color="white" if v < 0.82 else "black")
ax8.set_title("Heatmap Precision / Recall / F1\nper Kelas", fontweight="bold")

# ── Plot 9: Ringkasan teks ────────────────────────────────────────────────────
ax9 = fig_eval.add_subplot(gs_eval[2, 2])
ax9.axis("off")
status_acc = "LULUS" if m["accuracy"] >= TARGET_METRIK else "BELUM"
status_f1  = "LULUS" if m["f1_tidak"] >= TARGET_METRIK else "BELUM"
status_auc = "LULUS" if m["roc_auc"]  >= TARGET_METRIK else "BELUM"
warna_box  = C["hijau"] if all(
    [m["accuracy"] >= TARGET_METRIK,
     m["f1_tidak"] >= TARGET_METRIK,
     m["roc_auc"]  >= TARGET_METRIK]
) else C["oranye"]

ringkasan = (
    "RINGKASAN EVALUASI\n" + "─" * 28 + "\n\n"
    f"Dataset SKTM (n=500)\n"
    f"Fitur final  : {len(feature_cols)}\n"
    f"Test Set     : 100 data\n\n"
    f"Accuracy    : {m['accuracy']:.4f}  [{status_acc}]\n"
    f"F1 Tdk Layak: {m['f1_tidak']:.4f}  [{status_f1}]\n"
    f"ROC-AUC     : {m['roc_auc']:.4f}  [{status_auc}]\n\n"
    f"Confusion Matrix:\n"
    f"  TP={TP}  TN={TN}\n"
    f"  FP={FP}  FN={FN}\n\n"
    f"Target >= {int(TARGET_METRIK*100)}% semua metrik\n"
    f"Best iteration  : {best_iter}\n"
    f"Best val F1     : {best_val_f1:.4f}"
)
ax9.text(0.04, 0.97, ringkasan,
         transform=ax9.transAxes, fontsize=9,
         verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.6",
                   facecolor=warna_box + "22",
                   edgecolor=warna_box, linewidth=2))

fig_eval.suptitle(
    "Evaluasi Model CatBoost — Prediksi Kelayakan SKTM\n"
    f"Dataset: 500 data | {len(feature_cols)} Fitur Final (16 Asli + 4 Skor) | CatBoost depth={CB_PARAMS['depth']} | RS={RANDOM_STATE}",
    fontsize=13, fontweight="bold", y=1.01,
)
fig_eval.tight_layout()
simpan_plot(fig_eval, "E1_evaluasi_utama.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — STRATIFIED K-FOLD CROSS-VALIDATION (k=5)
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 4 — STRATIFIED K-FOLD CROSS-VALIDATION (k=5)")

print("""
  Tujuan:
    StratifiedKFold memastikan proporsi kelas minoritas (tidak layak)
    terjaga di setiap fold. Evaluasi pada 5 fold berbeda menghasilkan
    estimasi performa yang lebih dapat dipercaya dibandingkan
    single train-test split.

  Konfigurasi:
    k             = 5
    shuffle       = True
    random_state  = 42
    Validation    = 20% dari fold train (untuk early stopping)
""")

skf         = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
fold_records = []

print(f"  {'Fold':>5}  {'n_train':>7} {'n_test':>7}  "
      f"{'Acc':>7} {'F1 Tdk':>8} {'AUC':>8}  "
      f"{'F1 Lyk':>8} {'F1 Mac':>8}  "
      f"{'Tdk(n)':>7} {'Lyk(n)':>6}")
print(f"  {'-'*82}")

for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y), start=1):
    # Ambil data fold
    X_tr_f, X_te_f = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr_f, y_te_f = y.iloc[tr_idx], y.iloc[te_idx]

    # Split validasi internal dari fold train
    X_tri, X_vali, y_tri, y_vali = train_test_split(
        X_tr_f, y_tr_f,
        test_size    = 0.2,
        random_state = RANDOM_STATE,
        stratify     = y_tr_f,
    )

    # Buat Pool per fold
    pool_tri  = Pool(X_tri,  y_tri,  cat_features=cat_features)
    pool_vali = Pool(X_vali, y_vali, cat_features=cat_features)
    pool_tef  = Pool(X_te_f, y_te_f, cat_features=cat_features)

    # Training fold
    m_fold = CatBoostClassifier(**CB_PARAMS, random_seed=RANDOM_STATE)
    m_fold.fit(pool_tri, eval_set=pool_vali, plot=False)

    # Prediksi fold
    yp_f   = m_fold.predict(pool_tef)
    ypp_f  = m_fold.predict_proba(pool_tef)[:, 1]

    # Hitung metrik fold
    mf     = hitung_semua_metrik(y_te_f, yp_f, ypp_f)
    cm_f   = confusion_matrix(y_te_f, yp_f)
    n_tdk  = int((y_te_f == 0).sum())
    n_lyk  = int((y_te_f == 1).sum())

    print(f"  {fold_idx:>5}  {len(y_tr_f):>7} {len(y_te_f):>7}  "
          f"{mf['accuracy']:>7.4f} {mf['f1_tidak']:>8.4f} {mf['roc_auc']:>8.4f}  "
          f"{mf['f1_layak']:>8.4f} {mf['f1_macro']:>8.4f}  "
          f"{n_tdk:>7} {n_lyk:>6}")

    fold_records.append({
        "fold":        fold_idx,
        "n_train":     len(y_tr_f),
        "n_test":      len(y_te_f),
        "n_tidak":     n_tdk,
        "n_layak":     n_lyk,
        "best_iter":   m_fold.get_best_iteration(),
        "accuracy":    mf["accuracy"],
        "roc_auc":     mf["roc_auc"],
        "f1_macro":    mf["f1_macro"],
        "f1_weighted": mf["f1_weighted"],
        "prec_layak":  mf["prec_layak"],
        "rec_layak":   mf["rec_layak"],
        "f1_layak":    mf["f1_layak"],
        "prec_tidak":  mf["prec_tidak"],
        "rec_tidak":   mf["rec_tidak"],
        "f1_tidak":    mf["f1_tidak"],
        "TP":          int(cm_f[1, 1]),
        "TN":          int(cm_f[0, 0]),
        "FP":          int(cm_f[0, 1]),
        "FN":          int(cm_f[1, 0]),
    })

df_folds = pd.DataFrame(fold_records)

# ── Classification report per fold ───────────────────────────────────────────
sub("Classification Report per Fold")

# Jalankan ulang KFold untuk cetak report lengkap
for fold_idx, (tr_idx, te_idx) in enumerate(
        StratifiedKFold(n_splits=5, shuffle=True,
                        random_state=RANDOM_STATE).split(X, y),
        start=1):
    X_tr_f, X_te_f = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr_f, y_te_f = y.iloc[tr_idx], y.iloc[te_idx]
    X_tri, X_vali, y_tri, y_vali = train_test_split(
        X_tr_f, y_tr_f, test_size=0.2,
        random_state=RANDOM_STATE, stratify=y_tr_f)
    m_cr = CatBoostClassifier(**CB_PARAMS, random_seed=RANDOM_STATE)
    m_cr.fit(Pool(X_tri, y_tri, cat_features=cat_features),
             eval_set=Pool(X_vali, y_vali, cat_features=cat_features),
             plot=False)
    yp_cr  = m_cr.predict(Pool(X_te_f, y_te_f, cat_features=cat_features))
    cm_cr  = confusion_matrix(y_te_f, yp_cr)

    print(f"\n  {'═' * 58}")
    print(f"  FOLD {fold_idx}"
          f"  |  n_train={len(y_tr_f)}"
          f"  n_test={len(y_te_f)}"
          f"  (layak={int((y_te_f==1).sum())},"
          f" tidak_layak={int((y_te_f==0).sum())})")
    print(f"  {'═' * 58}")
    print(classification_report(
        y_te_f, yp_cr,
        target_names = LABEL_NAMES,
        digits       = 4,
    ))
    print(f"  Confusion Matrix Fold {fold_idx}:")
    print(f"    Aktual / Prediksi  | Tidak Layak | Layak")
    print(f"    Tidak Layak (0)    | {cm_cr[0,0]:>11} | {cm_cr[0,1]:>5}")
    print(f"    Layak (1)          | {cm_cr[1,0]:>11} | {cm_cr[1,1]:>5}")

# ── Tabel agregat K-Fold ──────────────────────────────────────────────────────
sub("Agregat 5 Fold — Mean ± Std")

print(f"\n  {'Metrik':<26} {'Mean':>8} {'±':>2} {'Std':>7}  "
      f"{'Min':>7} {'Max':>7}  {'Status':>12}")
print(f"  {'-'*74}")

kfold_summary = {}
for col, lbl, thr in [
    ("accuracy",    "Accuracy",              0.85),
    ("f1_tidak",    "F1 Tidak Layak",        0.85),
    ("roc_auc",     "ROC-AUC",               0.85),
    ("f1_macro",    "F1 Macro",              0.80),
    ("f1_weighted", "F1 Weighted",           0.85),
    ("prec_tidak",  "Precision Tidak Layak", 0.80),
    ("rec_tidak",   "Recall Tidak Layak",    0.85),
    ("f1_layak",    "F1 Layak",              0.90),
    ("prec_layak",  "Precision Layak",       0.90),
    ("rec_layak",   "Recall Layak",          0.90),
]:
    vals = df_folds[col]
    mean_v, std_v = vals.mean(), vals.std()
    ok     = mean_v >= thr
    status = "[BAIK]" if ok else "[PERLU REVIEW]"
    kfold_summary[col] = (mean_v, std_v)
    print(f"  {lbl:<26} {mean_v:>8.4f}  ± {std_v:>6.4f}  "
          f"{vals.min():>7.4f} {vals.max():>7.4f}  {status:>12}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — VISUALISASI K-FOLD
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 5 — VISUALISASI K-FOLD")

fold_x   = np.arange(1, 6)
fold_lbl = [f"Fold {i}" for i in range(1, 6)]

fig_kf = plt.figure(figsize=(20, 14))
gs_kf  = gridspec.GridSpec(3, 3, figure=fig_kf, hspace=0.48, wspace=0.35)

metrik_kf = [
    ("accuracy",   "Accuracy",             C["biru"]),
    ("f1_tidak",   "F1 Tidak Layak\n(Metrik Utama)", C["merah"]),
    ("roc_auc",    "ROC-AUC",              C["hijau"]),
    ("prec_tidak", "Precision Tidak Layak",C["oranye"]),
    ("rec_tidak",  "Recall Tidak Layak",   C["ungu"]),
    ("f1_layak",   "F1 Layak",             C["biru"]),
]

for ax_idx, (col, lbl, clr) in enumerate(metrik_kf):
    ax = fig_kf.add_subplot(gs_kf[ax_idx // 3, ax_idx % 3])
    vals  = df_folds[col].values
    mv, sv = vals.mean(), vals.std()
    bclr   = [C["hijau"] if v >= TARGET_METRIK else C["oranye"] for v in vals]

    bars = ax.bar(fold_x, vals, color=bclr, edgecolor="white", width=0.55)
    ax.axhline(mv, color="black", ls="--", lw=1.5,
               label=f"Mean = {mv:.4f} ± {sv:.4f}")
    ax.axhline(TARGET_METRIK, color=C["abu"], ls=":", lw=1.2,
               label=f"Target {int(TARGET_METRIK*100)}%")
    ax.fill_between(fold_x, mv - sv, mv + sv, alpha=0.10, color=clr)

    ax.set_xticks(fold_x)
    ax.set_xticklabels(fold_lbl, fontsize=8)
    lo = max(0.50, vals.min() - 0.10)
    ax.set_ylim(lo, 1.12)
    ax.set_ylabel("Skor")
    ax.set_title(lbl, fontweight="bold")
    ax.legend(fontsize=7)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                f"{v:.4f}", ha="center", fontsize=8, fontweight="bold")

# ── Plot 7: Heatmap metrik per fold ──────────────────────────────────────────
ax_hm = fig_kf.add_subplot(gs_kf[2, 0])
hm_k_cols = ["accuracy", "roc_auc", "f1_macro", "f1_tidak", "f1_layak"]
hm_k_lbl  = ["Acc", "AUC", "F1M", "F1-", "F1+"]
hm_k_data = df_folds[hm_k_cols].values
vmin_k    = max(0.55, hm_k_data.min() - 0.04)
im_k      = ax_hm.imshow(hm_k_data, cmap="RdYlGn", vmin=vmin_k, vmax=1.0, aspect="auto")
ax_hm.set_xticks(range(len(hm_k_lbl)))
ax_hm.set_xticklabels(hm_k_lbl, fontsize=9)
ax_hm.set_yticks(range(5))
ax_hm.set_yticklabels(fold_lbl, fontsize=9)
for i in range(5):
    for j in range(len(hm_k_cols)):
        v = hm_k_data[i, j]
        ax_hm.text(j, i, f"{v:.3f}", ha="center", va="center",
                   fontsize=9, fontweight="bold",
                   color="white" if v < vmin_k + 0.12 else "black")
plt.colorbar(im_k, ax=ax_hm, shrink=0.85)
ax_hm.set_title("Heatmap Metrik per Fold", fontweight="bold")

# ── Plot 8: Box plot distribusi metrik ───────────────────────────────────────
ax_bp = fig_kf.add_subplot(gs_kf[2, 1])
bp_data = [df_folds["accuracy"].values,
           df_folds["f1_tidak"].values,
           df_folds["roc_auc"].values]
bp_lbl  = ["Accuracy", "F1 Tidak\nLayak", "ROC-AUC"]
bp      = ax_bp.boxplot(bp_data, labels=bp_lbl, patch_artist=True,
                        medianprops=dict(color="black", linewidth=2))
bp_clr  = [C["biru"], C["merah"], C["hijau"]]
for patch, clr in zip(bp["boxes"], bp_clr):
    patch.set_facecolor(clr + "88")
    patch.set_edgecolor(clr)
ax_bp.axhline(TARGET_METRIK, color=C["abu"], ls="--", lw=1.2,
              label=f"Target {int(TARGET_METRIK*100)}%")
ax_bp.set_ylim(max(0.5, min([v.min() for v in bp_data]) - 0.05), 1.08)
ax_bp.set_ylabel("Skor")
ax_bp.set_title("Box Plot Distribusi Metrik\n(5 Fold)", fontweight="bold")
ax_bp.legend(fontsize=8)

# ── Plot 9: Ringkasan KFold teks ─────────────────────────────────────────────
ax_txt = fig_kf.add_subplot(gs_kf[2, 2])
ax_txt.axis("off")
kf_am, kf_as = kfold_summary["accuracy"]
kf_fm, kf_fs = kfold_summary["f1_tidak"]
kf_rm, kf_rs = kfold_summary["roc_auc"]
kfold_stabil  = all([kf_as < 0.04, kf_fs < 0.06, kf_rs < 0.04])
w_kf          = C["hijau"] if kfold_stabil else C["oranye"]

ringkasan_kf = (
    "RINGKASAN K-FOLD (k=5)\n" + "─" * 26 + "\n\n"
    f"Accuracy  : {kf_am:.4f} ± {kf_as:.4f}\n"
    f"F1 Tidak  : {kf_fm:.4f} ± {kf_fs:.4f}\n"
    f"ROC-AUC   : {kf_rm:.4f} ± {kf_rs:.4f}\n\n"
    f"{'KONSISTEN' if kfold_stabil else 'PERLU REVIEW'}\n\n"
    f"Setiap fold:\n"
    f"  Train = {df_folds['n_train'].iloc[0]} baris\n"
    f"  Test  = {df_folds['n_test'].iloc[0]} baris\n"
    f"  Tdk Layak per fold: {df_folds['n_tidak'].iloc[0]}-{df_folds['n_tidak'].iloc[-1]}\n\n"
    f"Distribusi target dijaga\noleh StratifiedKFold\ndi setiap fold."
)
ax_txt.text(0.04, 0.97, ringkasan_kf,
            transform=ax_txt.transAxes, fontsize=9,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.6",
                      facecolor=w_kf + "22",
                      edgecolor=w_kf, linewidth=2))

fig_kf.suptitle(
    "Stratified K-Fold Validation (k=5) — CatBoost SKTM\n"
    "Evaluasi Konsistensi Performa Model di 5 Partisi Data Berbeda",
    fontsize=13, fontweight="bold", y=1.01,
)
fig_kf.tight_layout()
simpan_plot(fig_kf, "E2_kfold_validation.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — RINGKASAN PERFORMA MODEL
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 6 — RINGKASAN PERFORMA MODEL")

lulus_acc = m["accuracy"]  >= TARGET_METRIK
lulus_f1  = m["f1_tidak"]  >= TARGET_METRIK
lulus_auc = m["roc_auc"]   >= TARGET_METRIK
semua_lulus = lulus_acc and lulus_f1 and lulus_auc

print(f"""
  ╔════════════════════════════════════════════════════════════════╗
  ║  RINGKASAN EVALUASI — CatBoost 16 Fitur + 4 Skor Komposit     ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  A. EVALUASI TEST SET (Single Split RS={RANDOM_STATE})              ║
  ║  ─────────────────────────────────────────────────────────  ║
  ║  Accuracy          : {m['accuracy']:.4f}    {'[LULUS]' if lulus_acc else '[BELUM]'}                         ║
  ║  F1 Tidak Layak    : {m['f1_tidak']:.4f}    {'[LULUS]' if lulus_f1 else '[BELUM]'}   << METRIK UTAMA      ║
  ║  ROC-AUC           : {m['roc_auc']:.4f}    {'[LULUS]' if lulus_auc else '[BELUM]'}                         ║
  ║  F1 Macro          : {m['f1_macro']:.4f}                              ║
  ║  Precision Tdk     : {m['prec_tidak']:.4f}                              ║
  ║  Recall Tdk        : {m['rec_tidak']:.4f}                              ║
  ║  TP={TP}  TN={TN}  FP={FP}  FN={FN}                              ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  B. STRATIFIED K-FOLD (k=5)                                  ║
  ║  ─────────────────────────────────────────────────────────  ║
  ║  Accuracy          : {kf_am:.4f} ± {kf_as:.4f}                     ║
  ║  F1 Tidak Layak    : {kf_fm:.4f} ± {kf_fs:.4f}   << METRIK UTAMA  ║
  ║  ROC-AUC           : {kf_rm:.4f} ± {kf_rs:.4f}                     ║
  ║  Konsistensi KFold : {'BAIK' if kfold_stabil else 'PERLU REVIEW'}                              ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  KESIMPULAN EVALUASI                                         ║
  ║  {'Model MEMENUHI target evaluasi' if semua_lulus else 'Model BELUM memenuhi semua target'} (≥{int(TARGET_METRIK*100)}% semua metrik)    ║
  ╚════════════════════════════════════════════════════════════════╝
""")

print(f"""
  MODEL FINAL YANG DIEVALUASI:
    - 16 fitur asli bersih
    - 4 skor komposit: {SCORE_FEATURES}
    - skor_kerentanan_total: TIDAK digunakan
    - fitur leakage dibuang: {LEAKAGE_COLS}
    - dummy baseline disimpan pada E_baseline_dummy_comparison.csv
""")

# ── Simpan semua CSV ──────────────────────────────────────────────────────────
sub("Simpan Output CSV")

# Metrik test set
pd.DataFrame([{
    "split":       "test_set",
    "random_state": RANDOM_STATE,
    "model_variant": "CatBoost Regularized + 16 Fitur Asli + 4 Skor Komposit",
    "n_features": len(feature_cols),
    "n_score_features": len(SCORE_FEATURES),
    "score_features": ", ".join(SCORE_FEATURES),
    "removed_leakage_cols": ", ".join(LEAKAGE_COLS),
    **m,
    "TP": TP, "TN": TN, "FP": FP, "FN": FN,
    "best_iteration": best_iter,
    "best_val_f1":    round(best_val_f1, 4),
}]).to_csv(os.path.join(OUTPUT_DIR, "E_metrik_test_set.csv"), index=False)

# Metrik K-Fold per fold
df_folds.to_csv(os.path.join(OUTPUT_DIR, "E_kfold_per_fold.csv"), index=False)

# Agregat K-Fold
kf_agg_rows = []
for col, lbl in [
    ("accuracy","Accuracy"), ("f1_tidak","F1 Tidak Layak"),
    ("roc_auc","ROC-AUC"), ("f1_macro","F1 Macro"),
    ("prec_tidak","Precision Tidak"), ("rec_tidak","Recall Tidak"),
    ("f1_layak","F1 Layak"),
]:
    vals = df_folds[col]
    kf_agg_rows.append({
        "metrik": lbl,
        "mean":   round(vals.mean(), 4),
        "std":    round(vals.std(),  4),
        "min":    round(vals.min(),  4),
        "max":    round(vals.max(),  4),
    })
pd.DataFrame(kf_agg_rows).to_csv(
    os.path.join(OUTPUT_DIR, "E_kfold_agregat.csv"), index=False)

print(f"\n  [CSV] E_metrik_test_set.csv")
print(f"  [CSV] E_kfold_per_fold.csv")
print(f"  [CSV] E_kfold_agregat.csv")
print(f"\n  Semua output -> {OUTPUT_DIR}/")

# ── Penutup ───────────────────────────────────────────────────────────────────
sep("SELESAI — evaluasi_validasi_model.py")
print(f"""
  File    : evaluasi_validasi_model.py
  Dataset : {FILE_PATH}
  Model   : CatBoostClassifier regularized + 16 fitur asli + 4 skor
            depth={CB_PARAMS['depth']} iterations={CB_PARAMS['iterations']} lr={CB_PARAMS['learning_rate']} rsm={CB_PARAMS.get('rsm')}

  Output plots  :
    outputs/evaluasi/E1_evaluasi_utama.png
    outputs/evaluasi/E2_kfold_validation.png

  Output CSV    :
    outputs/evaluasi/E_metrik_test_set.csv
    outputs/evaluasi/E_kfold_per_fold.csv
    outputs/evaluasi/E_kfold_agregat.csv
    outputs/evaluasi/E_baseline_dummy_comparison.csv
    outputs/evaluasi/E_fitur_final_20_model.csv
    outputs/evaluasi/E_statistik_4_skor_komposit.csv

  Alur penelitian:
    [1] training.py               → Pelatihan model
    [2] evaluasi_validasi_model.py → Evaluasi performa  (file ini)
    [3] pengujian_robustness.py   → Robustness & stabilitas
""")