"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              training.py                                     ║
║  Implementasi Algoritma CatBoost untuk Rekomendasi Kelayakan SKTM           ║
║  Bagian 1 dari 3: Pelatihan Model                                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Penelitian : Implementasi Algoritma Categorical Boosting (CatBoost)        ║
║               untuk Rekomendasi Kelayakan Penerbitan SKTM                   ║
║  Dataset    : DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx                  ║
║  Total Data : 500 baris | Target: status kelayakan                           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  ALUR PROSES:                                                                ║
║  BAGIAN 1 — Konfigurasi & Import Library                                    ║
║  BAGIAN 2 — Load Dataset                                                    ║
║  BAGIAN 3 — Eksplorasi & Validasi Awal Dataset                              ║
║  BAGIAN 4 — Cleaning: Hapus Kolom Konstan & Fitur Leakage                  ║
║  BAGIAN 5 — Klasifikasi & Analisis Data Lengkap                             ║
║  BAGIAN 6 — Persiapan Fitur & Pembagian Data                               ║
║  BAGIAN 7 — Pembuatan CatBoost Pool                                         ║
║  BAGIAN 8 — Konfigurasi & Training Model CatBoost                          ║
║  BAGIAN 9 — Simpan Model & Metadata Pipeline                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan : python training.py                                               ║
║  Output   : outputs/training/                                                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — KONFIGURASI & IMPORT LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

import os
import warnings
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")

# ── Konfigurasi direktori output ──────────────────────────────────────────────
OUTPUT_DIR = os.path.join("outputs", "training")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Konfigurasi direktori model final untuk deployment / Streamlit ───────────
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Konfigurasi tampilan plot ─────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi":        130,
    "figure.facecolor":  "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "axes.titlesize":    11,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
})

# ── Palet warna konsisten ─────────────────────────────────────────────────────
WARNA = {
    "layak":    "#27ae60",   # hijau  — kelas layak
    "tidak":    "#e74c3c",   # merah  — kelas tidak layak
    "primer":   "#2980b9",   # biru   — aksen utama
    "sekunder": "#8e44ad",   # ungu   — aksen kedua
    "oranye":   "#e67e22",
    "abu":      "#7f8c8d",
    "kuning":   "#f39c12",
}

# ── Konstanta dataset ─────────────────────────────────────────────────────────
FILE_PATH    = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"
TARGET_COL   = "status kelayakan"
LABEL_MAP    = {"layak": 1, "tidak layak": 0}
LABEL_INV    = {1: "Layak", 0: "Tidak Layak"}

# Kolom yang dihapus karena tidak informatif (nilai sama semua baris)
KONSTAN_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

# Kolom yang dihapus karena terbukti data leakage
# (investigasi lengkap ada di pengujian_robustness_model.py)
LEAKAGE_COLS = [
    "gaji",                        # perfect separator (1-node acc = 1.00)
    "atap",                        # r = 0.937 dengan target (kriteria label)
    "mampu beli baju 2x setahun",  # r = 0.852 (indirect leakage dari gaji)
]

# ── Konstanta model ───────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20

# Parameter CatBoostClassifier
CB_PARAMS = {
    "iterations":            500,
    "learning_rate":         0.1,
    "depth":                 5,
    "auto_class_weights":    "Balanced",
    "eval_metric":           "F1",
    "early_stopping_rounds": 50,
    "random_seed":           RANDOM_STATE,
    "verbose":               50,
}

# ── Fungsi utilitas ───────────────────────────────────────────────────────────
def sep(teks, lebar=72):
    """Cetak separator bagian."""
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)

def sub(teks):
    """Cetak separator sub-bagian."""
    print(f"\n  {'─' * 62}")
    print(f"  {teks}")
    print(f"  {'─' * 62}")

def simpan(fig, nama):
    """Simpan figure ke direktori output."""
    path = os.path.join(OUTPUT_DIR, nama)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] Disimpan -> {path}")
    return path

def pct_bar(ax, bars):
    """Tambahkan label nilai + persen di atas setiap bar."""
    total = sum(bar.get_height() for bar in bars)
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + total * 0.01,
                f"{int(h)}\n({h/total*100:.1f}%)",
                ha="center", va="bottom",
                fontsize=8, fontweight="bold",
            )


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — LOAD DATASET
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 2 — LOAD DATASET")

print(f"\n  Membaca file: {FILE_PATH}")
df = pd.read_excel(FILE_PATH)

print(f"\n  ✔  File berhasil dibaca.")
print(f"     Ukuran awal dataset : {df.shape[0]} baris × {df.shape[1]} kolom")
print(f"\n  Daftar semua kolom ({df.shape[1]}):")
for i, col in enumerate(df.columns, 1):
    print(f"    {i:>2}. {col:<45} | dtype: {str(df[col].dtype)}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — EKSPLORASI & VALIDASI AWAL DATASET
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 3 — EKSPLORASI & VALIDASI AWAL DATASET")

# ── 3.1 Missing Value ─────────────────────────────────────────────────────────
sub("3.1 — Pemeriksaan Missing Value")
mv = df.isnull().sum()
mv_total = mv.sum()
if mv_total == 0:
    print(f"\n  ✔  Tidak ditemukan missing value di seluruh {df.shape[1]} kolom.")
else:
    print(f"\n  ⚠  Ditemukan {mv_total} missing value:")
    print(mv[mv > 0].to_string())

# ── 3.2 Duplikasi Baris ───────────────────────────────────────────────────────
sub("3.2 — Pemeriksaan Duplikasi Baris")
dup = df.duplicated().sum()
print(f"\n  Jumlah baris duplikat : {dup}")
if dup == 0:
    print(f"  ✔  Tidak ada baris duplikat.")
else:
    print(f"  ⚠  Terdapat {dup} baris duplikat — perlu diperhatikan.")

# ── 3.3 Tipe Data ─────────────────────────────────────────────────────────────
sub("3.3 — Ringkasan Tipe Data")
print(f"\n  {'Kolom':<45} {'Tipe':>10}  {'Unik':>6}")
print(f"  {'-'*64}")
for col in df.columns:
    print(f"  {col:<45} {str(df[col].dtype):>10}  {df[col].nunique():>6}")

# ── 3.4 Statistik Deskriptif Awal ────────────────────────────────────────────
sub("3.4 — Statistik Deskriptif Kolom Numerik (Sebelum Cleaning)")
num_raw = df.select_dtypes(include=[np.number]).columns.tolist()
if num_raw:
    print(f"\n{df[num_raw].describe().round(2).to_string()}")

# ── 3.5 Distribusi Nilai Target Awal ─────────────────────────────────────────
sub("3.5 — Distribusi Nilai Target (Sebelum Cleaning)")
vc_target = df[TARGET_COL].value_counts()
print(f"\n  Kolom target : '{TARGET_COL}'")
print(f"  Nilai unik   : {df[TARGET_COL].unique().tolist()}")
for label, count in vc_target.items():
    print(f"    {label:<20} : {count} data ({count/len(df)*100:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — CLEANING: HAPUS KOLOM KONSTAN & FITUR LEAKAGE
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 4 — CLEANING: HAPUS KOLOM KONSTAN & FITUR LEAKAGE")

# ── 4.1 Hapus Kolom Konstan ───────────────────────────────────────────────────
sub("4.1 — Hapus Kolom Konstan (Nilai Sama di Seluruh Baris)")
print(f"\n  Alasan penghapusan: kolom dengan satu nilai unik tidak mengandung")
print(f"  informasi diskriminatif untuk proses pembelajaran model.")
for col in KONSTAN_COLS:
    print(f"\n    Kolom : '{col}'")
    print(f"    Nilai : {df[col].unique().tolist()}")
    print(f"    Status: DIHAPUS")

df.drop(columns=KONSTAN_COLS, inplace=True)
print(f"\n  ✔  {len(KONSTAN_COLS)} kolom konstan dihapus.")
print(f"     Dataset sekarang : {df.shape[0]} baris × {df.shape[1]} kolom")

# ── 4.2 Hapus Fitur Leakage ───────────────────────────────────────────────────
sub("4.2 — Hapus Fitur Leakage")
print(f"""
  Definisi leakage: fitur yang secara tidak sah membocorkan informasi
  label/target ke dalam proses training, sehingga model terkesan akurat
  padahal hanya menghafal label bukan belajar pola sesungguhnya.

  Investigasi lengkap dengan bukti statistik tersedia di:
  --> pengujian_robustness_model.py (Bagian 1: Audit Data Leakage)

  Ringkasan temuan:""")

leakage_info = [
    ("gaji",                       "Perfect separator",     "1-node acc = 1.0000, r = -0.8585"),
    ("atap",                       "Kriteria label bocor",  "1-node acc = 0.9820, r = +0.9371"),
    ("mampu beli baju 2x setahun", "Indirect leakage",      "1-node acc = 0.9580, r = +0.8516"),
]
for col, jenis, bukti in leakage_info:
    print(f"    [{jenis}] '{col}'")
    print(f"      Bukti: {bukti} — DIHAPUS")

df.drop(columns=LEAKAGE_COLS, inplace=True)
print(f"\n  ✔  {len(LEAKAGE_COLS)} fitur leakage dihapus.")
print(f"     Dataset bersih : {df.shape[0]} baris × {df.shape[1]} kolom")

# ── 4.3 Ringkasan Setelah Cleaning ────────────────────────────────────────────
sub("4.3 — Ringkasan Dataset Setelah Cleaning")
print(f"\n  Kolom awal      : 22")
print(f"  Dihapus konstan : {len(KONSTAN_COLS)}")
print(f"  Dihapus leakage : {len(LEAKAGE_COLS)}")
print(f"  Kolom akhir     : {df.shape[1]}  ({df.shape[1]-1} fitur + 1 target)")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — KLASIFIKASI & ANALISIS DATA LENGKAP
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 5 — KLASIFIKASI & ANALISIS DATA LENGKAP")

# Encode target untuk analisis numerik
df["target_num"] = df[TARGET_COL].map(LABEL_MAP)

# Identifikasi tipe fitur (sebelum split)
feature_cols = [c for c in df.columns if c not in [TARGET_COL, "target_num"]]
cat_features  = [c for c in feature_cols
                 if str(df[c].dtype) in ("object", "string", "str")]
num_features  = [c for c in feature_cols if c not in cat_features]

df_layak = df[df[TARGET_COL] == "layak"]
df_tidak = df[df[TARGET_COL] == "tidak layak"]

# ── 5.1 Distribusi Kelas Target ───────────────────────────────────────────────
sub("5.1 — Distribusi Kelas Target")

n_total = len(df)
n_layak = len(df_layak)
n_tidak = len(df_tidak)
rasio   = n_layak / n_tidak

print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │               DISTRIBUSI KELAS TARGET                       │
  ├──────────────────────────────┬──────────────────────────────┤
  │  Total Data                  │  {n_total:<28}│
  ├──────────────────────────────┼──────────────────────────────┤
  │  Kelas LAYAK     (label=1)   │  {n_layak:<5} data ({n_layak/n_total*100:.1f}%)              │
  │  Kelas TIDAK LAYAK (label=0) │  {n_tidak:<5} data ({n_tidak/n_total*100:.1f}%)               │
  ├──────────────────────────────┼──────────────────────────────┤
  │  Rasio Ketidakseimbangan     │  {rasio:.1f} : 1 (layak : tidak layak)│
  │  Kategori Imbalance          │  {'Ringan (<10:1) — masih dapat ditangani' if rasio < 10 else 'Berat (>10:1)':28}│
  └──────────────────────────────┴──────────────────────────────┘
""")
print(f"  Catatan: Karena ketidakseimbangan kelas, digunakan parameter")
print(f"  auto_class_weights='Balanced' pada CatBoost dan metrik evaluasi")
print(f"  utama adalah F1-score kelas tidak layak (kelas minoritas).")

# ── 5.2 Statistik Deskriptif Fitur Numerik per Kelas ─────────────────────────
sub("5.2 — Statistik Deskriptif Fitur Numerik per Kelas")

for col in num_features:
    print(f"\n  Fitur: {col.upper()}")
    print(f"  {'Statistik':<20} {'Keseluruhan':>13} {'LAYAK':>13} {'TIDAK LAYAK':>13}")
    print(f"  {'-'*60}")
    for stat, fn in [
        ("Jumlah (n)",  lambda x: f"{len(x):>13,}"),
        ("Rata-rata",   lambda x: f"{x.mean():>13.2f}"),
        ("Median",      lambda x: f"{x.median():>13.2f}"),
        ("Std Dev",     lambda x: f"{x.std():>13.2f}"),
        ("Minimum",     lambda x: f"{x.min():>13.2f}"),
        ("Maksimum",    lambda x: f"{x.max():>13.2f}"),
    ]:
        print(f"  {stat:<20} {fn(df[col])} {fn(df_layak[col])} {fn(df_tidak[col])}")

# ── 5.3 Distribusi Fitur Kategorikal per Kelas ────────────────────────────────
sub("5.3 — Distribusi Fitur Kategorikal per Kelas")

for col in cat_features:
    ct = pd.crosstab(df[col], df[TARGET_COL])
    ct["Total"]     = ct.sum(axis=1)
    ct["%Layak"]    = (ct.get("layak",    0) / ct["Total"] * 100).round(1)
    ct["%TdkLayak"] = (ct.get("tidak layak", 0) / ct["Total"] * 100).round(1)
    ct = ct.sort_values("Total", ascending=False)

    print(f"\n  ── {col.upper()} ──")
    print(f"  {'Nilai':<35} {'Layak':>7} {'TdkLayak':>9} {'Total':>7} {'%Layak':>8} {'%TdkLayak':>10}")
    print(f"  {'-'*78}")
    for idx, row in ct.iterrows():
        print(f"  {str(idx):<35} "
              f"{int(row.get('layak', 0)):>7} "
              f"{int(row.get('tidak layak', 0)):>9} "
              f"{int(row['Total']):>7} "
              f"{row['%Layak']:>7.1f}% "
              f"{row['%TdkLayak']:>9.1f}%")

# ── 5.4 Profil Ringkas Pemohon per Kelas ─────────────────────────────────────
sub("5.4 — Profil Ringkas Pemohon per Kelas")

print(f"\n  PROFIL KELAS LAYAK (n={n_layak}):")
print(f"    Konsumsi listrik rata-rata : {df_layak['konsumsi listrik'].mean():.0f} kWh")
print(f"    Frekuensi makan rata-rata  : {df_layak['frekuensi makan per hari'].mean():.2f}x/hari")
print(f"    Jumlah kenderaan rata-rata : {df_layak['jumlah kenderaan'].mean():.2f} unit")

for col in ["pekerjaan", "tempat tinggal", "dinding", "pendidikan tertinggi"]:
    modus = df_layak[col].mode()[0]
    pct   = (df_layak[col] == modus).mean() * 100
    print(f"    {col:<35} : {modus} ({pct:.1f}%)")

print(f"\n  PROFIL KELAS TIDAK LAYAK (n={n_tidak}):")
print(f"    Konsumsi listrik rata-rata : {df_tidak['konsumsi listrik'].mean():.0f} kWh")
print(f"    Frekuensi makan rata-rata  : {df_tidak['frekuensi makan per hari'].mean():.2f}x/hari")
print(f"    Jumlah kenderaan rata-rata : {df_tidak['jumlah kenderaan'].mean():.2f} unit")

for col in ["pekerjaan", "tempat tinggal", "dinding", "pendidikan tertinggi"]:
    modus = df_tidak[col].mode()[0]
    pct   = (df_tidak[col] == modus).mean() * 100
    print(f"    {col:<35} : {modus} ({pct:.1f}%)")

# ── 5.5 Visualisasi 1: Distribusi Target ─────────────────────────────────────
sub("5.5 — Visualisasi Distribusi Kelas Target")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Bar chart
ax = axes[0]
labels_t  = ["Layak\n(label=1)", "Tidak Layak\n(label=0)"]
values_t  = [n_layak, n_tidak]
colors_t  = [WARNA["layak"], WARNA["tidak"]]
bars_t    = ax.bar(labels_t, values_t, color=colors_t, edgecolor="white",
                   width=0.5, linewidth=1.5)
ax.set_ylabel("Jumlah Data")
ax.set_title("Distribusi Kelas Target\n(Jumlah Absolut)", fontweight="bold")
ax.set_ylim(0, max(values_t) * 1.25)
for bar, v in zip(bars_t, values_t):
    ax.text(bar.get_x() + bar.get_width()/2, v + 8,
            f"{v} data\n({v/n_total*100:.1f}%)",
            ha="center", fontsize=10, fontweight="bold")

# Pie chart
ax = axes[1]
wedges, texts, autotexts = ax.pie(
    values_t, labels=labels_t, colors=colors_t,
    autopct="%1.1f%%", startangle=90,
    wedgeprops=dict(edgecolor="white", linewidth=2),
)
for at in autotexts:
    at.set_fontsize(11)
    at.set_fontweight("bold")
ax.set_title("Proporsi Kelas Target\n(Persentase)", fontweight="bold")

# Rasio imbalance
ax = axes[2]
ax.axis("off")
info_text = (
    f"RINGKASAN DATASET\n"
    f"{'─' * 30}\n\n"
    f"Total data       : {n_total}\n"
    f"Layak     (1)    : {n_layak} ({n_layak/n_total*100:.1f}%)\n"
    f"Tidak Layak (0)  : {n_tidak} ({n_tidak/n_total*100:.1f}%)\n\n"
    f"Rasio imbalance  : {rasio:.1f}:1\n"
    f"Kategori         : Ringan\n\n"
    f"Penanganan       :\n"
    f"  auto_class_weights\n"
    f"  = 'Balanced'\n\n"
    f"Metrik utama     :\n"
    f"  F1-score kelas\n"
    f"  tidak layak (0)\n\n"
    f"Fitur aktif      : 16\n"
    f"  - Kategorikal  : 13\n"
    f"  - Numerik      : 3"
)
ax.text(0.05, 0.95, info_text,
        transform=ax.transAxes, fontsize=9.5,
        verticalalignment="top", fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.7",
                  facecolor="#eaf4fb", edgecolor=WARNA["primer"], linewidth=2))

fig.suptitle("Analisis Distribusi Kelas — Dataset SKTM (n=500)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
simpan(fig, "01_distribusi_target.png")

# ── 5.6 Visualisasi 2: Fitur Numerik per Kelas ───────────────────────────────
sub("5.6 — Visualisasi Fitur Numerik per Kelas")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col in zip(axes, num_features):
    ax.hist(df_layak[col], bins=12, alpha=0.7, color=WARNA["layak"],
            edgecolor="white", label=f"Layak (n={n_layak})")
    ax.hist(df_tidak[col], bins=12, alpha=0.7, color=WARNA["tidak"],
            edgecolor="white", label=f"Tidak Layak (n={n_tidak})")
    ax.axvline(df_layak[col].mean(), color=WARNA["layak"],
               linestyle="--", linewidth=2,
               label=f"Mean Layak: {df_layak[col].mean():.1f}")
    ax.axvline(df_tidak[col].mean(), color=WARNA["tidak"],
               linestyle="--", linewidth=2,
               label=f"Mean Tdk Layak: {df_tidak[col].mean():.1f}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frekuensi")
    ax.set_title(f"Distribusi: {col.title()}", fontweight="bold")
    ax.legend(fontsize=7.5)

fig.suptitle("Distribusi Fitur Numerik per Kelas Target",
             fontsize=13, fontweight="bold")
fig.tight_layout()
simpan(fig, "02_fitur_numerik_per_kelas.png")

# ── 5.7 Visualisasi 3–5: Fitur Kategorikal per Kelas ─────────────────────────
sub("5.7 — Visualisasi Fitur Kategorikal per Kelas")

# Bagi 13 fitur kategorikal menjadi 3 grup visualisasi
groups = [cat_features[:5], cat_features[5:9], cat_features[9:]]
for gi, group in enumerate(groups, 1):
    n_col = len(group)
    fig, axes = plt.subplots(1, n_col, figsize=(5 * n_col, 5))
    if n_col == 1:
        axes = [axes]

    for ax, col in zip(axes, group):
        ct = pd.crosstab(df[col], df[TARGET_COL])
        ct = ct.reindex(sorted(ct.index))

        x  = np.arange(len(ct))
        w  = 0.35
        b1 = ax.bar(x - w/2,
                    ct.get("layak",     pd.Series(0, index=ct.index)),
                    width=w, color=WARNA["layak"],
                    label="Layak", edgecolor="white")
        b2 = ax.bar(x + w/2,
                    ct.get("tidak layak", pd.Series(0, index=ct.index)),
                    width=w, color=WARNA["tidak"],
                    label="Tidak Layak", edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels(ct.index, fontsize=7.5, rotation=15, ha="right")
        ax.set_ylabel("Jumlah Data")
        ax.set_title(col.title(), fontweight="bold", fontsize=9.5)
        ax.legend(fontsize=8)

        # Tambahkan label angka di atas bar
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                        str(int(h)), ha="center", fontsize=7.5, fontweight="bold")

    fig.suptitle(f"Distribusi Fitur Kategorikal per Kelas (Grup {gi})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    simpan(fig, f"0{2+gi}_fitur_kategorik_grup{gi}.png")

# ── 5.8 Simpan Statistik Data ke CSV ─────────────────────────────────────────
sub("5.8 — Simpan Statistik Data ke CSV")

# Statistik numerik per kelas
num_stats = []
for col in num_features:
    for kelas, dframe in [("Semua", df), ("Layak", df_layak), ("Tidak Layak", df_tidak)]:
        num_stats.append({
            "fitur": col, "kelas": kelas,
            "n":      len(dframe),
            "mean":   round(dframe[col].mean(), 2),
            "median": round(dframe[col].median(), 2),
            "std":    round(dframe[col].std(), 2),
            "min":    dframe[col].min(),
            "max":    dframe[col].max(),
        })
pd.DataFrame(num_stats).to_csv(
    os.path.join(OUTPUT_DIR, "statistik_numerik.csv"), index=False)

# Distribusi target
dist_target = pd.DataFrame({
    "kelas":      ["Layak (1)", "Tidak Layak (0)", "Total"],
    "jumlah":     [n_layak, n_tidak, n_total],
    "persentase": [round(n_layak/n_total*100, 1),
                   round(n_tidak/n_total*100, 1), 100.0],
})
dist_target.to_csv(
    os.path.join(OUTPUT_DIR, "distribusi_target.csv"), index=False)

print(f"  [CSV] statistik_numerik.csv")
print(f"  [CSV] distribusi_target.csv")

# Hapus kolom bantu
df.drop(columns=["target_num"], inplace=True)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — PERSIAPAN FITUR & PEMBAGIAN DATA
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 6 — PERSIAPAN FITUR & PEMBAGIAN DATA")

# ── 6.1 Encode Target ────────────────────────────────────────────────────────
sub("6.1 — Encode Target")
df["target"] = df[TARGET_COL].map(LABEL_MAP)
print(f"\n  Encoding: {LABEL_MAP}")
print(f"  Distribusi setelah encode:")
print(f"    target=1 (layak)       : {(df['target']==1).sum()}")
print(f"    target=0 (tidak layak) : {(df['target']==0).sum()}")

# ── 6.2 Identifikasi Fitur ────────────────────────────────────────────────────
sub("6.2 — Identifikasi Fitur Aktif")
X = df[feature_cols].copy()
y = df["target"].copy()

print(f"\n  Total fitur aktif    : {len(feature_cols)}")
print(f"\n  Fitur Kategorikal ({len(cat_features)}):")
for i, c in enumerate(cat_features, 1):
    n_unik = df[c].nunique()
    print(f"    {i:>2}. {c:<40} ({n_unik} nilai unik)")

print(f"\n  Fitur Numerik ({len(num_features)}):")
for i, c in enumerate(num_features, 1):
    print(f"    {i:>2}. {c:<40} [{df[c].min()} – {df[c].max()}]")

# ── 6.3 Stratified Train-Test Split (80:20) ──────────────────────────────────
sub("6.3 — Stratified Train-Test Split (80:20)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"\n  Metode    : Stratified split (proporsi kelas dijaga)")
print(f"  Rasio     : 80% train / 20% test")
print(f"  RS        : {RANDOM_STATE}")
print(f"\n  Total     : {len(df)} data")
print(f"  Train set : {len(X_train)} data")
print(f"  Test set  : {len(X_test)} data (hold-out, tidak disentuh saat training)")

print(f"\n  Distribusi kelas di TRAIN SET:")
print(f"    Layak (1)      : {(y_train==1).sum()} "
      f"({(y_train==1).sum()/len(y_train)*100:.1f}%)")
print(f"    Tidak Layak (0): {(y_train==0).sum()} "
      f"({(y_train==0).sum()/len(y_train)*100:.1f}%)")

print(f"\n  Distribusi kelas di TEST SET:")
print(f"    Layak (1)      : {(y_test==1).sum()} "
      f"({(y_test==1).sum()/len(y_test)*100:.1f}%)")
print(f"    Tidak Layak (0): {(y_test==0).sum()} "
      f"({(y_test==0).sum()/len(y_test)*100:.1f}%)")

# ── 6.4 Split Validasi Internal dari Train ────────────────────────────────────
sub("6.4 — Split Validasi Internal (dari Train Set)")

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_train
)
print(f"\n  Train internal : {len(X_tr)} data (untuk melatih bobot model)")
print(f"  Validasi       : {len(X_val)} data (untuk early stopping)")
print(f"\n  Distribusi kelas di VALIDASI INTERNAL:")
print(f"    Layak (1)      : {(y_val==1).sum()} "
      f"({(y_val==1).sum()/len(y_val)*100:.1f}%)")
print(f"    Tidak Layak (0): {(y_val==0).sum()} "
      f"({(y_val==0).sum()/len(y_val)*100:.1f}%)")

# ── Visualisasi Split ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
splits_info = [
    ("Seluruh Data",     y,       n_total),
    ("Train Set",        y_train, len(y_train)),
    ("Validasi Internal",y_val,   len(y_val)),
    ("Test Set",         y_test,  len(y_test)),
]
for ax, (judul, y_split, n_split) in zip(axes, splits_info):
    vc = y_split.value_counts().rename({1: "Layak", 0: "Tidak\nLayak"})
    bar_c = [WARNA["layak"] if k == "Layak" else WARNA["tidak"] for k in vc.index]
    bars  = ax.bar(vc.index, vc.values, color=bar_c, edgecolor="white", width=0.5)
    ax.set_title(f"{judul}\n(n={n_split})", fontweight="bold")
    ax.set_ylabel("Jumlah")
    ax.set_ylim(0, vc.max() * 1.30)
    for bar, v in zip(bars, vc.values):
        ax.text(bar.get_x() + bar.get_width()/2, v + n_split * 0.02,
                f"{v}\n({v/n_split*100:.0f}%)",
                ha="center", fontsize=8.5, fontweight="bold")

fig.suptitle("Distribusi Kelas Setelah Stratified Split",
             fontsize=12, fontweight="bold")
fig.tight_layout()
simpan(fig, "06_distribusi_split.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — PEMBUATAN CATBOOST POOL
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 7 — PEMBUATAN CATBOOST POOL")

print(f"""
  CatBoost Pool adalah struktur data khusus CatBoost yang mengemas
  fitur, label, dan informasi fitur kategorikal bersama-sama.
  CatBoost menangani encoding kategorikal secara internal (Ordered Target
  Statistics) tanpa perlu manual label encoding terlebih dahulu.
""")

pool_train = Pool(X_tr,    y_tr,    cat_features=cat_features)
pool_val   = Pool(X_val,   y_val,   cat_features=cat_features)
pool_test  = Pool(X_test,  y_test,  cat_features=cat_features)

print(f"  ✔  pool_train  : {len(X_tr)} baris × {len(feature_cols)} fitur")
print(f"  ✔  pool_val    : {len(X_val)} baris × {len(feature_cols)} fitur")
print(f"  ✔  pool_test   : {len(X_test)} baris × {len(feature_cols)} fitur")
print(f"\n  Fitur kategorikal yang dikodekan oleh CatBoost ({len(cat_features)}):")
print(f"    {cat_features}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — KONFIGURASI & TRAINING MODEL CATBOOST
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 8 — KONFIGURASI & TRAINING MODEL CATBOOST")

# ── 8.1 Konfigurasi Parameter ─────────────────────────────────────────────────
sub("8.1 — Konfigurasi Parameter Model")

print(f"\n  Parameter CatBoostClassifier yang digunakan:")
print(f"  {'─'*52}")
param_desc = {
    "iterations":            "Jumlah pohon boosting maksimum",
    "learning_rate":         "Ukuran langkah update tiap iterasi",
    "depth":                 "Kedalaman maksimum tiap pohon keputusan",
    "auto_class_weights":    "Penanganan imbalance kelas otomatis",
    "eval_metric":           "Metrik evaluasi pada validation set",
    "early_stopping_rounds": "Berhenti jika tidak ada perbaikan N iterasi",
    "random_seed":           "Seed untuk reproduktibilitas",
    "verbose":               "Tampilkan log tiap N iterasi",
}
for param, val in CB_PARAMS.items():
    desc = param_desc.get(param, "")
    print(f"  {param:<28} : {str(val):<12}  # {desc}")

print(f"\n  Alasan pemilihan parameter:")
print(f"    depth=5          : Dikurangi dari 6 untuk mencegah overfitting")
print(f"    Balanced weights : Kompensasi kelas minoritas (tidak layak=81)")
print(f"    early_stopping   : Mencegah model overfit saat iterasi berlebih")
print(f"    eval_metric F1   : F1 kelas minoritas sebagai penjaga kualitas")

# ── 8.2 Training ─────────────────────────────────────────────────────────────
sub("8.2 — Training Model")
print(f"\n  Mulai training... (log tiap 50 iterasi)\n")
print(f"  {'─'*52}")

waktu_mulai = time.time()

model = CatBoostClassifier(**CB_PARAMS)
model.fit(
    pool_train,
    eval_set=pool_val,
    plot=False,
)

waktu_selesai = time.time()
durasi = waktu_selesai - waktu_mulai

# ── 8.3 Informasi Hasil Training ─────────────────────────────────────────────
sub("8.3 — Informasi Hasil Training")

best_iter   = model.get_best_iteration()
best_val_f1 = model.get_best_score()["validation"]["F1"]
evals       = model.get_evals_result()

print(f"""
  ┌──────────────────────────────────────────────────────────┐
  │              HASIL TRAINING CATBOOST                     │
  ├──────────────────────────┬───────────────────────────────┤
  │  Iterasi yang dijalankan │  {model.tree_count_:<31}│
  │  Best iteration          │  {best_iter:<31}│
  │  Best val F1-score       │  {best_val_f1:.4f}                         │
  │  Durasi training         │  {durasi:.1f} detik                       │
  │  Pohon keputusan aktif   │  {model.tree_count_:<31}│
  └──────────────────────────┴───────────────────────────────┘
""")

# ── 8.4 Visualisasi Kurva Training ───────────────────────────────────────────
sub("8.4 — Visualisasi Kurva Training (F1 vs Iterasi)")

try:
    val_f1_history = evals.get("validation", {}).get("F1", [])
    tr_f1_history  = evals.get("learn",      {}).get("F1", [])

    if val_f1_history:
        fig, ax = plt.subplots(figsize=(12, 5))
        iters = range(1, len(val_f1_history) + 1)

        if tr_f1_history:
            ax.plot(iters, tr_f1_history, color=WARNA["primer"],
                    linewidth=2, alpha=0.8, label="F1 Train")
        ax.plot(iters, val_f1_history, color=WARNA["layak"],
                linewidth=2, label="F1 Validasi")

        # Tandai best iteration
        ax.axvline(best_iter + 1, color=WARNA["tidak"],
                   linestyle="--", linewidth=1.5,
                   label=f"Best Iter = {best_iter + 1}")
        ax.scatter(best_iter + 1, best_val_f1,
                   color=WARNA["tidak"], zorder=5, s=80)
        ax.annotate(f"Best F1 = {best_val_f1:.4f}",
                    (best_iter + 1, best_val_f1),
                    xytext=(best_iter + 10, best_val_f1 - 0.05),
                    fontsize=9, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="gray"))

        ax.set_xlabel("Iterasi (Jumlah Pohon)")
        ax.set_ylabel("F1-Score")
        ax.set_title("Kurva Training CatBoost — F1-Score per Iterasi\n"
                     "(Proses Konvergensi Model)", fontweight="bold")
        ax.legend(fontsize=9)
        ax.set_ylim(max(0, min(val_f1_history) - 0.1), 1.05)
        fig.tight_layout()
        simpan(fig, "07_kurva_training.png")
    else:
        print("  [INFO] History training tidak tersedia untuk divisualisasikan.")
except Exception as e:
    print(f"  [INFO] Visualisasi kurva training dilewati: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — SIMPAN MODEL & METADATA PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
sep("BAGIAN 9 — SIMPAN MODEL & METADATA PIPELINE")

# ── 9.1 Simpan Model CatBoost ────────────────────────────────────────────────
# Model disimpan dalam dua lokasi:
# 1) outputs/training/catboost_model.cbm  -> arsip hasil training
# 2) models/catboost_final.cbm            -> model final untuk app.py / Streamlit
model_path = os.path.join(OUTPUT_DIR, "catboost_model.cbm")
final_model_path = os.path.join(MODEL_DIR, "catboost_final.cbm")

model.save_model(model_path)
model.save_model(final_model_path)

print(f"\n  [MODEL] Arsip training disimpan -> {model_path}")
print(f"  [MODEL] Model final (.cbm) disimpan -> {final_model_path}")

# ── 9.2 Simpan Metadata Pipeline ─────────────────────────────────────────────
meta = {
    "feature_cols":   feature_cols,
    "cat_features":   cat_features,
    "num_features":   num_features,
    "label_map":      LABEL_MAP,
    "label_inv":      LABEL_INV,
    "target_col":     TARGET_COL,
    "random_state":   RANDOM_STATE,
    "test_size":      TEST_SIZE,
    "cb_params":      CB_PARAMS,
    "n_total":        n_total,
    "n_layak":        n_layak,
    "n_tidak":        n_tidak,
    "best_iteration": best_iter,
    "best_val_f1":    round(best_val_f1, 4),
    "training_time_sec": round(durasi, 2),
    # Data split untuk digunakan di evaluasi_validasi_model.py
    "X_test":  X_test,
    "y_test":  y_test,
    "X_train": X_train,
    "y_train": y_train,
}
meta_path = os.path.join(OUTPUT_DIR, "pipeline_meta.pkl")
final_meta_path = os.path.join(MODEL_DIR, "model_metadata.pkl")

joblib.dump(meta, meta_path)
joblib.dump(meta, final_meta_path)

print(f"  [META] Arsip metadata disimpan -> {meta_path}")
print(f"  [META] Metadata final untuk app.py disimpan -> {final_meta_path}")
print(f"         (digunakan oleh evaluasi_validasi_model.py,")
print(f"          pengujian_robustness_model.py, dan app.py)")

# ── 9.3 Simpan Split Data ke CSV ─────────────────────────────────────────────
split_info = pd.DataFrame({
    "split":    ["Total", "Train", "Validasi Internal", "Test"],
    "n_data":   [n_total, len(X_train), len(X_val), len(X_test)],
    "n_layak":  [(y==1).sum(), (y_train==1).sum(), (y_val==1).sum(), (y_test==1).sum()],
    "n_tidak":  [(y==0).sum(), (y_train==0).sum(), (y_val==0).sum(), (y_test==0).sum()],
    "pct_layak":[f"{(y==1).sum()/n_total*100:.1f}%",
                 f"{(y_train==1).sum()/len(y_train)*100:.1f}%",
                 f"{(y_val==1).sum()/len(y_val)*100:.1f}%",
                 f"{(y_test==1).sum()/len(y_test)*100:.1f}%"],
})
split_info.to_csv(os.path.join(OUTPUT_DIR, "info_split_data.csv"), index=False)
print(f"  [CSV] info_split_data.csv")


# ══════════════════════════════════════════════════════════════════════════════
# RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════
sep("RINGKASAN AKHIR — training.py")

print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │               RINGKASAN PROSES TRAINING                      │
  ├──────────────────────────────────────────────────────────────┤
  │  Dataset         : {FILE_PATH:<42}│
  │  Total data      : {n_total:<42}│
  │  Kelas Layak (1) : {n_layak} data ({n_layak/n_total*100:.1f}%)                      │
  │  Kelas TdkLayak  : {n_tidak} data ({n_tidak/n_total*100:.1f}%)                        │
  │  Fitur bersih    : {len(feature_cols):<42}│
  ├──────────────────────────────────────────────────────────────┤
  │  Kolom dihapus   : {len(KONSTAN_COLS)} konstan + {len(LEAKAGE_COLS)} leakage = {len(KONSTAN_COLS)+len(LEAKAGE_COLS)} total        │
  │  Train set       : {len(X_train):<42}│
  │  Test set        : {len(X_test):<42}│
  ├──────────────────────────────────────────────────────────────┤
  │  Best iteration  : {best_iter:<42}│
  │  Best val F1     : {best_val_f1:.4f}                                    │
  │  Durasi training : {durasi:.1f} detik                                  │
  ├──────────────────────────────────────────────────────────────┤
  │  Model arsip     : outputs/training/catboost_model.cbm       │
  │  Model final     : models/catboost_final.cbm                 │
  │  Metadata final  : models/model_metadata.pkl                 │
  ├──────────────────────────────────────────────────────────────┤
  │  Langkah selanjutnya:                                        │
  │  1. python evaluasi_validasi_model.py   (evaluasi performa)  │
  │  2. python pengujian_robustness_model.py (uji robustness)    │
  └──────────────────────────────────────────────────────────────┘
""")