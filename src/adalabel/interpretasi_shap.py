"""
interpretasi_shap.py
====================

Interpretasi SHAP untuk model final CatBoost — Sistem Rekomendasi Kelayakan SKTM
================================================================================

Versi terbaru sesuai pipeline final:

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
        hanya 4 skor komposit.
        tidak ada 18 fitur mentah langsung.
        tidak ada 16+4.
        tidak ada skor total.
        tidak ada double reading.

Urutan fitur WAJIB mengikuti training.py final:
    1. skor_kondisi_hunian
    2. skor_kemampuan_dasar
    3. skor_aset_kendaraan
    4. skor_pendidikan_pekerjaan

Pembagian skor final mengikuti training terbaru:
    skor_kondisi_hunian:
        tempat tinggal, atap, dinding, dinding keseluruhan, lantai,
        konsumsi listrik

    skor_kemampuan_dasar:
        frekuensi makan per hari, mampu beli makan yang bergizi,
        mampu berobat, bahan bakar memasak sehari hari,
        mampu beli baju 2x setahun

    skor_aset_kendaraan:
        punya mobil, punya motor, jumlah kenderaan, kegunaan kenderaan

    skor_pendidikan_pekerjaan:
        pekerjaan, pendidikan tertinggi, mampu menyekolahkan anak

PENTING:
    SHAP asli hanya dihitung pada 4 skor karena model memang hanya membaca 4 skor.
    Detail variabel mentah di bawah skor adalah "drill-down pembentuk skor",
    bukan SHAP independen dari variabel mentah.

    Contoh:
        skor_kondisi_hunian memiliki SHAP +1.23.
        Di bawahnya ditampilkan:
            tempat tinggal = menumpang, skor komponen 1.00
            atap = seng kualitas rendah, skor komponen 1.00
            dinding = tembok kualitas baik, skor komponen 0.00
            dst.

    Jadi pembaca bisa melihat:
        SHAP skor → komponen pembentuk skor → nilai asli variabel → kalimat interpretasi.

Cakupan output:
    BAGIAN 1  — Load model, metadata, dataset
    BAGIAN 2  — Cleaning dan rekonstruksi 18 variabel → 4 skor
    BAGIAN 3  — Validasi pipeline SHAP
    BAGIAN 4  — SHAP native CatBoost
    BAGIAN 5  — SHAP global explanation
    BAGIAN 6  — Drill-down komponen skor global
    BAGIAN 7  — SHAP dependence plot untuk 4 skor
    BAGIAN 8  — SHAP local explanation
    BAGIAN 9  — Drill-down lokal: skor → variabel pembentuk skor
    BAGIAN 10 — JSON payload untuk web dropdown/accordion
    BAGIAN 11 — Ringkasan TXT

Jalankan:
    python interpretasi_shap.py

Output:
    outputs/shap/
"""
# ════════════════════════════════════════════════════════════════════════════
# LABEL CTRL_F_INDEX — INDEKS CEPAT UNTUK CTRL+F SAAT TES CODING
# Cari label berikut untuk menjelaskan alur script interpretasi SHAP:
# KONFIG_PATH, KONFIG_DATASET, MAPPING_SKOR, LOAD_DATA, SPLIT_TEST,
# PREDIKSI_MODEL, HITUNG_SHAP, SHAP_GLOBAL, DRILLDOWN_GLOBAL,
# DEPENDENCE_PLOT, SHAP_LOKAL, DRILLDOWN_LOKAL, ADDITIVITY_CHECK,
# PAYLOAD_WEB, RINGKASAN_TXT, MAIN_FLOW.
# Semua label ini hanya komentar penjelas. Logika program tidak diubah.
# ════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 0 — IMPORT DAN KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Path project
# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_PATH — Menentukan folder script dan base project
# Bagian ini mencari lokasi file Python berjalan, lalu menentukan BASE_DIR.
# BASE_DIR dipakai sebagai akar pencarian model, metadata, dataset, dan output SHAP.
# ════════════════════════════════════════════════════════════════════════════
SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name.lower() == "src":
    BASE_DIR = SCRIPT_DIR.parent
else:
    BASE_DIR = SCRIPT_DIR

# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_OUTPUT — Menentukan folder output SHAP
# Semua CSV, PNG, JSON, dan TXT hasil interpretasi SHAP disimpan di folder ini.
# ════════════════════════════════════════════════════════════════════════════
OUTPUT_DIR = BASE_DIR / "outputs" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_MODEL — Daftar lokasi kandidat model CatBoost
# Script mencoba beberapa lokasi file .cbm agar tetap jalan meskipun struktur folder berbeda.
# ════════════════════════════════════════════════════════════════════════════
MODEL_PATH_CANDIDATES = [
    BASE_DIR / "models" / "catboost_final.cbm",
    BASE_DIR / "catboost_final.cbm",
    BASE_DIR / "outputs" / "training" / "catboost_model_4skor.cbm",
    BASE_DIR / "outputs" / "training" / "catboost_model.cbm",
    Path.cwd() / "models" / "catboost_final.cbm",
    Path.cwd() / "catboost_final.cbm",
]

# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_METADATA — Daftar lokasi kandidat metadata training
# Metadata dipakai terutama untuk membaca threshold final hasil training.
# ════════════════════════════════════════════════════════════════════════════
METADATA_PATH_CANDIDATES = [
    BASE_DIR / "models" / "model_metadata.pkl",
    BASE_DIR / "outputs" / "training" / "pipeline_meta.pkl",
    BASE_DIR / "model_metadata.pkl",
    Path.cwd() / "models" / "model_metadata.pkl",
    Path.cwd() / "model_metadata.pkl",
]

# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_DATASET — Daftar lokasi kandidat dataset Excel
# Dataset dibaca ulang untuk merekonstruksi 18 variabel bersih menjadi 4 skor komposit.
# ════════════════════════════════════════════════════════════════════════════
DATASET_PATH_CANDIDATES = [
    BASE_DIR / "data" / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    BASE_DIR / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    Path.cwd() / "data" / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    Path.cwd() / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
]


# ─────────────────────────────────────────────────────────────────────────────
# Konstanta dataset final
# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_TARGET — Konfigurasi target klasifikasi
# Target diubah menjadi label numerik: Layak=1 dan Tidak Layak=0.
# ════════════════════════════════════════════════════════════════════════════
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}
LABEL_NAMES = ["Tidak Layak (0)", "Layak (1)"]

# ════════════════════════════════════════════════════════════════════════════
# LABEL FITUR_AWAL_21 — Daftar 21 variabel awal sebelum cleaning
# Ini adalah struktur awal dataset sebelum kolom leakage/konstan dihapus.
# ════════════════════════════════════════════════════════════════════════════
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

# ════════════════════════════════════════════════════════════════════════════
# LABEL FITUR_DIHAPUS_LEAKAGE — Kolom yang dihapus karena risiko leakage
# Gaji tidak masuk model karena terlalu dekat dengan target sosial-ekonomi.
# ════════════════════════════════════════════════════════════════════════════
REMOVED_LEAKAGE_COLS = ["gaji"]
# ════════════════════════════════════════════════════════════════════════════
# LABEL FITUR_DIHAPUS_KONSTAN — Kolom konstan/tidak informatif yang dihapus
# Kolom ini tidak membantu pembelajaran model karena variasinya tidak cukup.
# ════════════════════════════════════════════════════════════════════════════
REMOVED_CONSTANT_COLS = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

# ════════════════════════════════════════════════════════════════════════════
# LABEL FITUR_BERSIH_18 — Daftar 18 variabel bersih setelah cleaning
# Variabel ini tidak langsung masuk CatBoost, tetapi diringkas menjadi 4 skor komposit.
# ════════════════════════════════════════════════════════════════════════════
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
# ════════════════════════════════════════════════════════════════════════════
# LABEL FITUR_MODEL_4_SKOR — Empat fitur final yang benar-benar dibaca model
# CatBoost hanya menerima 4 skor komposit, bukan 18 variabel mentah dan bukan skor total.
# ════════════════════════════════════════════════════════════════════════════
SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

# ════════════════════════════════════════════════════════════════════════════
# LABEL CEGAH_SKOR_TOTAL — Daftar fitur terlarang agar tidak terjadi double reading
# Script akan error jika menemukan skor total karena model final hanya memakai 4 skor.
# ════════════════════════════════════════════════════════════════════════════
FORBIDDEN_SCORE_FEATURES = [
    "skor_kerentanan_total",
    "skor_total",
    "skor_kerentanan",
]

# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_SPLIT_SAMPLE — Konfigurasi split data dan jumlah sampel SHAP
# RANDOM_STATE menjaga pembagian data tetap konsisten, N_SAMPLE_SHAP membatasi jumlah data untuk SHAP global.
# ════════════════════════════════════════════════════════════════════════════
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SAMPLE_SHAP = 100
MAX_DISPLAY = 10
TARGET_METRIK = 0.85


# ─────────────────────────────────────────────────────────────────────────────
# Warna plot
# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
# LABEL KONFIG_VISUAL — Palet warna visualisasi
# Warna dipakai pada grafik SHAP global, dependence plot, waterfall, dan drill-down.
# ════════════════════════════════════════════════════════════════════════════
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
    "grid.alpha": 0.25,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ══════════════════════════════════════════════════════════════════════════════
# UTILITAS UMUM
# ══════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_SEP — Mencetak garis judul bagian di terminal
# Dipakai agar output console rapi saat script berjalan.
# ════════════════════════════════════════════════════════════════════════════
def sep(teks: str, lebar: int = 92) -> None:
    print("\n" + "═" * lebar)
    print(f"  {teks}")
    print("═" * lebar)


# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_SUB — Mencetak subjudul proses di terminal
# Dipakai untuk memisahkan proses kecil dalam satu bagian besar.
# ════════════════════════════════════════════════════════════════════════════
def sub(teks: str, lebar: int = 84) -> None:
    print("\n" + "─" * lebar)
    print(f"  {teks}")
    print("─" * lebar)


# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_CARI_FILE — Mencari file dari beberapa kandidat path
# Fungsi ini dipakai untuk menemukan model, metadata, dan dataset tanpa hardcode satu lokasi saja.
# ════════════════════════════════════════════════════════════════════════════
def cari_file(candidates, nama):
    for path in candidates:
        path = Path(path)
        if path.exists():
            return path

    daftar = "\n".join([f"    - {p}" for p in candidates])
    raise FileNotFoundError(f"{nama} tidak ditemukan. Lokasi yang dicari:\n{daftar}")


# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_SIMPAN_FIG — Menyimpan gambar/plot ke folder output SHAP
# Semua grafik PNG hasil interpretasi SHAP lewat fungsi ini.
# ════════════════════════════════════════════════════════════════════════════
def simpan_fig(fig, nama_file: str) -> str:
    path = OUTPUT_DIR / nama_file
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return str(path)


# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_SIMPAN_DF — Menyimpan DataFrame ke CSV
# Semua tabel hasil SHAP, audit, dan drill-down banyak disimpan lewat fungsi ini.
# ════════════════════════════════════════════════════════════════════════════
def simpan_df(df: pd.DataFrame, nama_file: str) -> str:
    path = OUTPUT_DIR / nama_file
    df.to_csv(path, index=False)
    print(f"  [CSV]  {path}")
    return str(path)


# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_NORMALISASI — Membersihkan teks kategori
# Mengubah teks menjadi lowercase dan menghapus spasi depan/belakang agar mapping konsisten.
# ════════════════════════════════════════════════════════════════════════════
def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_SIGMOID — Mengubah raw score SHAP menjadi probabilitas
# Dipakai pada validasi additivity untuk membandingkan probabilitas model dan probabilitas dari SHAP.
# ════════════════════════════════════════════════════════════════════════════
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ════════════════════════════════════════════════════════════════════════════
# LABEL VALIDASI_NO_SKOR_TOTAL — Validasi agar skor total tidak ikut masuk pipeline
# Melindungi model dari double reading. Fitur final harus hanya 4 skor komposit.
# ════════════════════════════════════════════════════════════════════════════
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


# ════════════════════════════════════════════════════════════════════════════
# LABEL VALIDASI_URUTAN_FITUR — Memastikan urutan fitur sama dengan training final
# Sangat penting karena SHAP sensitif terhadap urutan kolom. Salah urutan berarti interpretasi bisa tertukar.
# ════════════════════════════════════════════════════════════════════════════
def pastikan_feature_model_final(feature_cols: List[str]) -> None:
    if list(feature_cols) != list(SCORE_FEATURES):
        raise RuntimeError(
            "\nUrutan fitur model tidak sama dengan training final.\n"
            f"Harusnya : {SCORE_FEATURES}\n"
            f"Ditemukan: {feature_cols}\n"
            "Ini berbahaya karena label SHAP bisa tertukar. Ya, kita tidak mau episode itu lagi."
        )


# ════════════════════════════════════════════════════════════════════════════
# LABEL UTIL_NAMA_FITUR_MODEL — Membaca nama fitur dari model CatBoost
# Dipakai untuk mengecek apakah model .cbm cocok dengan SCORE_FEATURES final.
# ════════════════════════════════════════════════════════════════════════════
def get_model_feature_names(model):
    try:
        names = list(model.feature_names_)
        if names and all(str(n).strip() != "" for n in names):
            return names
    except Exception:
        pass

    try:
        names = list(model.get_feature_names())
        if names and all(str(n).strip() != "" for n in names):
            return names
    except Exception:
        pass

    return None


# ════════════════════════════════════════════════════════════════════════════
# LABEL LOAD_METADATA — Membaca metadata training secara aman
# Jika metadata gagal dibaca, script tetap bisa berjalan dengan fallback tertentu.
# ════════════════════════════════════════════════════════════════════════════
def load_metadata_aman(metadata_path):
    if metadata_path is None:
        return None

    try:
        meta = joblib.load(metadata_path)
        print(f"  [OK] Metadata berhasil dibaca -> {metadata_path}")
        return meta
    except Exception as e:
        print(f"  [WARNING] Metadata gagal dibaca: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — MAPPING 18 VARIABEL KE 4 SKOR
# ══════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAPPING_SKOR — Penampung nilai kategori yang tidak dikenal
# Jika ada nilai dataset yang tidak masuk mapping, nilainya dicatat agar bisa diaudit.
# ════════════════════════════════════════════════════════════════════════════
UNKNOWN_SCORE_VALUES = []


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAPPING_CAT_SCORE — Mengubah nilai kategori menjadi skor 0 sampai 1
# 0 berarti lebih mampu/baik, 1 berarti lebih rentan/buruk. Nilai tidak dikenal dicatat ke audit.
# ════════════════════════════════════════════════════════════════════════════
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


# ════════════════════════════════════════════════════════════════════════════
# LABEL INTERPRETASI_KOMPONEN — Memberi kalimat makna pada skor komponen
# Dipakai untuk menjelaskan apakah suatu komponen menambah kerentanan rendah, sedang, atau tinggi.
# ════════════════════════════════════════════════════════════════════════════
def interpret_component_score(score_01: float) -> str:
    if score_01 >= 0.75:
        return "menunjukkan kerentanan tinggi"
    if score_01 >= 0.50:
        return "menunjukkan kerentanan sedang"
    if score_01 > 0:
        return "menunjukkan kerentanan rendah"
    return "tidak meningkatkan kerentanan"


# ════════════════════════════════════════════════════════════════════════════
# LABEL KALIMAT_KOMPONEN — Membuat narasi komponen skor
# Menyusun kalimat seperti: nilai komponen, input asli, dan pengaruhnya pada skor komposit.
# ════════════════════════════════════════════════════════════════════════════
def kalimat_komponen(component: str, input_value: Any, component_score: float, score_feature: str) -> str:
    nilai = "kosong" if pd.isna(input_value) else str(input_value)
    dampak = interpret_component_score(component_score)
    return (
        f"{component_score:.2f} → {component} = {nilai}; "
        f"komponen ini {dampak} pada {score_feature}."
    )


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_HUNIAN_TEMPAT — Mapping tempat tinggal ke skor kerentanan
# Milik sendiri rendah, menyewa sedang, menumpang tinggi.
# ════════════════════════════════════════════════════════════════════════════
def map_tempat_tinggal(v: Any) -> float:
    return cat_score(v, {
        "milik sendiri": 0.0,
        "menyewa": 0.5,
        "menumpang": 1.0,
    }, "tempat tinggal")


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_HUNIAN_ATAP — Mapping jenis/kualitas atap
# Atap kualitas rendah menaikkan skor kerentanan hunian.
# ════════════════════════════════════════════════════════════════════════════
def map_atap(v: Any) -> float:
    return cat_score(v, {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
    }, "atap")


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_HUNIAN_DINDING — Mapping jenis/kualitas dinding
# Kayu atau tembok kualitas rendah memberi skor lebih rentan.
# ════════════════════════════════════════════════════════════════════════════
def map_dinding(v: Any) -> float:
    return cat_score(v, {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
    }, "dinding")


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_HUNIAN_DINDING_ALL — Mapping kondisi keseluruhan dinding
# Beton dianggap lebih baik, plester lebih rentan sesuai mapping penelitian.
# ════════════════════════════════════════════════════════════════════════════
def map_dinding_keseluruhan(v: Any) -> float:
    return cat_score(v, {
        "beton": 0.0,
        "plester": 1.0,
    }, "dinding keseluruhan")


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_HUNIAN_LANTAI — Mapping jenis lantai
# Semen lebih rentan daripada keramik.
# ════════════════════════════════════════════════════════════════════════════
def map_lantai(v: Any) -> float:
    return cat_score(v, {
        "keramik": 0.0,
        "semen": 1.0,
    }, "lantai")


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_KEMAMPUAN_BAHAN_BAKAR — Mapping bahan bakar memasak
# Kayu bakar dianggap lebih rentan, gas 3 kg sedang.
# ════════════════════════════════════════════════════════════════════════════
def map_bahan_bakar(v: Any) -> float:
    return cat_score(v, {
        "gas 3 kg": 0.5,
        "kayu bakar": 1.0,
    }, "bahan bakar memasak sehari hari", default=0.5)


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_HUNIAN_LISTRIK — Mapping konsumsi listrik
# Daya listrik rendah menaikkan skor kerentanan hunian.
# ════════════════════════════════════════════════════════════════════════════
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


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_BOOLEAN_KEMAMPUAN — Mapping jawaban iya/tidak untuk kemampuan
# Iya berarti mampu sehingga skor 0, tidak berarti rentan sehingga skor 1.
# ════════════════════════════════════════════════════════════════════════════
def map_tidak_mampu(v: Any, feature: str) -> float:
    return cat_score(v, {
        "iya": 0.0,
        "tidak": 1.0,
    }, feature)


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_KEMAMPUAN_MAKAN — Mapping frekuensi makan per hari
# Makan ≤2 kali dianggap lebih rentan dibanding 3 kali atau lebih.
# ════════════════════════════════════════════════════════════════════════════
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


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_ASET_BOOLEAN — Mapping kepemilikan aset kendaraan
# Punya aset berarti lebih mampu, tidak punya aset berarti lebih rentan.
# ════════════════════════════════════════════════════════════════════════════
def map_punya_aset(v: Any, feature: str) -> float:
    return map_tidak_mampu(v, feature)


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_ASET_JUMLAH — Mapping jumlah kendaraan
# 0 kendaraan paling rentan, 1 kendaraan sedang, 2 atau lebih lebih rendah.
# ════════════════════════════════════════════════════════════════════════════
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


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_ASET_KEGUNAAN — Mapping kegunaan kendaraan
# Tidak punya kendaraan paling rentan, untuk bekerja sedang, mobilitas rendah.
# ════════════════════════════════════════════════════════════════════════════
def map_kegunaan_kenderaan(v: Any) -> float:
    return cat_score(v, {
        "tidak punya kenderaan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }, "kegunaan kenderaan")


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_PENDIDIKAN — Mapping pendidikan terakhir
# Pendidikan lebih rendah diberi skor kerentanan lebih tinggi.
# ════════════════════════════════════════════════════════════════════════════
def map_pendidikan(v: Any) -> float:
    return cat_score(v, {
        "sd": 1.0,
        "smp": 0.667,
        "sma": 0.333,
        "smk": 0.333,
        "d3": 0.0,
        "s1": 0.0,
    }, "pendidikan tertinggi")


# ════════════════════════════════════════════════════════════════════════════
# LABEL MAP_PEKERJAAN — Mapping pekerjaan ke skor kerentanan
# Pekerjaan lebih tidak stabil diberi skor lebih tinggi, pekerjaan lebih stabil diberi skor lebih rendah.
# ════════════════════════════════════════════════════════════════════════════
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


# ════════════════════════════════════════════════════════════════════════════
# LABEL STRUKTUR_4_SKOR — Struktur pengelompokan 18 variabel menjadi 4 skor
# Bagian ini adalah inti feature engineering: tiap skor punya komponen dan fungsi mapping masing-masing.
# ════════════════════════════════════════════════════════════════════════════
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

# ════════════════════════════════════════════════════════════════════════════
# LABEL DESKRIPSI_SKOR — Deskripsi makna setiap skor komposit
# Deskripsi ini muncul di output SHAP dan membantu menjelaskan arti skor pada laporan.
# ════════════════════════════════════════════════════════════════════════════
SCORE_DESCRIPTIONS = {
    "skor_kondisi_hunian": "mengukur kualitas fisik rumah dan fasilitas dasar hunian, termasuk konsumsi listrik",
    "skor_kemampuan_dasar": "mengukur pemenuhan kebutuhan dasar: pangan, kesehatan, bahan bakar memasak, dan sandang",
    "skor_aset_kendaraan": "mengukur kepemilikan aset mobilitas/kendaraan",
    "skor_pendidikan_pekerjaan": "mengukur kapasitas pendidikan keluarga dan stabilitas pekerjaan",
}


# ════════════════════════════════════════════════════════════════════════════
# LABEL BUAT_4_SKOR — Membentuk 4 skor komposit dari 18 variabel bersih
# Setiap komponen diberi bobot sama, lalu dirata-ratakan dan dikali 100. Ini inti feature engineering SHAP.
# ════════════════════════════════════════════════════════════════════════════
def buat_4_skor(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Membentuk 4 skor dari 18 variabel.
    Setiap komponen dalam satu skor diberi bobot sama:
        skor = mean(component_score_0_1) × 100

    Output detail_score_df dipakai untuk drill-down:
        skor → variabel pembentuk → nilai asli → skor komponen → kalimat.
    """
    df = df_input.copy()
    detail_rows = []
    mapping_rows = []

    for score_name, components in SCORE_COMPONENTS.items():
        n_components = len(components)
        bobot = 1 / n_components

        for comp_name, _ in components:
            mapping_rows.append({
                "score_feature": score_name,
                "score_description": SCORE_DESCRIPTIONS.get(score_name, "-"),
                "component": comp_name,
                "component_weight": bobot,
                "n_components": n_components,
                "direction": "0 = lebih mampu/lebih baik, 1 = lebih rentan/lebih buruk",
            })

        score_values = []

        for row_pos, (idx, row) in enumerate(df.iterrows()):
            component_scores = []
            component_temp = []

            for comp_name, func in components:
                input_value = row.get(comp_name)
                comp_score = float(func(input_value))
                component_scores.append(comp_score)
                component_temp.append((comp_name, input_value, comp_score))

            score_value = round(float(np.mean(component_scores)) * 100, 4)
            score_values.append(score_value)

            for comp_name, input_value, comp_score in component_temp:
                weighted = comp_score * bobot
                detail_rows.append({
                    "row_index": idx,
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "score_description": SCORE_DESCRIPTIONS.get(score_name, "-"),
                    "score_value_0_100": score_value,
                    "component": comp_name,
                    "input_value": input_value,
                    "component_score_0_1": comp_score,
                    "component_weight": bobot,
                    "weighted_component_score_0_1": weighted,
                    "weighted_component_score_0_100": weighted * 100,
                    "n_components": n_components,
                    "component_sentence": kalimat_komponen(comp_name, input_value, comp_score, score_name),
                })

        df[score_name] = score_values

    pastikan_tanpa_skor_total(df, SCORE_FEATURES)
    return df, pd.DataFrame(detail_rows), pd.DataFrame(mapping_rows)


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATASET, MODEL, METADATA
# ══════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# LABEL LOAD_DATA — Load dataset, cleaning, audit, dan rekonstruksi 4 skor
# Membaca Excel, hapus duplikat, hapus gaji/kolom konstan, validasi grouping, lalu menyimpan audit ke CSV.
# ════════════════════════════════════════════════════════════════════════════
def load_clean_score_dataset(dataset_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 2 — CLEANING DATA DAN REKONSTRUKSI 18 VARIABEL → 4 SKOR")

    df_raw = pd.read_excel(dataset_path)
    n_awal = len(df_raw)

    wajib = RAW_21_FEATURES + [TARGET_COL]
    missing = [c for c in wajib if c not in df_raw.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))

    for col in df_raw.select_dtypes(include=["object"]).columns:
        df_raw[col] = df_raw[col].apply(normalisasi_teks)

    # Audit kategori aktual dataset.
    # Ini memastikan SHAP memakai mapping kategori yang sama dengan training terbaru.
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

    simpan_df(
        pd.DataFrame(kategori_rows),
        "S0_audit_kategori_aktual_dataset.csv",
    )

    duplicate_count = int(df_raw.duplicated().sum())
    df_raw[df_raw.duplicated()].to_csv(OUTPUT_DIR / "S0_data_duplikat_dihapus.csv", index=False)

    if duplicate_count > 0:
        df_raw = df_raw.drop_duplicates().reset_index(drop=True)

    df_clean = df_raw.drop(columns=[c for c in REMOVED_LEAKAGE_COLS + REMOVED_CONSTANT_COLS if c in df_raw.columns])

    missing_18 = [c for c in RAW_18_FEATURES if c not in df_clean.columns]
    if missing_18:
        raise RuntimeError("Kolom 18 variabel bersih tidak ditemukan: " + str(missing_18))

    # Validasi grouping: semua 18 variabel harus muncul tepat sekali.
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
    simpan_df(unknown_df, "S0_unknown_values_mapping_skor.csv")
    simpan_df(mapping_score_df, "S0_mapping_komponen_4_skor.csv")
    simpan_df(detail_score_df, "S0_detail_perhitungan_4_skor_semua_data.csv")
    simpan_df(df_score[SCORE_FEATURES + [TARGET_COL]], "S0_dataset_4_skor_final.csv")

    audit = pd.DataFrame([{
        "n_rows_awal": n_awal,
        "n_rows_after_duplicate_removal": len(df_raw),
        "duplicate_count_removed": duplicate_count,
        "removed_leakage_cols": ", ".join(REMOVED_LEAKAGE_COLS),
        "removed_constant_cols": ", ".join(REMOVED_CONSTANT_COLS),
        "n_raw_features_after_cleaning": len(RAW_18_FEATURES),
        "n_score_features": len(SCORE_FEATURES),
        "score_feature_order": " | ".join(SCORE_FEATURES),
        "is_18_variable_grouping_complete": grouping_ok,
        "unknown_mapping_values": len(unknown_df),
    }])
    simpan_df(audit, "S0_pipeline_audit_shap.csv")

    print(f"  Dataset awal                 : {n_awal}")
    print(f"  Duplikasi dihapus            : {duplicate_count}")
    print(f"  Dataset setelah cleaning     : {len(df_raw)}")
    print(f"  Fitur model final            : {SCORE_FEATURES}")
    print(f"  Grouping 18 variabel lengkap : {grouping_ok}")
    print(f"  Unknown mapping values       : {len(unknown_df)}")

    return df_raw, df_clean, df_score, detail_score_df, mapping_score_df


# ════════════════════════════════════════════════════════════════════════════
# LABEL SPLIT_TEST — Membuat data train-test untuk interpretasi SHAP
# Data test dipakai untuk evaluasi dan contoh local explanation. Threshold diambil dari metadata bila tersedia.
# ════════════════════════════════════════════════════════════════════════════
def siapkan_split_test(df_score: pd.DataFrame, meta=None) -> Dict[str, Any]:
    df_work = df_score.copy()
    df_work["_row_index_source"] = df_work.index

    y = df_work[TARGET_COL].map(LABEL_MAP)
    if y.isnull().any():
        nilai_aneh = df_work.loc[y.isnull(), TARGET_COL].unique().tolist()
        raise ValueError(f"Ada nilai target yang tidak sesuai LABEL_MAP: {nilai_aneh}")

    X = df_work[SCORE_FEATURES].copy()
    row_ids = df_work["_row_index_source"].copy()

    # Metadata hanya dipakai untuk threshold, bukan untuk mengubah urutan fitur.
    selected_threshold = 0.50
    if meta is not None:
        try:
            selected_threshold = float(meta.get("selected_threshold", 0.50))
        except Exception:
            selected_threshold = 0.50

    X_train, X_test, y_train, y_test, row_train, row_test = train_test_split(
        X,
        y,
        row_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_test = X_test[SCORE_FEATURES].copy()
    pastikan_feature_model_final(list(X_test.columns))

    return {
        "X": X,
        "y": y,
        "X_train": X_train[SCORE_FEATURES].copy(),
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "row_test": row_test,
        "selected_threshold": selected_threshold,
        "feature_cols": SCORE_FEATURES.copy(),
        "cat_features": [],
        "num_features": SCORE_FEATURES.copy(),
        "source": "excel_recreate_split_final_4_skor",
    }


# ══════════════════════════════════════════════════════════════════════════════
# SHAP CALCULATION
# ══════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# LABEL PREDIKSI_MODEL — Menghasilkan prediksi dan probabilitas Layak
# Probabilitas P(Layak) dibandingkan dengan threshold untuk menentukan Layak/Tidak Layak.
# ════════════════════════════════════════════════════════════════════════════
def prediksi_model(model, X_data, threshold: float = 0.50):
    prob_layak = model.predict_proba(Pool(X_data))[:, 1]
    pred = (prob_layak >= threshold).astype(int)
    return pred, prob_layak


# ════════════════════════════════════════════════════════════════════════════
# LABEL SAMPLE_SHAP — Memilih sampel test untuk SHAP global
# Sampel dibuat proporsional per target agar SHAP global tidak terlalu berat diproses.
# ════════════════════════════════════════════════════════════════════════════
def pilih_sample_test(X_test, y_test, row_test, n_sample=N_SAMPLE_SHAP):
    n = min(n_sample, len(X_test))

    if len(X_test) <= n:
        return X_test.copy(), y_test.copy(), row_test.copy()

    tmp = X_test.copy()
    tmp["_target_"] = y_test.values if hasattr(y_test, "values") else np.asarray(y_test)
    tmp["_row_source_"] = row_test.values if hasattr(row_test, "values") else np.asarray(row_test)

    sample = (
        tmp.groupby("_target_", group_keys=False)
           .apply(lambda d: d.sample(
               n=max(1, int(round(n * len(d) / len(tmp)))),
               random_state=RANDOM_STATE,
           ))
    )

    if len(sample) > n:
        sample = sample.sample(n=n, random_state=RANDOM_STATE)
    elif len(sample) < n:
        sisa = tmp.drop(index=sample.index)
        tambahan = sisa.sample(n=n - len(sample), random_state=RANDOM_STATE)
        sample = pd.concat([sample, tambahan], axis=0)

    sample = sample.sort_index()
    y_sample = sample["_target_"].copy()
    row_sample = sample["_row_source_"].copy()
    X_sample = sample.drop(columns=["_target_", "_row_source_"]).copy()

    return X_sample, y_sample, row_sample


# ════════════════════════════════════════════════════════════════════════════
# LABEL HITUNG_SHAP — Menghitung SHAP values native CatBoost
# Mengambil SHAP level 4 skor dari model CatBoost, termasuk base value.
# ════════════════════════════════════════════════════════════════════════════
def hitung_shap_native(model, X_data):
    pool = Pool(X_data)
    shap_raw = model.get_feature_importance(pool, type="ShapValues")
    shap_raw = np.asarray(shap_raw)

    if shap_raw.ndim == 2:
        shap_values = shap_raw[:, :-1]
        base_values = shap_raw[:, -1]
        return shap_values, base_values

    if shap_raw.ndim == 3:
        if shap_raw.shape[0] == len(X_data):
            class_idx = 1 if shap_raw.shape[1] > 1 else 0
            arr = shap_raw[:, class_idx, :]
        else:
            class_idx = 1 if shap_raw.shape[0] > 1 else 0
            arr = shap_raw[class_idx, :, :]

        shap_values = arr[:, :-1]
        base_values = arr[:, -1]
        return shap_values, base_values

    raise ValueError(f"Format SHAP CatBoost tidak dikenali: shape={shap_raw.shape}")


# ════════════════════════════════════════════════════════════════════════════
# LABEL SHAP_GLOBAL_IMPORTANCE — Membuat ranking feature importance SHAP global
# Menghitung mean_abs_shap, mean_shap, importance_pct, dan arah rata-rata kontribusi tiap skor.
# ════════════════════════════════════════════════════════════════════════════
def buat_feature_importance(shap_values, feature_cols):
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_shap = shap_values.mean(axis=0)
    total = mean_abs.sum()

    df_imp = pd.DataFrame({
        "rank": np.arange(1, len(feature_cols) + 1),
        "fitur": feature_cols,
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_shap,
        "importance_pct": np.where(total > 0, mean_abs / total * 100, 0.0),
        "jumlah_komponen": [len(SCORE_COMPONENTS.get(c, [])) for c in feature_cols],
        "komponen_skor": [
            ", ".join([x[0] for x in SCORE_COMPONENTS.get(c, [])]) for c in feature_cols
        ],
        "deskripsi_skor": [SCORE_DESCRIPTIONS.get(c, "-") for c in feature_cols],
    })

    df_imp = df_imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp["rank"] = np.arange(1, len(df_imp) + 1)
    df_imp["arah_rata_rata"] = np.where(
        df_imp["mean_shap"] > 0,
        "rata_rata_mendorong_layak",
        np.where(
            df_imp["mean_shap"] < 0,
            "rata_rata_mendorong_tidak_layak",
            "netral_rata_rata",
        )
    )
    return df_imp


# ══════════════════════════════════════════════════════════════════════════════
# PLOT GLOBAL
# ══════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# LABEL PLOT_SHAP_BAR — Membuat SHAP summary bar plot
# Grafik ranking kontribusi global berdasarkan mean(|SHAP value|).
# ════════════════════════════════════════════════════════════════════════════
def plot_summary_bar(df_importance):
    top = df_importance.sort_values("mean_abs_shap").copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top["fitur"], top["mean_abs_shap"], color=C["biru"], edgecolor="white")

    ax.set_title("SHAP Summary Bar Plot — 4 Skor Komposit", fontweight="bold")
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_ylabel("Fitur Skor")

    max_val = max(top["mean_abs_shap"].max(), 1e-9)
    for bar, val, pct in zip(bars, top["mean_abs_shap"], top["importance_pct"]):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({pct:.1f}%)",
            va="center",
            fontsize=8,
            fontweight="bold",
        )

    return simpan_fig(fig, "S1_summary_bar_global_4skor.png")


# ════════════════════════════════════════════════════════════════════════════
# LABEL PLOT_SHAP_DOT — Membuat SHAP summary dot plot manual
# Menunjukkan sebaran nilai SHAP dan nilai skor 0-100 pada setiap fitur.
# ════════════════════════════════════════════════════════════════════════════
def plot_summary_dot_manual(shap_values, X_sample, df_importance):
    top_features = df_importance["fitur"].tolist()

    fig, ax = plt.subplots(figsize=(10, 6))
    rng = np.random.default_rng(RANDOM_STATE)

    y_labels = []
    y_positions = []

    for pos, fitur in enumerate(reversed(top_features)):
        idx = list(X_sample.columns).index(fitur)
        vals = shap_values[:, idx]
        y = np.full(len(vals), pos, dtype=float)
        y = y + rng.normal(0, 0.08, size=len(vals))

        color_vals = pd.to_numeric(X_sample[fitur], errors="coerce").astype(float).values
        sc = ax.scatter(
            vals,
            y,
            c=color_vals,
            cmap="viridis",
            alpha=0.78,
            s=34,
            edgecolors="white",
            linewidths=0.25,
        )

        y_labels.append(fitur)
        y_positions.append(pos)

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("SHAP value: negatif → Tidak Layak, positif → Layak")
    ax.set_title("SHAP Summary Dot Plot — 4 Skor Komposit", fontweight="bold")

    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("Nilai skor 0–100")

    return simpan_fig(fig, "S2_summary_dot_global_4skor.png")


# ════════════════════════════════════════════════════════════════════════════
# LABEL DRILLDOWN_GLOBAL — Membuat tabel drill-down global skor ke komponen
# Ini bukan SHAP variabel mentah, tetapi penjelasan komponen pembentuk skor untuk membantu interpretasi.
# ════════════════════════════════════════════════════════════════════════════
def buat_global_component_drilldown(detail_score_df: pd.DataFrame, df_importance: pd.DataFrame) -> pd.DataFrame:
    imp_map = df_importance.set_index("fitur")["mean_abs_shap"].to_dict()
    pct_map = df_importance.set_index("fitur")["importance_pct"].to_dict()
    mean_shap_map = df_importance.set_index("fitur")["mean_shap"].to_dict()

    rows = []
    for score_feature in SCORE_FEATURES:
        part = detail_score_df[detail_score_df["score_feature"] == score_feature].copy()

        for component, g in part.groupby("component"):
            rows.append({
                "score_feature": score_feature,
                "score_mean_abs_shap": imp_map.get(score_feature, np.nan),
                "score_mean_shap": mean_shap_map.get(score_feature, np.nan),
                "score_importance_pct": pct_map.get(score_feature, np.nan),
                "component": component,
                "component_weight": g["component_weight"].iloc[0],
                "component_score_mean_0_1": g["component_score_0_1"].mean(),
                "component_score_std_0_1": g["component_score_0_1"].std(ddof=1),
                "weighted_component_score_mean_0_100": g["weighted_component_score_0_100"].mean(),
                "most_common_value": g["input_value"].astype(str).value_counts().idxmax(),
                "n_unique_value": g["input_value"].nunique(dropna=False),
                "note": "Ini detail pembentuk skor, bukan SHAP independen variabel mentah.",
            })

    out = pd.DataFrame(rows)
    out = out.sort_values(["score_mean_abs_shap", "score_feature", "weighted_component_score_mean_0_100"], ascending=[False, True, False])
    return out


# ════════════════════════════════════════════════════════════════════════════
# LABEL PLOT_DRILLDOWN_GLOBAL — Membuat grafik drill-down global komponen skor
# Menampilkan rata-rata kontribusi komponen terhadap skor pada tiap skor komposit.
# ════════════════════════════════════════════════════════════════════════════
def plot_global_component_drilldown(global_component_df: pd.DataFrame):
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30)

    for idx, score in enumerate(SCORE_FEATURES):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        part = global_component_df[global_component_df["score_feature"] == score].copy()
        part = part.sort_values("weighted_component_score_mean_0_100")

        bars = ax.barh(
            part["component"],
            part["weighted_component_score_mean_0_100"],
            color=C["biru"],
            edgecolor="white",
        )
        ax.set_title(f"{score}\n{SCORE_DESCRIPTIONS.get(score, '')}", fontweight="bold")
        ax.set_xlabel("Rata-rata kontribusi komponen ke skor (0–100)")
        max_val = max(part["weighted_component_score_mean_0_100"].max(), 1e-9)
        for bar, (_, row) in zip(bars, part.iterrows()):
            ax.text(
                row["weighted_component_score_mean_0_100"] + max_val * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{row['weighted_component_score_mean_0_100']:.2f}",
                va="center",
                fontsize=8,
                fontweight="bold",
            )

    fig.suptitle("Drill-down Global: Skor → Komponen Pembentuk Skor", fontsize=14, fontweight="bold")
    return simpan_fig(fig, "S3_global_score_component_drilldown.png")


# ════════════════════════════════════════════════════════════════════════════
# LABEL DEPENDENCE_PLOT — Membuat SHAP dependence plot untuk satu skor
# Menunjukkan hubungan nilai skor 0-100 terhadap nilai SHAP fitur tersebut.
# ════════════════════════════════════════════════════════════════════════════
def plot_dependence(shap_values, X_sample, feature_cols, feature_name, urutan):
    output_name = f"S{3 + urutan}_dependence_{urutan}_{feature_name}.png".replace(" ", "_")

    idx = feature_cols.index(feature_name)
    x = X_sample[feature_name].astype(float)
    y = shap_values[:, idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        x,
        y,
        alpha=0.75,
        s=36,
        edgecolors="white",
        linewidths=0.35,
        color=C["biru"],
    )
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel(f"{feature_name} (0–100)")
    ax.set_ylabel("SHAP value")
    ax.set_title(
        f"SHAP Dependence Plot — {feature_name}",
        fontweight="bold",
    )

    df_dep = pd.DataFrame({
        "fitur": feature_name,
        "nilai_skor": x.values,
        "shap_value": y,
    })
    simpan_df(df_dep, f"S{3 + urutan}_dependence_data_{urutan}_{feature_name}.csv".replace(" ", "_"))
    return simpan_fig(fig, output_name)


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL EXPLANATION + DRILLDOWN
# ══════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# LABEL PILIH_CONTOH_LOKAL — Memilih contoh prediksi Layak dan Tidak Layak
# Dipakai untuk membuat waterfall dan drill-down lokal yang mudah dijelaskan saat sidang.
# ════════════════════════════════════════════════════════════════════════════
def pilih_indeks_lokal(y_test, y_pred, y_prob):
    y_arr = y_test.values if hasattr(y_test, "values") else np.asarray(y_test)

    idx_layak_candidates = np.where((y_pred == 1) & (y_arr == 1))[0]
    idx_tidak_candidates = np.where((y_pred == 0) & (y_arr == 0))[0]

    if len(idx_layak_candidates) == 0:
        idx_layak_candidates = np.where(y_pred == 1)[0]

    if len(idx_tidak_candidates) == 0:
        idx_tidak_candidates = np.where(y_pred == 0)[0]

    if len(idx_layak_candidates) > 0:
        idx_layak = int(idx_layak_candidates[np.argmax(y_prob[idx_layak_candidates])])
    else:
        idx_layak = int(np.argmax(y_prob))

    if len(idx_tidak_candidates) > 0:
        idx_tidak = int(idx_tidak_candidates[np.argmin(y_prob[idx_tidak_candidates])])
    else:
        idx_tidak = int(np.argmin(y_prob))

    return idx_layak, idx_tidak


# ════════════════════════════════════════════════════════════════════════════
# LABEL SHAP_LOKAL_SKOR — Membuat tabel SHAP lokal level 4 skor
# Berisi skor, nilai SHAP, arah kontribusi, probabilitas, label aktual, dan label prediksi.
# ════════════════════════════════════════════════════════════════════════════
def local_score_shap_df(
    shap_values_full,
    base_values_full,
    X_test,
    y_test,
    y_pred,
    y_prob,
    row_test,
    idx,
):
    values = shap_values_full[idx]
    base = float(base_values_full[idx])
    raw_score = float(base + values.sum())
    prob_from_shap = float(sigmoid(raw_score))
    data_row = X_test.iloc[idx]
    y_true = int(y_test.iloc[idx] if hasattr(y_test, "iloc") else y_test[idx])
    pred = int(y_pred[idx])
    prob_layak = float(y_prob[idx])
    prob_tidak = float(1 - prob_layak)
    source_row_index = int(row_test.iloc[idx] if hasattr(row_test, "iloc") else row_test[idx])

    df_local = pd.DataFrame({
        "score_feature": SCORE_FEATURES,
        "score_value_0_100": [data_row[c] for c in SCORE_FEATURES],
        "shap_value": values,
        "abs_shap": np.abs(values),
        "arah": np.where(values > 0, "mendorong_layak", "mendorong_tidak_layak"),
        "n_components": [len(SCORE_COMPONENTS[c]) for c in SCORE_FEATURES],
        "score_description": [SCORE_DESCRIPTIONS.get(c, "-") for c in SCORE_FEATURES],
        "source_row_index": source_row_index,
        "index_test_position": idx,
        "actual_label": LABEL_INV.get(y_true),
        "predicted_label": LABEL_INV.get(pred),
        "prediction_correct": bool(y_true == pred),
        "prob_layak_model": prob_layak,
        "prob_tidak_layak_model": prob_tidak,
        "prob_layak_from_shap": prob_from_shap,
        "base_value": base,
        "raw_score_base_plus_shap": raw_score,
    }).sort_values("abs_shap", ascending=False)

    return df_local


# ════════════════════════════════════════════════════════════════════════════
# LABEL DRILLDOWN_LOKAL — Membuat drill-down lokal dari skor ke komponen pembentuk
# Komponen diberi proxy SHAP hanya untuk visualisasi. SHAP asli tetap hanya level skor.
# ════════════════════════════════════════════════════════════════════════════
def local_component_drilldown_df(local_score_df: pd.DataFrame, detail_score_df: pd.DataFrame) -> pd.DataFrame:
    source_row_index = int(local_score_df["source_row_index"].iloc[0])

    rows = []
    for _, score_row in local_score_df.iterrows():
        score_feature = score_row["score_feature"]
        shap_value = float(score_row["shap_value"])
        score_value = float(score_row["score_value_0_100"])

        comp = detail_score_df[
            (detail_score_df["row_index"] == source_row_index)
            & (detail_score_df["score_feature"] == score_feature)
        ].copy()

        if comp.empty:
            continue

        # Ini bukan SHAP asli per komponen. Ini estimasi proporsi untuk visualisasi drill-down.
        # Proporsi berdasarkan weighted_component_score_0_1.
        denom = comp["weighted_component_score_0_1"].abs().sum()
        if denom <= 0:
            comp["component_shap_proxy"] = shap_value / len(comp)
            allocation_note = "proxy rata-rata karena semua skor komponen 0"
        else:
            comp["component_shap_proxy"] = shap_value * (comp["weighted_component_score_0_1"].abs() / denom)
            allocation_note = "proxy proporsional berdasarkan weighted_component_score"

        comp["score_shap_value"] = shap_value
        comp["score_value_0_100_from_model"] = score_value
        comp["component_shap_proxy_note"] = (
            "Bukan SHAP independen. Ini hanya alokasi visual dari SHAP skor ke komponen pembentuk skor; "
            + allocation_note
        )

        rows.append(comp)

    if rows:
        out = pd.concat(rows, ignore_index=True)
    else:
        out = pd.DataFrame()

    if not out.empty:
        out = out[[
            "row_index",
            "row_position",
            "score_feature",
            "score_description",
            "score_value_0_100",
            "score_shap_value",
            "component",
            "input_value",
            "component_score_0_1",
            "component_weight",
            "weighted_component_score_0_100",
            "component_shap_proxy",
            "component_sentence",
            "component_shap_proxy_note",
        ]].sort_values(["score_feature", "weighted_component_score_0_100"], ascending=[True, False])

    return out


# ════════════════════════════════════════════════════════════════════════════
# LABEL PLOT_WATERFALL — Membuat waterfall SHAP lokal manual
# Menampilkan skor mana yang mendorong Layak atau Tidak Layak pada satu pemohon.
# ════════════════════════════════════════════════════════════════════════════
def plot_waterfall_manual(local_score_df: pd.DataFrame, nama_file: str, judul: str) -> str:
    top = local_score_df.sort_values("shap_value").copy()

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = [C["hijau"] if v > 0 else C["merah"] for v in top["shap_value"]]
    bars = ax.barh(top["score_feature"], top["shap_value"], color=colors, edgecolor="white")

    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("SHAP value: negatif → Tidak Layak, positif → Layak")
    ax.set_ylabel("Skor")
    ax.set_title(judul, fontweight="bold")

    max_abs = max(np.abs(top["shap_value"]).max(), 1e-9)
    for bar, (_, row) in zip(bars, top.iterrows()):
        val = row["shap_value"]
        ax.text(
            val + np.sign(val if val != 0 else 1) * max_abs * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f} | skor={row['score_value_0_100']:.2f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
            fontweight="bold",
        )

    info = local_score_df.iloc[0]
    info_text = (
        f"Aktual: {info['actual_label']}\n"
        f"Prediksi: {info['predicted_label']}\n"
        f"P(Layak): {info['prob_layak_model']:.4f}\n"
        f"P(Tidak Layak): {info['prob_tidak_layak_model']:.4f}\n"
        f"Base value: {info['base_value']:.4f}"
    )
    ax.text(
        0.98,
        0.03,
        info_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=C["abu"]),
    )

    return simpan_fig(fig, nama_file)


# ════════════════════════════════════════════════════════════════════════════
# LABEL PLOT_HIERARKI_LOKAL — Membuat grafik hierarki skor ke komponen
# Pengganti dropdown statis: skor sebagai header, komponen ditampilkan di bawahnya.
# ════════════════════════════════════════════════════════════════════════════
def plot_hierarchical_local(local_score_df: pd.DataFrame, component_df: pd.DataFrame, nama_file: str, judul: str) -> str:
    """
    Plot statis pengganti dropdown:
        Skor SHAP ditampilkan sebagai header.
        Di bawahnya ditampilkan variabel pembentuk skor dan nilai variabelnya.
    """
    if component_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis("off")
        ax.text(0.05, 0.9, "Komponen skor tidak ditemukan.", fontsize=12)
        return simpan_fig(fig, nama_file)

    fig_height = max(8, 1.05 * len(component_df) + 3)
    fig, ax = plt.subplots(figsize=(15, fig_height))
    ax.axis("off")

    y = 0.98
    line_h = 0.045
    group_gap = 0.03

    info = local_score_df.iloc[0]
    header = (
        f"{judul}\n"
        f"Aktual: {info['actual_label']} | Prediksi: {info['predicted_label']} | "
        f"P(Layak): {info['prob_layak_model']:.4f} | P(Tidak Layak): {info['prob_tidak_layak_model']:.4f}"
    )
    ax.text(
        0.01, y, header,
        transform=ax.transAxes,
        va="top",
        fontsize=12,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=C["terang"], edgecolor=C["gelap"]),
    )
    y -= 0.10

    # Urutkan berdasarkan abs SHAP skor agar skor terpenting muncul dulu.
    ordered_scores = local_score_df.sort_values("abs_shap", ascending=False)["score_feature"].tolist()

    for score in ordered_scores:
        srow = local_score_df[local_score_df["score_feature"] == score].iloc[0]
        shap_val = float(srow["shap_value"])
        score_val = float(srow["score_value_0_100"])

        color = C["hijau"] if shap_val > 0 else C["merah"]

        ax.text(
            0.02, y,
            f"▼ {score} | skor={score_val:.2f} | SHAP={shap_val:+.4f} | {srow['arah']}",
            transform=ax.transAxes,
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=color + "22", edgecolor=color),
        )
        y -= line_h

        part = component_df[component_df["score_feature"] == score].copy()
        part = part.sort_values("weighted_component_score_0_100", ascending=False)

        for _, crow in part.iterrows():
            comp_proxy = crow.get("component_shap_proxy", np.nan)
            ax.text(
                0.06, y,
                f"   • {crow['component_sentence']} "
                f"| bobot={crow['component_weight']:.2f} "
                f"| kontribusi skor={crow['weighted_component_score_0_100']:.2f} "
                f"| proxy SHAP={comp_proxy:+.4f}",
                transform=ax.transAxes,
                va="top",
                fontsize=9.2,
                color=C["gelap"],
            )
            y -= line_h

        y -= group_gap

        if y < 0.06:
            ax.text(0.02, y, "...", transform=ax.transAxes)
            break

    ax.text(
        0.01, 0.01,
        "Catatan: proxy SHAP komponen bukan SHAP asli variabel mentah. SHAP asli hanya tersedia pada level 4 skor.",
        transform=ax.transAxes,
        fontsize=8.5,
        color=C["abu"],
        style="italic",
    )

    return simpan_fig(fig, nama_file)


# ════════════════════════════════════════════════════════════════════════════
# LABEL ADDITIVITY_CHECK — Mengecek kesesuaian probabilitas model dan SHAP
# Memastikan base value + SHAP dapat merekonstruksi output model dengan selisih kecil.
# ════════════════════════════════════════════════════════════════════════════
def validasi_additivity(model, X_test, shap_values, base_values):
    prob_model = model.predict_proba(Pool(X_test))[:, 1]
    raw_from_shap = base_values + shap_values.sum(axis=1)
    prob_from_shap = sigmoid(raw_from_shap)

    return pd.DataFrame({
        "prob_layak_model": prob_model,
        "prob_layak_dari_shap": prob_from_shap,
        "abs_diff": np.abs(prob_model - prob_from_shap),
    })


# ════════════════════════════════════════════════════════════════════════════
# LABEL METRIK_RINGKAS — Menghitung metrik singkat pada data SHAP
# Menghasilkan accuracy, F1 Tidak Layak, ROC-AUC, dan confusion matrix.
# ════════════════════════════════════════════════════════════════════════════
def hitung_metrik_ringkas(y_test, y_pred, y_prob):
    m = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_tidak_layak": f1_score(y_test, y_pred, pos_label=0, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    m.update({
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    })
    return m


# ════════════════════════════════════════════════════════════════════════════
# LABEL PAYLOAD_WEB — Membuat payload JSON untuk web/dropdown/accordion
# Payload berisi global importance, contoh lokal, dan komponen skor untuk tampilan aplikasi.
# ════════════════════════════════════════════════════════════════════════════
def build_dropdown_payload(df_importance, local_examples):
    payload = {
        "note": "Payload untuk web dropdown/accordion. SHAP asli hanya level score_feature. Komponen di bawah score adalah detail pembentuk skor.",
        "score_feature_order": SCORE_FEATURES,
        "global_importance": [],
        "local_examples": local_examples,
    }

    for _, row in df_importance.iterrows():
        score = row["fitur"]
        payload["global_importance"].append({
            "score_feature": score,
            "mean_abs_shap": float(row["mean_abs_shap"]),
            "mean_shap": float(row["mean_shap"]),
            "importance_pct": float(row["importance_pct"]),
            "description": SCORE_DESCRIPTIONS.get(score, "-"),
            "components": [
                {"component": c[0], "weight": 1 / len(SCORE_COMPONENTS[score])}
                for c in SCORE_COMPONENTS[score]
            ],
        })

    return payload


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_FLOW — Urutan utama eksekusi interpretasi SHAP
# Menjalankan seluruh alur: load model, cleaning, split test, SHAP global, SHAP lokal, payload, dan ringkasan TXT.
# ════════════════════════════════════════════════════════════════════════════
def main():
# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_LOAD — Tahap awal main: membaca model, metadata, dan dataset
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 1 — LOAD MODEL, METADATA, DAN DATASET")

    print(f"  BASE_DIR   : {BASE_DIR}")
    print(f"  OUTPUT_DIR : {OUTPUT_DIR}")

    model_path = cari_file(MODEL_PATH_CANDIDATES, "Model final .cbm")
    dataset_path = cari_file(DATASET_PATH_CANDIDATES, "Dataset Excel")

    metadata_path = None
    for p in METADATA_PATH_CANDIDATES:
        if Path(p).exists():
            metadata_path = Path(p)
            break

    print(f"\n  Model final : {model_path}")
    print(f"  Dataset     : {dataset_path}")
    print(f"  Metadata    : {metadata_path if metadata_path else 'Tidak ditemukan'}")

    model = CatBoostClassifier()
    model.load_model(str(model_path))
    print("  [OK] Model final berhasil dimuat.")

    model_feature_names = get_model_feature_names(model)
    if model_feature_names:
        print(f"  Fitur dari model: {model_feature_names}")
        if list(model_feature_names) != SCORE_FEATURES:
            raise RuntimeError(
                "\nModel yang dimuat tidak memakai urutan 4 skor final.\n"
                f"Model feature names : {model_feature_names}\n"
                f"Expected            : {SCORE_FEATURES}\n"
                "Jalankan training.py final terbaru dulu agar model cocok."
            )
    else:
        print("  [INFO] Nama fitur tidak terbaca dari model. Evaluasi tetap memakai urutan SCORE_FEATURES final.")

    meta = load_metadata_aman(metadata_path)

    df_raw, df_clean, df_score, detail_score_df, mapping_score_df = load_clean_score_dataset(dataset_path)
    data_test = siapkan_split_test(df_score, meta=meta)

    X_test = data_test["X_test"].copy()
    y_test = data_test["y_test"].copy()
    row_test = data_test["row_test"].copy()
    threshold = data_test["selected_threshold"]
    feature_cols = data_test["feature_cols"]

    pastikan_feature_model_final(feature_cols)
    pastikan_tanpa_skor_total(X_test, feature_cols)

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_VALIDASI_PIPELINE — Validasi data test, fitur model, threshold, dan metrik awal
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 3 — VALIDASI DATA TEST DAN PIPELINE")

    print(f"  Sumber data test : {data_test['source']}")
    print(f"  Jumlah test set  : {len(X_test)} baris")
    print(f"  Total fitur      : {len(feature_cols)}")
    print(f"  Fitur model      : {feature_cols}")
    print(f"  Threshold        : {threshold:.2f}")
    print(f"  Skor total       : tidak digunakan")
    print(f"  Gaji             : dibuang")
    print(f"  Konstan          : {REMOVED_CONSTANT_COLS}")

    df_fitur = pd.DataFrame({
        "urutan": range(1, len(feature_cols) + 1),
        "fitur": feature_cols,
        "jenis": "numerik/skor",
        "komponen_skor": [
            ", ".join([c[0] for c in SCORE_COMPONENTS.get(f, [])]) for f in feature_cols
        ],
        "deskripsi_skor": [SCORE_DESCRIPTIONS.get(f, "-") for f in feature_cols],
    })
    fitur_path = simpan_df(df_fitur, "S0_daftar_fitur_model_shap.csv")

    df_score_stats = X_test[SCORE_FEATURES].describe().round(4).T.reset_index()
    df_score_stats = df_score_stats.rename(columns={"index": "score_feature"})
    score_stats_path = simpan_df(df_score_stats, "S0_statistik_4_skor_di_test_set.csv")

    y_pred_test, y_prob_test = prediksi_model(model, X_test, threshold=threshold)
    metrik = hitung_metrik_ringkas(y_test, y_pred_test, y_prob_test)

    print(f"\n  Metrik pada X_test yang diinterpretasi:")
    print(f"    Accuracy       : {metrik['accuracy']:.4f}")
    print(f"    F1 Tidak Layak : {metrik['f1_tidak_layak']:.4f}")
    print(f"    ROC-AUC        : {metrik['roc_auc']:.4f}")
    print(f"    CM             : TN={metrik['TN']} FP={metrik['FP']} FN={metrik['FN']} TP={metrik['TP']}")

    with open(OUTPUT_DIR / "S0_metrik_data_shap.json", "w", encoding="utf-8") as f:
        json.dump(metrik, f, ensure_ascii=False, indent=4)

    X_sample, y_sample, row_sample = pilih_sample_test(X_test, y_test, row_test, n_sample=N_SAMPLE_SHAP)

    print(f"\n  Sample SHAP      : {len(X_sample)} baris")
    print("  Distribusi sample:")
    print(y_sample.value_counts().rename(index=LABEL_INV).to_string())

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_HITUNG_SHAP — Menghitung SHAP native CatBoost pada sample test
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 4 — HITUNG SHAP VALUES NATIVE CATBOOST")

    print("""
  SHAP dihitung dengan CatBoost native:
      model.get_feature_importance(Pool(...), type="ShapValues")

  Arah interpretasi:
      SHAP positif  → mendorong prediksi ke kelas Layak (label=1)
      SHAP negatif  → mendorong prediksi ke kelas Tidak Layak (label=0)

  Catatan:
      SHAP asli hanya pada level 4 skor.
      Detail variabel mentah di bawah skor adalah drill-down pembentuk skor.
""")

    shap_values_sample, base_values_sample = hitung_shap_native(model, X_sample)
    print(f"  Shape SHAP sample : {shap_values_sample.shape}")
    print(f"  Shape base values : {base_values_sample.shape}")

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_SHAP_GLOBAL — Membuat ranking SHAP global dan plot summary
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 5 — SHAP GLOBAL EXPLANATION")

    df_importance = buat_feature_importance(shap_values_sample, feature_cols)
    importance_path = simpan_df(df_importance, "S1_shap_feature_importance_global_4skor.csv")

    print("\n  Urutan kepentingan global SHAP:")
    print(df_importance.to_string(index=False))

    bar_path = plot_summary_bar(df_importance)
    dot_path = plot_summary_dot_manual(shap_values_sample, X_sample, df_importance)

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_DRILLDOWN_GLOBAL — Membuat drill-down global dari skor ke komponen pembentuk skor
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 6 — DRILL-DOWN GLOBAL: SKOR → KOMPONEN PEMBENTUK SKOR")

    global_component_df = buat_global_component_drilldown(detail_score_df, df_importance)
    global_component_path = simpan_df(global_component_df, "S3_global_score_component_drilldown.csv")
    global_component_plot = plot_global_component_drilldown(global_component_df)

    print("\n  Contoh drill-down global:")
    print(global_component_df.head(12).round(4).to_string(index=False))

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_DEPENDENCE — Membuat dependence plot untuk setiap skor komposit
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 7 — DEPENDENCE PLOT UNTUK SEMUA 4 SKOR")

    dependence_paths = []
    for i, fitur in enumerate(SCORE_FEATURES, start=1):
        sub(f"Dependence Plot {i}: {fitur}")
        p = plot_dependence(
            shap_values=shap_values_sample,
            X_sample=X_sample,
            feature_cols=feature_cols,
            feature_name=fitur,
            urutan=i,
        )
        dependence_paths.append(p)

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_ADDITIVITY — Mengecek kesesuaian probabilitas model dengan hasil rekonstruksi SHAP
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 8 — VALIDASI ADDITIVITY SHAP")

    shap_values_full, base_values_full = hitung_shap_native(model, X_test)
    df_add = validasi_additivity(model, X_test, shap_values_full, base_values_full)
    additivity_path = simpan_df(df_add.describe().T.reset_index(), "S8_additivity_check_summary.csv")

    print(f"  Rata-rata selisih probabilitas model vs SHAP: {df_add['abs_diff'].mean():.8f}")
    print(f"  Selisih maksimum: {df_add['abs_diff'].max():.8f}")

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_SHAP_LOCAL — Membuat contoh SHAP lokal Layak dan Tidak Layak
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 9 — SHAP LOCAL EXPLANATION + DRILL-DOWN KOMPONEN SKOR")

    idx_layak, idx_tidak = pilih_indeks_lokal(y_test, y_pred_test, y_prob_test)

    local_examples_payload = []

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_CONTOH_LAYAK — Membuat contoh local explanation untuk prediksi Layak
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sub("9.1 — Contoh Prediksi LAYAK")
    local_layak_df = local_score_shap_df(
        shap_values_full=shap_values_full,
        base_values_full=base_values_full,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred_test,
        y_prob=y_prob_test,
        row_test=row_test,
        idx=idx_layak,
    )
    local_layak_component_df = local_component_drilldown_df(local_layak_df, detail_score_df)

    layak_waterfall_path = plot_waterfall_manual(
        local_layak_df,
        "S9_waterfall_prediksi_layak_4skor.png",
        "SHAP Local Explanation — Contoh Prediksi LAYAK",
    )
    layak_hierarchical_path = plot_hierarchical_local(
        local_layak_df,
        local_layak_component_df,
        "S9_drilldown_prediksi_layak_skor_ke_komponen.png",
        "Drill-down SHAP — Prediksi LAYAK",
    )

    local_layak_score_path = simpan_df(local_layak_df, "S9_detail_shap_skor_prediksi_layak.csv")
    local_layak_component_path = simpan_df(local_layak_component_df, "S9_detail_komponen_skor_prediksi_layak.csv")

    print(local_layak_df[["score_feature", "score_value_0_100", "shap_value", "arah"]].round(4).to_string(index=False))

    local_examples_payload.append({
        "example_type": "prediksi_layak",
        "score_level_csv": local_layak_score_path,
        "component_level_csv": local_layak_component_path,
        "waterfall_plot": layak_waterfall_path,
        "drilldown_plot": layak_hierarchical_path,
        "scores": json.loads(local_layak_df.to_json(orient="records", force_ascii=False)),
        "components": json.loads(local_layak_component_df.to_json(orient="records", force_ascii=False)),
    })

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_CONTOH_TIDAK — Membuat contoh local explanation untuk prediksi Tidak Layak
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sub("9.2 — Contoh Prediksi TIDAK LAYAK")
    local_tidak_df = local_score_shap_df(
        shap_values_full=shap_values_full,
        base_values_full=base_values_full,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred_test,
        y_prob=y_prob_test,
        row_test=row_test,
        idx=idx_tidak,
    )
    local_tidak_component_df = local_component_drilldown_df(local_tidak_df, detail_score_df)

    tidak_waterfall_path = plot_waterfall_manual(
        local_tidak_df,
        "S10_waterfall_prediksi_tidak_layak_4skor.png",
        "SHAP Local Explanation — Contoh Prediksi TIDAK LAYAK",
    )
    tidak_hierarchical_path = plot_hierarchical_local(
        local_tidak_df,
        local_tidak_component_df,
        "S10_drilldown_prediksi_tidak_layak_skor_ke_komponen.png",
        "Drill-down SHAP — Prediksi TIDAK LAYAK",
    )

    local_tidak_score_path = simpan_df(local_tidak_df, "S10_detail_shap_skor_prediksi_tidak_layak.csv")
    local_tidak_component_path = simpan_df(local_tidak_component_df, "S10_detail_komponen_skor_prediksi_tidak_layak.csv")

    print(local_tidak_df[["score_feature", "score_value_0_100", "shap_value", "arah"]].round(4).to_string(index=False))

    local_examples_payload.append({
        "example_type": "prediksi_tidak_layak",
        "score_level_csv": local_tidak_score_path,
        "component_level_csv": local_tidak_component_path,
        "waterfall_plot": tidak_waterfall_path,
        "drilldown_plot": tidak_hierarchical_path,
        "scores": json.loads(local_tidak_df.to_json(orient="records", force_ascii=False)),
        "components": json.loads(local_tidak_component_df.to_json(orient="records", force_ascii=False)),
    })

    local_info = pd.DataFrame([
        {
            "example_type": "prediksi_layak",
            "index_test_position": int(local_layak_df["index_test_position"].iloc[0]),
            "source_row_index": int(local_layak_df["source_row_index"].iloc[0]),
            "actual_label": local_layak_df["actual_label"].iloc[0],
            "predicted_label": local_layak_df["predicted_label"].iloc[0],
            "prediction_correct": bool(local_layak_df["prediction_correct"].iloc[0]),
            "prob_layak_model": float(local_layak_df["prob_layak_model"].iloc[0]),
            "prob_tidak_layak_model": float(local_layak_df["prob_tidak_layak_model"].iloc[0]),
        },
        {
            "example_type": "prediksi_tidak_layak",
            "index_test_position": int(local_tidak_df["index_test_position"].iloc[0]),
            "source_row_index": int(local_tidak_df["source_row_index"].iloc[0]),
            "actual_label": local_tidak_df["actual_label"].iloc[0],
            "predicted_label": local_tidak_df["predicted_label"].iloc[0],
            "prediction_correct": bool(local_tidak_df["prediction_correct"].iloc[0]),
            "prob_layak_model": float(local_tidak_df["prob_layak_model"].iloc[0]),
            "prob_tidak_layak_model": float(local_tidak_df["prob_tidak_layak_model"].iloc[0]),
        },
    ])
    local_info_path = simpan_df(local_info, "S11_local_explanation_examples.csv")

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_PAYLOAD — Menyusun JSON payload untuk tampilan web/dropdown/accordion
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 10 — JSON PAYLOAD UNTUK WEB DROPDOWN / ACCORDION")

    payload = build_dropdown_payload(df_importance, local_examples_payload)
    payload_path = OUTPUT_DIR / "S12_shap_dropdown_payload.json"
    payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=4, default=str), encoding="utf-8")
    print(f"  [JSON] {payload_path}")

# ════════════════════════════════════════════════════════════════════════════
# LABEL MAIN_RINGKASAN — Membuat ringkasan akhir interpretasi SHAP dalam TXT
# Label ini menjelaskan tahap eksekusi di dalam fungsi main().
# ════════════════════════════════════════════════════════════════════════════
    sep("BAGIAN 11 — RINGKASAN AKHIR")

    total_importance = df_importance["mean_abs_shap"].sum()
    top_score = df_importance.iloc[0]["fitur"]
    top_pct = df_importance.iloc[0]["importance_pct"]

    ringkasan_lines = []
    ringkasan_lines.append("RINGKASAN INTERPRETASI SHAP — MODEL FINAL CATBOOST SKTM 4 SKOR")
    ringkasan_lines.append("=" * 92)
    ringkasan_lines.append("")
    ringkasan_lines.append("A. MODEL DAN DATA")
    ringkasan_lines.append("-" * 92)
    ringkasan_lines.append(f"Model final             : {model_path}")
    ringkasan_lines.append(f"Dataset                 : {dataset_path}")
    ringkasan_lines.append(f"Metadata                : {metadata_path if metadata_path else '-'}")
    ringkasan_lines.append(f"Sumber X_test           : {data_test['source']}")
    ringkasan_lines.append(f"Jumlah test set         : {len(X_test)}")
    ringkasan_lines.append(f"Jumlah sample SHAP      : {len(X_sample)}")
    ringkasan_lines.append(f"Jumlah fitur model      : {len(feature_cols)}")
    ringkasan_lines.append(f"Urutan fitur model      : {', '.join(SCORE_FEATURES)}")
    ringkasan_lines.append("Fitur mentah langsung   : tidak digunakan")
    ringkasan_lines.append("Skor total              : tidak digunakan")
    ringkasan_lines.append("Struktur skor terbaru   : listrik berada pada skor kondisi hunian")
    ringkasan_lines.append("Pendidikan anak         : berada pada skor pendidikan-pekerjaan")
    ringkasan_lines.append("Mapping kategori        : mengikuti nilai aktual dataset")
    ringkasan_lines.append(f"Gaji                    : dibuang")
    ringkasan_lines.append("")
    ringkasan_lines.append("B. METRIK PADA DATA TEST YANG DIINTERPRETASI")
    ringkasan_lines.append("-" * 92)
    ringkasan_lines.append(f"Accuracy                : {metrik['accuracy']:.4f}")
    ringkasan_lines.append(f"F1 Tidak Layak          : {metrik['f1_tidak_layak']:.4f}")
    ringkasan_lines.append(f"ROC-AUC                 : {metrik['roc_auc']:.4f}")
    ringkasan_lines.append(
        f"Confusion Matrix        : TN={metrik['TN']} FP={metrik['FP']} FN={metrik['FN']} TP={metrik['TP']}"
    )
    ringkasan_lines.append("")
    ringkasan_lines.append("C. GLOBAL SHAP 4 SKOR")
    ringkasan_lines.append("-" * 92)
    for _, row in df_importance.iterrows():
        ringkasan_lines.append(
            f"{int(row['rank']):>2}. {row['fitur']:<32} | mean|SHAP|={row['mean_abs_shap']:.6f} | "
            f"{row['importance_pct']:.2f}% | {row['arah_rata_rata']}"
        )
    ringkasan_lines.append("")
    ringkasan_lines.append("D. DRILL-DOWN KOMPONEN SKOR")
    ringkasan_lines.append("-" * 92)
    ringkasan_lines.append(
        "File S3_global_score_component_drilldown.csv menampilkan komponen pembentuk setiap skor."
    )
    ringkasan_lines.append(
        "File S9/S10_detail_komponen_skor_prediksi_*.csv menampilkan nilai variabel asli untuk contoh lokal."
    )
    ringkasan_lines.append(
        "Kolom component_sentence dibuat agar bisa langsung dipakai di web/dropdown, misalnya: "
        "0.00 → dinding = tembok kualitas baik; komponen ini tidak meningkatkan kerentanan pada skor_kondisi_hunian."
    )
    ringkasan_lines.append("")
    ringkasan_lines.append("E. CATATAN INTERPRETASI")
    ringkasan_lines.append("-" * 92)
    ringkasan_lines.append(
        "SHAP positif mendorong prediksi ke kelas Layak, sedangkan SHAP negatif mendorong prediksi ke kelas Tidak Layak."
    )
    ringkasan_lines.append(
        "SHAP asli hanya tersedia pada level 4 skor karena model hanya menerima 4 skor sebagai input."
    )
    ringkasan_lines.append(
        "Detail variabel mentah di bawah skor adalah penjelasan pembentuk skor, bukan SHAP independen variabel mentah."
    )
    ringkasan_lines.append(
        "Jika ingin SHAP variabel mentah, model harus dilatih langsung dengan variabel mentah, tetapi itu bertentangan dengan model final 4 skor."
    )
    ringkasan_lines.append("")
    ringkasan_lines.append("F. FILE OUTPUT UTAMA")
    ringkasan_lines.append("-" * 92)
    ringkasan_lines.append(f"Daftar fitur              : {fitur_path}")
    ringkasan_lines.append(f"Statistik skor            : {score_stats_path}")
    ringkasan_lines.append(f"Feature importance global : {importance_path}")
    ringkasan_lines.append(f"Summary bar plot          : {bar_path}")
    ringkasan_lines.append(f"Summary dot plot          : {dot_path}")
    ringkasan_lines.append(f"Global component CSV      : {global_component_path}")
    ringkasan_lines.append(f"Global component plot     : {global_component_plot}")
    for p in dependence_paths:
        ringkasan_lines.append(f"Dependence plot           : {p}")
    ringkasan_lines.append(f"Additivity check          : {additivity_path}")
    ringkasan_lines.append(f"Waterfall Layak           : {layak_waterfall_path}")
    ringkasan_lines.append(f"Drilldown Layak           : {layak_hierarchical_path}")
    ringkasan_lines.append(f"Waterfall Tidak Layak     : {tidak_waterfall_path}")
    ringkasan_lines.append(f"Drilldown Tidak Layak     : {tidak_hierarchical_path}")
    ringkasan_lines.append(f"Payload dropdown web      : {payload_path}")
    ringkasan_lines.append("")
    ringkasan_lines.append("G. KESIMPULAN")
    ringkasan_lines.append("-" * 92)
    ringkasan_lines.append(
        f"Skor dengan kontribusi global terbesar adalah {top_score} dengan kontribusi {top_pct:.2f}% dari total mean|SHAP|."
    )
    ringkasan_lines.append(
        "Interpretasi model final dilakukan pada level 4 skor, lalu diperjelas dengan drill-down ke variabel pembentuk skor."
    )

    ringkasan_text = "\n".join(ringkasan_lines)
    print("\n" + ringkasan_text)

    ringkasan_path = OUTPUT_DIR / "S13_ringkasan_interpretasi_shap_final_4skor.txt"
    ringkasan_path.write_text(ringkasan_text, encoding="utf-8")

    print(f"\n  [TXT] Ringkasan SHAP disimpan -> {ringkasan_path}")
    print("\n  SELESAI — interpretasi_shap.py")


if __name__ == "__main__":
    main()
