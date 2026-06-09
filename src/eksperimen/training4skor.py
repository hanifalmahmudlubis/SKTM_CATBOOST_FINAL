"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                         training_4skor_detail.py                            ║
║  Training CatBoost Format Baru: Model HANYA memakai 4 skor komposit          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Konsep baru sesuai arahan pembimbing:                                       ║
║  - Cleaning dilakukan dulu: variabel konstan tetap dibuang.                  ║
║  - Variabel non-konstan dikelompokkan dari awal ke dalam 4 skor.             ║
║  - Model TIDAK lagi memakai 16 fitur mentah + 4 skor.                        ║
║  - Model hanya memakai 4 skor utama sebagai fitur prediksi.                  ║
║  - Variabel gaji tetap TIDAK digunakan dalam model maupun skor.              ║
║  - Detail penyusun skor disimpan agar bisa ditampilkan di aplikasi.          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Output utama:                                                               ║
║  - models/catboost_final.cbm                                                 ║
║  - models/model_metadata.pkl                                                 ║
║  - outputs/training_4skor_detail/                                            ║
║                                                                            ║
║  Jalankan dari root project:                                                 ║
║      python src/training_4skor_detail.py                                     ║
║                                                                            ║
║  Catatan metodologis:                                                        ║
║  - gaji tidak dipakai karena terlalu dekat dengan target kelayakan.          ║
║  - atap dan mampu beli baju 2x setahun dikembalikan, tetapi BUKAN sebagai    ║
║    fitur mentah. Keduanya dimasukkan ke indikator/skor komposit.             ║
║  - skor_kerentanan_total tidak dibuat agar tidak terjadi skor bertingkat.    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY & KONFIGURASI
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
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# ── Direktori dasar ──────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Jika script berada di folder src/, BASE_DIR adalah parent dari src.
# Jika script berada di root project, BASE_DIR adalah lokasi script.
if os.path.basename(SCRIPT_DIR).lower() == "src":
    BASE_DIR = os.path.dirname(SCRIPT_DIR)
else:
    BASE_DIR = SCRIPT_DIR

DATA_FILENAME = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"

DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "data", DATA_FILENAME),
    os.path.join(BASE_DIR, DATA_FILENAME),
    os.path.join(os.getcwd(), "data", DATA_FILENAME),
    os.path.join(os.getcwd(), DATA_FILENAME),
]

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "training_4skor_detail")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Konfigurasi dataset ──────────────────────────────────────────────────────
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20


# ── Semua variabel administrasi non-target ───────────────────────────────────
# Gaji tetap disimpan sebagai administrasi, tetapi tidak digunakan dalam skor
# maupun model. Manusia memang suka uang, tapi model ini tidak boleh mengintip
# jalan pintas yang terlalu dekat dengan keputusan.
ADMIN_FEATURES = [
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

# Kolom konstan tetap dibuang sebelum feature engineering.
# Berdasarkan dataset saat ini:
# - "gaji untuk makan" bernilai sama pada semua baris.
# - "anggota keluarga penerima beasiswa" bernilai sama pada semua baris.
# Script tetap mendeteksi ulang kolom konstan secara otomatis saat dijalankan.
CONSTANT_COLS_EXPECTED = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

# Variabel yang tidak masuk skor dan tidak masuk model.
# gaji dikecualikan karena risiko leakage tinggi.
# kolom konstan dikecualikan karena tidak punya informasi pembeda.
EXCLUDED_FROM_SCORE_AND_MODEL = ["gaji"] + CONSTANT_COLS_EXPECTED


# ── Fitur model final format baru ────────────────────────────────────────────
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


# ── Pengelompokan variabel ke dalam 4 skor ───────────────────────────────────
SCORE_GROUPS = {
    "skor_kondisi_hunian": [
        "tempat tinggal",
        "atap",
        "dinding",
        "dinding keseluruhan",
        "lantai",
        "bahan bakar memasak sehari hari",
    ],
    "skor_kemampuan_dasar": [
        "konsumsi listrik",
        "mampu berobat",
        "mampu menyekolahkan anak",
        "frekuensi makan per hari",
        "mampu beli makan yang bergizi",
        "mampu beli baju 2x setahun",
    ],
    "skor_aset_kendaraan": [
        "punya mobil",
        "punya motor",
        "kegunaan kenderaan",
        "jumlah kenderaan",
    ],
    "skor_pendidikan_pekerjaan": [
        "pendidikan tertinggi",
        "pekerjaan",
    ],
}


SCORE_DISPLAY_NAME = {
    "skor_kondisi_hunian": "Indikator Kondisi Hunian",
    "skor_kemampuan_dasar": "Indikator Kemampuan Dasar",
    "skor_aset_kendaraan": "Indikator Aset Kendaraan",
    "skor_pendidikan_pekerjaan": "Indikator Pendidikan dan Pekerjaan",
}


# ── Parameter CatBoost ───────────────────────────────────────────────────────
# Karena fitur model hanya 4 skor numerik, depth dibuat lebih konservatif.
CB_PARAMS = {
    "iterations": 700,
    "learning_rate": 0.05,
    "depth": 3,
    "auto_class_weights": "Balanced",
    "eval_metric": "F1",
    "early_stopping_rounds": 60,
    "random_seed": RANDOM_STATE,
    "l2_leaf_reg": 10,
    "random_strength": 2,
    "rsm": 1.0,
    "verbose": 50,
}


# ── Warna plot ───────────────────────────────────────────────────────────────
WARNA = {
    "layak": "#27ae60",
    "tidak": "#e74c3c",
    "primer": "#2980b9",
    "sekunder": "#8e44ad",
    "abu": "#7f8c8d",
    "oranye": "#e67e22",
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

def sep(title: str, width: int = 78) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 72) -> None:
    print("\n" + "─" * width)
    print(f"  {title}")
    print("─" * width)


def find_dataset_path() -> str:
    for path in DATA_CANDIDATES:
        if os.path.exists(path):
            return path

    msg = "Dataset tidak ditemukan. Kandidat path:\n"
    msg += "\n".join([f"  - {p}" for p in DATA_CANDIDATES])
    raise FileNotFoundError(msg)


def save_fig(fig, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"  [PLOT] {path}")
    return path


def normalisasi_teks(x: Any) -> Any:
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def skor_nilai(value: Any, mapping: Dict[Any, float], default: float = 0.0) -> float:
    if pd.isna(value):
        return default

    if value in mapping:
        return float(mapping[value])

    value_str = str(value).strip().lower()
    return float(mapping.get(value_str, default))


def normalisasi_skor(raw_score: float, max_score: float) -> float:
    if max_score <= 0:
        return 0.0
    return round((raw_score / max_score) * 100, 4)


def pastikan_tanpa_skor_total(columns: List[str]) -> None:
    ditemukan = []
    for col in columns:
        col_low = str(col).lower()
        for forbidden in FORBIDDEN_SCORE_FEATURES:
            if forbidden in col_low:
                ditemukan.append(col)

    if ditemukan:
        raise RuntimeError(
            "Ditemukan skor total yang tidak boleh digunakan: "
            + str(sorted(set(ditemukan)))
        )


def validate_dataset_columns(df: pd.DataFrame) -> None:
    required = ADMIN_FEATURES + [TARGET_COL]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan di dataset:\n"
            + "\n".join([f"  - {c}" for c in missing])
        )

    extra_info = [c for c in df.columns if c not in required]
    if extra_info:
        print("\n  [INFO] Kolom tambahan ditemukan di dataset:")
        for col in extra_info:
            print(f"    - {col}")


def detect_constant_columns(df: pd.DataFrame) -> List[str]:
    """
    Mendeteksi kolom administrasi yang nilainya konstan.
    Kolom target tidak ikut dicek. Gaji juga tidak dianggap konstan-cleaning,
    karena gaji memang dikecualikan karena alasan leakage.
    """
    constants = []
    for col in ADMIN_FEATURES:
        if col not in df.columns:
            continue
        if col == "gaji":
            continue

        nunique = df[col].nunique(dropna=False)
        if nunique <= 1:
            constants.append(col)

    return constants


def validate_score_grouping() -> None:
    grouped = []
    for features in SCORE_GROUPS.values():
        grouped.extend(features)

    grouped_set = set(grouped)
    expected = set(ADMIN_FEATURES) - set(EXCLUDED_FROM_SCORE_AND_MODEL)

    missing_from_group = sorted(expected - grouped_set)
    unknown_in_group = sorted(grouped_set - expected)
    duplicate = sorted([x for x in grouped if grouped.count(x) > 1])

    if missing_from_group:
        raise RuntimeError(
            "Ada variabel non-gaji yang belum masuk kelompok skor:\n"
            + "\n".join([f"  - {x}" for x in missing_from_group])
        )

    if unknown_in_group:
        raise RuntimeError(
            "Ada variabel di SCORE_GROUPS yang tidak dikenal:\n"
            + "\n".join([f"  - {x}" for x in unknown_in_group])
        )

    if duplicate:
        raise RuntimeError(
            "Ada variabel yang masuk lebih dari satu kelompok skor:\n"
            + "\n".join([f"  - {x}" for x in sorted(set(duplicate))])
        )


def format_metric(value: float) -> str:
    try:
        return f"{float(value):.4f}"
    except Exception:
        return "-"


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — MAPPING SKOR DETAIL
# ══════════════════════════════════════════════════════════════════════════════

# Catatan:
# Semakin tinggi skor komponen, semakin besar indikasi kerentanan.
# Skor 0 berarti kondisi relatif lebih mampu/lebih baik.
# Skor tinggi berarti kondisi lebih rentan.

SCORE_COMPONENT_RULES = {
    # ── A. Kondisi hunian ────────────────────────────────────────────────────
    "tempat tinggal": {
        "score_group": "skor_kondisi_hunian",
        "max": 3.0,
        "mapping": {
            "menumpang": 3.0,
            "menyewa": 2.0,
            "milik sendiri": 0.0,
        },
        "note": "Semakin tidak mandiri status tempat tinggal, semakin rentan.",
    },
    "atap": {
        "score_group": "skor_kondisi_hunian",
        "max": 2.0,
        "mapping": {
            "seng kualitas rendah": 2.0,
            "seng kualitas baik": 0.0,
        },
        "note": "Atap dikembalikan sebagai bagian indikator hunian, bukan fitur mentah.",
    },
    "dinding": {
        "score_group": "skor_kondisi_hunian",
        "max": 3.0,
        "mapping": {
            "kayu": 3.0,
            "tembok kualitas rendah": 2.0,
            "tembok kualitas baik": 0.0,
        },
        "note": "Kualitas dinding merepresentasikan kondisi fisik hunian.",
    },
    "dinding keseluruhan": {
        "score_group": "skor_kondisi_hunian",
        "max": 1.0,
        "mapping": {
            "plester": 1.0,
            "beton": 0.0,
        },
        "note": "Dinding belum beton penuh diberi indikasi kerentanan lebih tinggi.",
    },
    "lantai": {
        "score_group": "skor_kondisi_hunian",
        "max": 2.0,
        "mapping": {
            "semen": 2.0,
            "keramik": 0.0,
        },
        "note": "Jenis lantai menggambarkan kualitas hunian.",
    },
    "bahan bakar memasak sehari hari": {
        "score_group": "skor_kondisi_hunian",
        "max": 2.0,
        "mapping": {
            "kayu bakar": 2.0,
            "gas 3 kg": 1.0,
        },
        "note": "Kayu bakar dianggap lebih rentan dibanding gas 3 kg.",
    },

    # ── B. Kemampuan dasar ───────────────────────────────────────────────────
    "konsumsi listrik": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "type": "numeric_listrik",
        "note": "Daya/konsumsi listrik rendah menunjukkan keterbatasan kemampuan dasar.",
    },
    "mampu berobat": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {
            "tidak": 2.0,
            "iya": 0.0,
        },
        "note": "Tidak mampu berobat menunjukkan kerentanan kebutuhan dasar.",
    },
    "mampu menyekolahkan anak": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {
            "tidak": 2.0,
            "iya": 0.0,
        },
        "note": "Tidak mampu menyekolahkan anak menunjukkan kerentanan keluarga.",
    },
    "frekuensi makan per hari": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {
            2: 2.0,
            3: 0.0,
            "2": 2.0,
            "3": 0.0,
        },
        "note": "Frekuensi makan lebih rendah menunjukkan kerentanan konsumsi.",
    },
    "mampu beli makan yang bergizi": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {
            "tidak": 2.0,
            "iya": 0.0,
        },
        "note": "Tidak mampu membeli makanan bergizi menunjukkan kerentanan konsumsi.",
    },
    "mampu beli baju 2x setahun": {
        "score_group": "skor_kemampuan_dasar",
        "max": 2.0,
        "mapping": {
            "tidak": 2.0,
            "iya": 0.0,
        },
        "note": "Dikembalikan sebagai bagian indikator kemampuan dasar, bukan fitur mentah.",
    },

    # ── C. Aset kendaraan ────────────────────────────────────────────────────
    "punya mobil": {
        "score_group": "skor_aset_kendaraan",
        "max": 2.0,
        "mapping": {
            "tidak": 2.0,
            "iya": 0.0,
        },
        "note": "Tidak memiliki mobil memberi indikasi aset lebih rendah.",
    },
    "punya motor": {
        "score_group": "skor_aset_kendaraan",
        "max": 1.0,
        "mapping": {
            "tidak": 1.0,
            "iya": 0.0,
        },
        "note": "Tidak memiliki motor memberi indikasi aset lebih rendah.",
    },
    "kegunaan kenderaan": {
        "score_group": "skor_aset_kendaraan",
        "max": 2.0,
        "mapping": {
            "tidak punya kenderaan": 2.0,
            "untuk bekerja": 1.0,
            "untuk mobilitas": 0.0,
        },
        "note": "Tidak punya kendaraan menunjukkan aset/mobilitas lebih terbatas.",
    },
    "jumlah kenderaan": {
        "score_group": "skor_aset_kendaraan",
        "max": 2.0,
        "type": "numeric_jumlah_kendaraan",
        "note": "Jumlah kendaraan lebih sedikit menunjukkan aset lebih rendah.",
    },

    # ── D. Pendidikan dan pekerjaan ──────────────────────────────────────────
    "pendidikan tertinggi": {
        "score_group": "skor_pendidikan_pekerjaan",
        "max": 3.0,
        "mapping": {
            "sd": 3.0,
            "smp": 2.0,
            "sma": 1.0,
            "smk": 1.0,
            "d3": 0.0,
            "s1": 0.0,
        },
        "note": "Pendidikan lebih rendah diberi indikasi kerentanan lebih tinggi.",
    },
    "pekerjaan": {
        "score_group": "skor_pendidikan_pekerjaan",
        "max": 3.0,
        "mapping": {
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
        },
        "note": "Jenis pekerjaan diberi bobot berdasarkan kerentanan pendapatan/pekerjaan.",
    },
}


def skor_listrik(value: Any) -> float:
    try:
        v = float(value)
    except Exception:
        return 0.0

    if v <= 450:
        return 2.0
    if v <= 900:
        return 1.0
    return 0.0


def skor_jumlah_kendaraan(value: Any) -> float:
    try:
        v = int(value)
    except Exception:
        return 0.0

    if v <= 0:
        return 2.0
    if v == 1:
        return 1.0
    return 0.0


def component_score(feature: str, value: Any) -> float:
    rule = SCORE_COMPONENT_RULES[feature]

    if rule.get("type") == "numeric_listrik":
        return skor_listrik(value)

    if rule.get("type") == "numeric_jumlah_kendaraan":
        return skor_jumlah_kendaraan(value)

    return skor_nilai(value, rule.get("mapping", {}), default=0.0)


def get_score_maxima() -> Dict[str, float]:
    maxima = {score: 0.0 for score in SCORE_FEATURES}

    for feature, rule in SCORE_COMPONENT_RULES.items():
        group = rule["score_group"]
        maxima[group] += float(rule["max"])

    return maxima


SCORE_MAXIMA = get_score_maxima()


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — FEATURE ENGINEERING 4 SKOR + DETAIL
# ══════════════════════════════════════════════════════════════════════════════

def add_4_scores_with_details(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Membentuk 4 skor utama dan detail komponen per baris.

    Return:
    - df_score: dataframe asli + 4 kolom skor.
    - detail_df: format long berisi detail tiap komponen skor per pemohon.
    """
    df_score = df_input.copy()
    detail_rows = []

    # Siapkan container skor mentah per baris
    raw_by_score = {
        score: np.zeros(len(df_score), dtype=float)
        for score in SCORE_FEATURES
    }

    for row_pos, (idx, row) in enumerate(df_score.iterrows()):
        for feature, rule in SCORE_COMPONENT_RULES.items():
            group = rule["score_group"]
            value = row.get(feature)
            score_value = component_score(feature, value)

            raw_by_score[group][row_pos] += score_value

            detail_rows.append({
                "row_index": idx,
                "row_position": row_pos,
                "score_feature": group,
                "score_display": SCORE_DISPLAY_NAME.get(group, group),
                "component": feature,
                "input_value": value,
                "component_score": score_value,
                "component_max": float(rule["max"]),
                "component_note": rule.get("note", ""),
            })

    for score in SCORE_FEATURES:
        max_score = SCORE_MAXIMA[score]
        df_score[score] = [
            normalisasi_skor(v, max_score)
            for v in raw_by_score[score]
        ]

        # Simpan juga raw score untuk audit/detail, tetapi TIDAK masuk model.
        df_score[f"{score}_raw"] = raw_by_score[score]
        df_score[f"{score}_max"] = max_score

    detail_df = pd.DataFrame(detail_rows)

    pastikan_tanpa_skor_total(df_score.columns.tolist())
    return df_score, detail_df


def make_score_formula_table() -> pd.DataFrame:
    rows = []
    for score in SCORE_FEATURES:
        components = SCORE_GROUPS[score]
        max_total = SCORE_MAXIMA[score]

        for feature in components:
            rule = SCORE_COMPONENT_RULES[feature]
            rows.append({
                "score_feature": score,
                "score_display": SCORE_DISPLAY_NAME.get(score, score),
                "component": feature,
                "component_max": rule["max"],
                "mapping_or_rule": json.dumps(rule.get("mapping", rule.get("type", "")), ensure_ascii=False),
                "note": rule.get("note", ""),
                "score_max_total": max_total,
                "formula": f"{score} = raw_{score} / {max_total:g} × 100",
            })

    return pd.DataFrame(rows)


def print_score_formulas() -> None:
    sub("Rumus 4 Skor Komposit")

    for score in SCORE_FEATURES:
        print(f"\n  {SCORE_DISPLAY_NAME[score]}")
        print(f"  Kolom fitur model : {score}")
        print(f"  Komponen          : {', '.join(SCORE_GROUPS[score])}")
        print(f"  Maksimum raw      : {SCORE_MAXIMA[score]:g}")
        print(f"  Rumus             : raw_{score} / {SCORE_MAXIMA[score]:g} × 100")

    print("\n  Catatan:")
    print("  - Semakin tinggi skor, semakin tinggi indikasi kerentanan.")
    print("  - Gaji tidak masuk skor dan tidak masuk model.")
    print("  - Raw score dan detail komponen disimpan untuk audit/aplikasi.")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — LOAD DATA DAN VALIDASI
# ══════════════════════════════════════════════════════════════════════════════

def load_dataset() -> pd.DataFrame:
    sep("BAGIAN 1 — LOAD DATASET DAN VALIDASI KOLOM")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    print(f"  Ukuran dataset awal: {df.shape[0]} baris × {df.shape[1]} kolom")

    validate_dataset_columns(df)

    # Normalisasi teks dilakukan sebelum cek konstan agar nilai seperti " Iya "
    # dan "iya" tidak dianggap berbeda. Ya, spasi bisa merusak hidup akademik.
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    # Cleaning kolom konstan.
    constant_cols_detected = detect_constant_columns(df)
    constant_info_rows = []
    if constant_cols_detected:
        print("\n  Kolom konstan terdeteksi dan DIHAPUS sebelum pembentukan skor:")
        for col in constant_cols_detected:
            nilai_unik = df[col].dropna().unique().tolist()
            constant_info_rows.append({
                "kolom": col,
                "n_unique": int(df[col].nunique(dropna=False)),
                "nilai_unik": ", ".join(map(str, nilai_unik)),
                "status": "dihapus karena konstan",
            })
            print(f"    - {col}: {nilai_unik}")

        pd.DataFrame(constant_info_rows).to_csv(
            os.path.join(OUTPUT_DIR, "00_kolom_konstan_dihapus.csv"),
            index=False,
        )
        df = df.drop(columns=constant_cols_detected, errors="ignore")
        print("  [CSV] 00_kolom_konstan_dihapus.csv")
    else:
        print("\n  Tidak ada kolom administrasi konstan yang perlu dihapus.")

    validate_score_grouping()

    # Validasi target
    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan.")

    bad_target = sorted(set(df[TARGET_COL].dropna().unique()) - set(LABEL_MAP.keys()))
    if bad_target:
        raise ValueError(f"Nilai target tidak sesuai LABEL_MAP: {bad_target}")

    if df[TARGET_COL].isna().any():
        raise ValueError("Target memiliki missing value.")

    # Pastikan semua variabel non-gaji masuk skor
    print("\n  Validasi pengelompokan variabel:")
    grouped = []
    for score, comps in SCORE_GROUPS.items():
        grouped.extend(comps)
        print(f"    - {score:<32}: {len(comps)} komponen")

    print(f"\n  Variabel administrasi awal      : {len(ADMIN_FEATURES)}")
    print(f"  Variabel dikecualikan dari skor : {EXCLUDED_FROM_SCORE_AND_MODEL}")
    print(f"  Variabel masuk 4 skor           : {len(grouped)}")
    print(f"  Fitur model final               : {SCORE_FEATURES}")

    return df


def explore_dataset(df: pd.DataFrame) -> None:
    sep("BAGIAN 2 — EKSPLORASI DATA SINGKAT")

    sub("Missing value")
    mv = df.isna().sum()
    if mv.sum() == 0:
        print("  Tidak ada missing value.")
    else:
        print(mv[mv > 0].to_string())

    sub("Duplikasi baris")
    print(f"  Jumlah duplikasi: {df.duplicated().sum()}")

    sub("Distribusi target")
    vc = df[TARGET_COL].value_counts()
    for label, n in vc.items():
        print(f"  {label:<12}: {n:>4} data ({n/len(df)*100:.1f}%)")

    dist_target = vc.rename_axis("kelas").reset_index(name="jumlah")
    dist_target["persentase"] = (dist_target["jumlah"] / len(df) * 100).round(2)
    dist_target.to_csv(os.path.join(OUTPUT_DIR, "01_distribusi_target.csv"), index=False)

    sub("Nilai unik setiap variabel administrasi")
    unique_rows = []
    for col in ADMIN_FEATURES:
        if col not in df.columns:
            unique_rows.append({
                "kolom": col,
                "n_unique": 0,
                "nilai_unik": "",
                "status": "sudah dibuang / tidak aktif",
            })
            continue

        unique_rows.append({
            "kolom": col,
            "n_unique": df[col].nunique(dropna=True),
            "nilai_unik": ", ".join(map(str, df[col].dropna().unique().tolist()[:30])),
            "status": "aktif di data setelah cleaning",
        })
    unique_df = pd.DataFrame(unique_rows)
    unique_df.to_csv(os.path.join(OUTPUT_DIR, "02_nilai_unik_variabel_administrasi.csv"), index=False)
    print(f"  [CSV] 02_nilai_unik_variabel_administrasi.csv")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — VISUALISASI SKOR
# ══════════════════════════════════════════════════════════════════════════════

def plot_target_distribution(df: pd.DataFrame) -> None:
    vc = df[TARGET_COL].value_counts().reindex(["layak", "tidak layak"])
    fig, ax = plt.subplots(figsize=(7, 5))

    labels = ["Layak", "Tidak Layak"]
    values = [vc.get("layak", 0), vc.get("tidak layak", 0)]
    colors = [WARNA["layak"], WARNA["tidak"]]

    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.55)
    ax.set_title("Distribusi Kelas Target", fontweight="bold")
    ax.set_ylabel("Jumlah Data")
    ax.set_ylim(0, max(values) * 1.25)

    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(values) * 0.03,
            f"{v}\n({v/sum(values)*100:.1f}%)",
            ha="center",
            fontweight="bold",
        )

    fig.tight_layout()
    save_fig(fig, "03_distribusi_target.png")


def plot_score_distributions(df_score: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for ax, score in zip(axes, SCORE_FEATURES):
        ax.hist(df_score[score], bins=15, color=WARNA["primer"], edgecolor="white", alpha=0.85)
        ax.set_title(SCORE_DISPLAY_NAME.get(score, score), fontweight="bold")
        ax.set_xlabel("Skor 0–100")
        ax.set_ylabel("Frekuensi")
        ax.axvline(df_score[score].mean(), linestyle="--", linewidth=2, color=WARNA["oranye"])
        ax.text(
            df_score[score].mean(),
            ax.get_ylim()[1] * 0.90,
            f"Mean={df_score[score].mean():.2f}",
            rotation=90,
            va="top",
            ha="right",
            fontsize=8,
            fontweight="bold",
        )

    fig.suptitle("Distribusi 4 Skor Komposit", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "04_distribusi_4_skor_komposit.png")


def plot_scores_by_class(df_score: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    df_layak = df_score[df_score[TARGET_COL] == "layak"]
    df_tidak = df_score[df_score[TARGET_COL] == "tidak layak"]

    for ax, score in zip(axes, SCORE_FEATURES):
        ax.hist(df_layak[score], bins=12, alpha=0.70, color=WARNA["layak"], edgecolor="white", label="Layak")
        ax.hist(df_tidak[score], bins=12, alpha=0.70, color=WARNA["tidak"], edgecolor="white", label="Tidak Layak")
        ax.set_title(SCORE_DISPLAY_NAME.get(score, score), fontweight="bold")
        ax.set_xlabel("Skor 0–100")
        ax.set_ylabel("Frekuensi")
        ax.legend()

    fig.suptitle("Distribusi Skor Komposit per Kelas Target", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "05_distribusi_skor_per_kelas.png")


def plot_feature_importance(fi_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    fi_plot = fi_df.sort_values("importance")

    bars = ax.barh(fi_plot["feature_display"], fi_plot["importance"], edgecolor="white")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Feature Importance Model 4 Skor", fontweight="bold")

    max_v = max(fi_plot["importance"].max(), 1e-6)
    for bar, v in zip(bars, fi_plot["importance"]):
        ax.text(
            v + max_v * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            fontsize=8,
            fontweight="bold",
        )

    fig.tight_layout()
    save_fig(fig, "09_feature_importance_4_skor.png")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — TRAINING DAN EVALUASI MODEL
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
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
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def train_model(df_score: pd.DataFrame) -> Dict[str, Any]:
    sep("BAGIAN 4 — TRAINING MODEL CATBOOST 4 SKOR")

    feature_cols = SCORE_FEATURES.copy()
    cat_features: List[str] = []
    num_features = feature_cols.copy()

    pastikan_tanpa_skor_total(feature_cols)

    X = df_score[feature_cols].copy()
    y = df_score["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    print(f"  Fitur model final : {feature_cols}")
    print(f"  Jumlah fitur      : {len(feature_cols)}")
    print(f"  Cat features      : {cat_features} karena model hanya memakai skor numerik")
    print(f"  Train set         : {len(X_train)} data")
    print(f"  Validasi internal : {len(X_val)} data")
    print(f"  Test set          : {len(X_test)} data")

    pool_train = Pool(X_tr, y_tr, cat_features=cat_features)
    pool_val = Pool(X_val, y_val, cat_features=cat_features)
    pool_train_full = Pool(X_train, y_train, cat_features=cat_features)
    pool_test = Pool(X_test, y_test, cat_features=cat_features)

    sub("Parameter CatBoost")
    for key, value in CB_PARAMS.items():
        print(f"  {key:<25}: {value}")

    sub("Mulai training")
    start = time.time()
    model = CatBoostClassifier(**CB_PARAMS)
    model.fit(pool_train, eval_set=pool_val, plot=False)
    duration = time.time() - start

    best_iter = model.get_best_iteration()
    best_val_f1 = model.get_best_score().get("validation", {}).get("F1", np.nan)

    print(f"\n  Training selesai.")
    print(f"  Durasi          : {duration:.2f} detik")
    print(f"  Tree count      : {model.tree_count_}")
    print(f"  Best iteration  : {best_iter}")
    print(f"  Best val F1     : {best_val_f1:.4f}")

    # Evaluasi train dan test
    y_train_pred = model.predict(pool_train_full)
    y_train_prob = model.predict_proba(pool_train_full)[:, 1]

    y_test_pred = model.predict(pool_test)
    y_test_prob = model.predict_proba(pool_test)[:, 1]

    train_metrics = compute_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_metrics(y_test, y_test_pred, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    sub("Evaluasi Hold-out Test Set")
    print(f"  Accuracy        : {test_metrics['accuracy']:.4f}")
    print(f"  F1 Tidak Layak  : {test_metrics['f1_tidak']:.4f}")
    print(f"  ROC-AUC         : {test_metrics['roc_auc']:.4f}")
    print(f"  Precision Tidak : {test_metrics['precision_tidak']:.4f}")
    print(f"  Recall Tidak    : {test_metrics['recall_tidak']:.4f}")
    print(f"  Confusion Matrix labels [Tidak Layak=0, Layak=1]")
    print(f"    TN={tn} | FP={fp} | FN={fn} | TP={tp}")

    # Classification report
    report = classification_report(
        y_test,
        y_test_pred,
        target_names=["Tidak Layak", "Layak"],
        digits=4,
        zero_division=0,
    )

    with open(os.path.join(OUTPUT_DIR, "08_classification_report_test.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # Simpan metrik
    metrics_row = {
        **{f"train_{k}": v for k, v in train_metrics.items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "best_iteration": best_iter,
        "best_val_f1": best_val_f1,
        "tree_count": model.tree_count_,
        "training_time_sec": duration,
    }
    pd.DataFrame([metrics_row]).round(6).to_csv(
        os.path.join(OUTPUT_DIR, "07_metrik_training_test.csv"),
        index=False,
    )

    # Feature importance
    fi = model.get_feature_importance(pool_test, type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "feature_display": [SCORE_DISPLAY_NAME.get(c, c) for c in feature_cols],
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)

    fi_df.to_csv(os.path.join(OUTPUT_DIR, "09_feature_importance_4_skor.csv"), index=False)
    plot_feature_importance(fi_df)

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    mat = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Tidak", "Pred Layak"])
    ax.set_yticklabels(["Aktual Tidak", "Aktual Layak"])
    ax.set_title("Confusion Matrix Test Set", fontweight="bold")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=13, fontweight="bold")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    save_fig(fig, "08_confusion_matrix_test.png")

    # Plot training curve
    try:
        evals = model.get_evals_result()
        val_f1 = evals.get("validation", {}).get("F1", [])
        learn_f1 = evals.get("learn", {}).get("F1", [])

        if val_f1:
            fig, ax = plt.subplots(figsize=(11, 5))
            x_axis = np.arange(1, len(val_f1) + 1)

            if learn_f1:
                ax.plot(x_axis, learn_f1, label="F1 Train", linewidth=2)
            ax.plot(x_axis, val_f1, label="F1 Validasi", linewidth=2)

            if best_iter is not None and best_iter >= 0:
                ax.axvline(best_iter + 1, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label=f"Best Iter {best_iter+1}")

            ax.set_title("Kurva Training CatBoost 4 Skor", fontweight="bold")
            ax.set_xlabel("Iterasi")
            ax.set_ylabel("F1-score")
            ax.legend()
            fig.tight_layout()
            save_fig(fig, "06_kurva_training_f1.png")
    except Exception as e:
        print(f"  [INFO] Kurva training dilewati: {e}")

    return {
        "model": model,
        "feature_cols": feature_cols,
        "cat_features": cat_features,
        "num_features": num_features,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_tr": X_tr,
        "X_val": X_val,
        "y_tr": y_tr,
        "y_val": y_val,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "feature_importance": fi_df,
        "best_iteration": best_iter,
        "best_val_f1": best_val_f1,
        "training_time_sec": duration,
    }


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — K-FOLD VALIDATION OPSIONAL DALAM TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def run_kfold_validation(df_score: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    sep("BAGIAN 5 — K-FOLD VALIDATION 4 SKOR")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    rows = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train,
            y_train,
            test_size=VAL_SIZE_FROM_TRAIN,
            random_state=RANDOM_STATE + fold,
            stratify=y_train,
        )

        pool_tr = Pool(X_tr, y_tr)
        pool_val = Pool(X_val, y_val)
        pool_test = Pool(X_test, y_test)

        params = CB_PARAMS.copy()
        params["verbose"] = False
        params["random_seed"] = RANDOM_STATE + fold

        model = CatBoostClassifier(**params)
        model.fit(pool_tr, eval_set=pool_val, plot=False)

        y_pred = model.predict(pool_test)
        y_prob = model.predict_proba(pool_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_prob)
        metrics["fold"] = fold
        metrics["best_iteration"] = model.get_best_iteration()
        rows.append(metrics)

        print(
            f"  Fold {fold}: "
            f"Acc={metrics['accuracy']:.4f} | "
            f"F1 Tidak={metrics['f1_tidak']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    df_kfold = pd.DataFrame(rows)
    df_kfold.to_csv(os.path.join(OUTPUT_DIR, "10_kfold_detail.csv"), index=False)

    agg_rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        agg_rows.append({
            "metric": metric,
            "mean": df_kfold[metric].mean(),
            "std": df_kfold[metric].std(),
            "min": df_kfold[metric].min(),
            "max": df_kfold[metric].max(),
        })

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(os.path.join(OUTPUT_DIR, "10_kfold_agregat.csv"), index=False)

    print("\n  Ringkasan K-Fold:")
    for _, row in df_agg.iterrows():
        print(f"  {row['metric']:<18}: {row['mean']:.4f} ± {row['std']:.4f}")

    return df_agg


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — SIMPAN MODEL DAN METADATA
# ══════════════════════════════════════════════════════════════════════════════

def save_model_and_metadata(
    df_raw: pd.DataFrame,
    df_score: pd.DataFrame,
    score_detail_df: pd.DataFrame,
    formula_df: pd.DataFrame,
    train_result: Dict[str, Any],
    kfold_agg: pd.DataFrame,
) -> None:
    sep("BAGIAN 6 — SIMPAN MODEL, METADATA, DAN ARTEFAK")

    model = train_result["model"]
    feature_cols = train_result["feature_cols"]
    cat_features = train_result["cat_features"]
    num_features = train_result["num_features"]

    model_path_archive = os.path.join(OUTPUT_DIR, "catboost_model_4skor_detail.cbm")
    model_path_final = os.path.join(MODEL_DIR, "catboost_final.cbm")

    model.save_model(model_path_archive)
    model.save_model(model_path_final)

    print(f"  [MODEL] Arsip training -> {model_path_archive}")
    print(f"  [MODEL] Final app.py   -> {model_path_final}")

    # Simpan dataframe skor final untuk audit
    score_cols_extra = []
    for score in SCORE_FEATURES:
        score_cols_extra.extend([score, f"{score}_raw", f"{score}_max"])

    audit_cols = [c for c in ADMIN_FEATURES + [TARGET_COL, "target"] + score_cols_extra if c in df_score.columns]
    df_score[audit_cols].to_csv(os.path.join(OUTPUT_DIR, "03_dataset_dengan_4_skor_detail.csv"), index=False)

    score_detail_df.to_csv(os.path.join(OUTPUT_DIR, "04_detail_komponen_skor_long.csv"), index=False)
    formula_df.to_csv(os.path.join(OUTPUT_DIR, "04_formula_dan_mapping_skor.csv"), index=False)

    fitur_final_df = pd.DataFrame({
        "urutan": range(1, len(feature_cols) + 1),
        "fitur": feature_cols,
        "nama_tampil": [SCORE_DISPLAY_NAME.get(c, c) for c in feature_cols],
        "tipe": ["numerik/skor"] * len(feature_cols),
        "keterangan": [
            "Fitur model hasil pengelompokan variabel administrasi ke indikator komposit."
            for _ in feature_cols
        ],
    })
    fitur_final_df.to_csv(os.path.join(OUTPUT_DIR, "11_fitur_final_4_skor.csv"), index=False)

    meta = {
        "model_variant": "CatBoost 4 Skor Komposit Detail Setelah Cleaning Konstan Tanpa Gaji",
        "model_concept": (
            "Variabel administrasi dibersihkan terlebih dahulu. Kolom konstan dan gaji "
            "tidak masuk skor/model. Variabel aktif lain dikelompokkan ke dalam "
            "4 skor komposit. Model hanya memakai 4 skor tersebut sebagai fitur."
        ),
        "feature_cols": feature_cols,
        "cat_features": cat_features,
        "num_features": num_features,
        "score_features": SCORE_FEATURES,
        "score_display_name": SCORE_DISPLAY_NAME,
        "score_groups": SCORE_GROUPS,
        "score_component_rules": SCORE_COMPONENT_RULES,
        "score_maxima": SCORE_MAXIMA,
        "admin_features": ADMIN_FEATURES,
        "excluded_from_score_and_model": EXCLUDED_FROM_SCORE_AND_MODEL,
        "target_col": TARGET_COL,
        "label_map": LABEL_MAP,
        "label_inv": LABEL_INV,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "val_size_from_train": VAL_SIZE_FROM_TRAIN,
        "cb_params": CB_PARAMS,
        "n_total": int(len(df_score)),
        "n_layak": int((df_score["target"] == 1).sum()),
        "n_tidak": int((df_score["target"] == 0).sum()),
        "best_iteration": train_result["best_iteration"],
        "best_val_f1": float(train_result["best_val_f1"]),
        "training_time_sec": float(train_result["training_time_sec"]),
        "test_metrics": train_result["test_metrics"],
        "train_metrics": train_result["train_metrics"],
        "confusion": train_result["confusion"],
        "kfold_summary": kfold_agg.to_dict(orient="records"),
        "X_train": train_result["X_train"],
        "X_test": train_result["X_test"],
        "y_train": train_result["y_train"],
        "y_test": train_result["y_test"],
        "note_for_app": (
            "Untuk prediksi aplikasi, input administrasi dihitung dulu menjadi 4 skor "
            "dengan score_component_rules, lalu hanya 4 skor tersebut dikirim ke model."
        ),
    }

    meta_path_archive = os.path.join(OUTPUT_DIR, "pipeline_meta_4skor_detail.pkl")
    meta_path_final = os.path.join(MODEL_DIR, "model_metadata.pkl")

    joblib.dump(meta, meta_path_archive)
    joblib.dump(meta, meta_path_final)

    print(f"  [META] Arsip training -> {meta_path_archive}")
    print(f"  [META] Final app.py   -> {meta_path_final}")

    # Simpan metadata JSON ringan tanpa dataframe besar
    meta_json = {
        k: v for k, v in meta.items()
        if k not in ["X_train", "X_test", "y_train", "y_test"]
    }
    with open(os.path.join(OUTPUT_DIR, "12_metadata_ringkas_4skor.json"), "w", encoding="utf-8") as f:
        json.dump(meta_json, f, ensure_ascii=False, indent=4, default=str)

    print(f"  [JSON] 12_metadata_ringkas_4skor.json")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════

def write_final_summary(
    df_score: pd.DataFrame,
    train_result: Dict[str, Any],
    kfold_agg: pd.DataFrame,
) -> None:
    sep("RINGKASAN AKHIR TRAINING 4 SKOR DETAIL")

    m = train_result["test_metrics"]
    cm = train_result["confusion"]

    lines = []
    lines.append("RINGKASAN AKHIR — TRAINING FORMAT BARU 4 SKOR DETAIL")
    lines.append("=" * 78)
    lines.append("")
    lines.append("A. KONSEP MODEL")
    lines.append("-" * 78)
    lines.append("Model final hanya menggunakan 4 fitur skor komposit:")
    for score in SCORE_FEATURES:
        lines.append(f"- {score} ({SCORE_DISPLAY_NAME[score]})")
    lines.append("")
    lines.append("Cleaning dilakukan terlebih dahulu. Variabel konstan dan gaji tidak masuk model/skor.")
    lines.append("Gaji tidak digunakan dalam skor maupun model karena berisiko leakage tinggi.")
    lines.append("Atap dan mampu beli baju 2x setahun digunakan sebagai komponen skor setelah cleaning.")
    lines.append("skor_kerentanan_total tidak dibuat dan tidak digunakan.")
    lines.append("")
    lines.append("B. RUMUS SKOR")
    lines.append("-" * 78)
    for score in SCORE_FEATURES:
        lines.append(f"{score}:")
        lines.append(f"  Komponen : {', '.join(SCORE_GROUPS[score])}")
        lines.append(f"  Maksimum : {SCORE_MAXIMA[score]:g}")
        lines.append(f"  Rumus    : raw_{score} / {SCORE_MAXIMA[score]:g} × 100")
    lines.append("")
    lines.append("C. DATASET")
    lines.append("-" * 78)
    lines.append(f"Total data           : {len(df_score)}")
    lines.append(f"Kelas Layak          : {(df_score['target'] == 1).sum()} data")
    lines.append(f"Kelas Tidak Layak    : {(df_score['target'] == 0).sum()} data")
    lines.append(f"Fitur model          : {len(SCORE_FEATURES)} skor")
    lines.append("")
    lines.append("D. HASIL TEST SET")
    lines.append("-" * 78)
    lines.append(f"Accuracy             : {m['accuracy']:.4f}")
    lines.append(f"F1 Tidak Layak       : {m['f1_tidak']:.4f}")
    lines.append(f"ROC-AUC              : {m['roc_auc']:.4f}")
    lines.append(f"Precision Tidak      : {m['precision_tidak']:.4f}")
    lines.append(f"Recall Tidak         : {m['recall_tidak']:.4f}")
    lines.append(f"Confusion Matrix     : TN={cm['TN']} | FP={cm['FP']} | FN={cm['FN']} | TP={cm['TP']}")
    lines.append("")
    lines.append("E. HASIL K-FOLD")
    lines.append("-" * 78)
    for _, row in kfold_agg.iterrows():
        lines.append(f"{row['metric']:<20}: {row['mean']:.4f} ± {row['std']:.4f}")
    lines.append("")
    lines.append("F. CATATAN METODOLOGIS")
    lines.append("-" * 78)
    lines.append("1. Model ini lebih mudah dijelaskan karena seluruh input prediksi berupa indikator.")
    lines.append("2. Detail penyusun tiap skor disimpan agar dapat ditampilkan di aplikasi.")
    lines.append("3. Jika performa turun dibanding model 16 fitur + 4 skor, itu wajar karena detail mentah tidak dipakai langsung.")
    lines.append("4. Model ini lebih sesuai dengan pendekatan pembimbing: pengelompokan dilakukan sejak awal.")
    lines.append("5. Keputusan final tetap harus dibandingkan dengan evaluasi, robustness, SHAP, dan ablation versi baru.")
    lines.append("")
    lines.append("G. OUTPUT")
    lines.append("-" * 78)
    lines.append("- models/catboost_final.cbm")
    lines.append("- models/model_metadata.pkl")
    lines.append("- outputs/training_4skor_detail/03_dataset_dengan_4_skor_detail.csv")
    lines.append("- outputs/training_4skor_detail/04_detail_komponen_skor_long.csv")
    lines.append("- outputs/training_4skor_detail/04_formula_dan_mapping_skor.csv")
    lines.append("- outputs/training_4skor_detail/07_metrik_training_test.csv")
    lines.append("- outputs/training_4skor_detail/10_kfold_agregat.csv")
    lines.append("")

    text = "\n".join(lines)
    print(text)

    path = os.path.join(OUTPUT_DIR, "13_ringkasan_akhir_training_4skor_detail.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\n  [TXT] Ringkasan disimpan -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 11 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start_all = time.time()

    sep("MULAI TRAINING FORMAT BARU — 4 SKOR DETAIL TANPA GAJI")

    df_raw = load_dataset()
    explore_dataset(df_raw)

    sep("BAGIAN 3 — FEATURE ENGINEERING 4 SKOR DETAIL")
    print_score_formulas()

    df_score, score_detail_df = add_4_scores_with_details(df_raw)

    # Encode target setelah skor selesai
    df_score["target"] = df_score[TARGET_COL].map(LABEL_MAP)

    # Simpan formula/mapping
    formula_df = make_score_formula_table()

    sub("Statistik 4 Skor")
    for score in SCORE_FEATURES:
        print(
            f"  {score:<32} | "
            f"min={df_score[score].min():>6.2f} | "
            f"mean={df_score[score].mean():>6.2f} | "
            f"max={df_score[score].max():>6.2f} | "
            f"max teoritis={SCORE_MAXIMA[score]:g}"
        )

    df_score[SCORE_FEATURES].describe().round(4).to_csv(
        os.path.join(OUTPUT_DIR, "03_statistik_4_skor.csv")
    )
    print("  [CSV] 03_statistik_4_skor.csv")

    # Visualisasi
    plot_target_distribution(df_score)
    plot_score_distributions(df_score)
    plot_scores_by_class(df_score)

    # Training
    train_result = train_model(df_score)

    # KFold
    kfold_agg = run_kfold_validation(df_score, n_splits=5)

    # Simpan semua
    save_model_and_metadata(
        df_raw=df_raw,
        df_score=df_score,
        score_detail_df=score_detail_df,
        formula_df=formula_df,
        train_result=train_result,
        kfold_agg=kfold_agg,
    )

    # Ringkasan
    write_final_summary(df_score, train_result, kfold_agg)

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Model final   : {os.path.join(MODEL_DIR, 'catboost_final.cbm')}")
    print(f"  Metadata final: {os.path.join(MODEL_DIR, 'model_metadata.pkl')}")
    print(f"  Durasi total  : {time.time() - start_all:.1f} detik")
    print("\n  Langkah berikutnya:")
    print("  1. Jalankan evaluasi_validasi_model.py versi baru khusus 4 skor.")
    print("  2. Jalankan pengujian_robustness_model.py versi baru khusus 4 skor.")
    print("  3. Jalankan interpretasi_shap.py versi baru khusus 4 skor.")
    print("  4. Update app.py agar menghitung 4 skor + detail komponennya sebelum prediksi.")


if __name__ == "__main__":
    main()
