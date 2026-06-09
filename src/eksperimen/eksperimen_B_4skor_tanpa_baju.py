"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             eksperimen_B_4skor_tanpa_baju.py                                ║
║  Eksperimen B: Model 4 Skor Komposit TANPA "mampu beli baju 2x setahun"      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Isi file ini sudah lengkap dalam 1 script:                                  ║
║  1. Load dataset                                                             ║
║  2. Cleaning kolom konstan                                                   ║
║  3. Pembentukan 4 skor komposit                                              ║
║  4. Training CatBoost                                                        ║
║  5. Evaluasi hold-out test set                                               ║
║  6. Train-test gap / overfitting check                                       ║
║  7. K-Fold validation                                                        ║
║  8. Multi-random-state robustness                                            ║
║  9. Feature importance dan permutation importance                            ║
║ 10. Leakage audit: one-node tree, correlation, mutual information            ║
║ 11. Audit komponen penyusun skor                                             ║
║ 12. Ringkasan akhir otomatis                                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan dari root project:                                                 ║
║      python src/eksperimen_B_4skor_tanpa_baju.py                             ║
║                                                                            ║
║  Output:                                                                     ║
║      outputs/eksperimen_B_4skor_tanpa_baju/                                  ║
║                                                                            ║
║  Catatan metodologis:                                                        ║
║  - gaji tidak digunakan karena risiko leakage tinggi.                        ║
║  - gaji untuk makan dan anggota keluarga penerima beasiswa dibuang jika      ║
║    konstan.                                                                  ║
║  - mampu beli baju 2x setahun TIDAK masuk skor/model pada eksperimen ini.    ║
║  - atap tetap masuk ke skor kondisi hunian sebagai indikator rumah.          ║
║  - Model hanya memakai 4 fitur skor, bukan fitur mentah.                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT DAN KONFIGURASI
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


# ── Direktori project ────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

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

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "eksperimen_B_4skor_tanpa_baju")
MODEL_DIR = os.path.join(OUTPUT_DIR, "candidate_model")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Dataset dan target ───────────────────────────────────────────────────────
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20

# Kalau True, script akan menimpa models/catboost_final.cbm.
# Untuk eksperimen, biarkan False. Jangan hancurkan model final seperti orang
# menimpa file skripsi dengan "final_beneran_fix2.docx".
SAVE_AS_FINAL_MODEL = False


# ── Daftar variabel administrasi awal ────────────────────────────────────────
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

# Variabel yang tidak dipakai skor/model dalam eksperimen B.
EXCLUDED_FROM_SCORE_AND_MODEL = [
    "gaji",                         # leakage tinggi
    "gaji untuk makan",             # konstan di dataset saat ini
    "anggota keluarga penerima beasiswa",  # konstan di dataset saat ini
    "mampu beli baju 2x setahun",   # sengaja dihapus dalam eksperimen B
]

CONSTANT_COLS_EXPECTED = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]

# Fitur model final eksperimen B.
SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

SCORE_DISPLAY_NAME = {
    "skor_kondisi_hunian": "Indikator Kondisi Hunian",
    "skor_kemampuan_dasar": "Indikator Kemampuan Dasar",
    "skor_aset_kendaraan": "Indikator Aset Kendaraan",
    "skor_pendidikan_pekerjaan": "Indikator Pendidikan dan Pekerjaan",
}


# ── Pengelompokan skor eksperimen B ──────────────────────────────────────────
# Catatan penting:
# "mampu beli baju 2x setahun" sengaja tidak dimasukkan.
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


# ── Parameter CatBoost ───────────────────────────────────────────────────────
# Karena fitur model hanya 4 skor numerik, parameter dibuat konservatif.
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
    "verbose": False,
}


# ── Konfigurasi validasi tambahan ────────────────────────────────────────────
N_SPLITS_KFOLD = 5
MULTI_RS = list(range(1, 31))  # ubah ke range(1, 101) jika mau 100 random state


# ── Warna plot ───────────────────────────────────────────────────────────────
WARNA = {
    "layak": "#27ae60",
    "tidak": "#e74c3c",
    "primer": "#2980b9",
    "sekunder": "#8e44ad",
    "oranye": "#e67e22",
    "abu": "#7f8c8d",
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
# BAGIAN 2 — UTILITAS
# ══════════════════════════════════════════════════════════════════════════════

def sep(title: str, width: int = 82) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 76) -> None:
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


def safe_roc_auc(y_true, y_prob) -> float:
    try:
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


def fmt4(v: Any) -> str:
    try:
        if pd.isna(v):
            return "-"
        return f"{float(v):.4f}"
    except Exception:
        return "-"


def encode_series_for_audit(s: pd.Series) -> pd.Series:
    if str(s.dtype) in ("object", "string", "category"):
        return s.astype(str).fillna("__missing__").astype("category").cat.codes
    return pd.to_numeric(s, errors="coerce").fillna(-999)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — ATURAN SKOR EKSPERIMEN B
# ══════════════════════════════════════════════════════════════════════════════

# Semakin tinggi skor, semakin tinggi indikasi kerentanan sosial-ekonomi.
# "mampu beli baju 2x setahun" tidak ada di rules karena eksperimen B menghapusnya.
SCORE_COMPONENT_RULES = {
    # A. Kondisi hunian
    "tempat tinggal": {
        "score_group": "skor_kondisi_hunian",
        "max": 3.0,
        "mapping": {
            "menumpang": 3.0,
            "menyewa": 2.0,
            "milik sendiri": 0.0,
        },
        "note": "Status tempat tinggal lebih rentan jika menumpang/menyewa.",
    },
    "atap": {
        "score_group": "skor_kondisi_hunian",
        "max": 2.0,
        "mapping": {
            "seng kualitas rendah": 2.0,
            "seng kualitas baik": 0.0,
        },
        "note": "Atap masuk sebagai komponen kondisi hunian, bukan fitur mentah.",
    },
    "dinding": {
        "score_group": "skor_kondisi_hunian",
        "max": 3.0,
        "mapping": {
            "kayu": 3.0,
            "tembok kualitas rendah": 2.0,
            "tembok kualitas baik": 0.0,
        },
        "note": "Kualitas dinding menggambarkan kondisi fisik hunian.",
    },
    "dinding keseluruhan": {
        "score_group": "skor_kondisi_hunian",
        "max": 1.0,
        "mapping": {
            "plester": 1.0,
            "beton": 0.0,
        },
        "note": "Dinding plester diberi indikasi lebih rentan dibanding beton.",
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

    # B. Kemampuan dasar, TANPA mampu beli baju 2x setahun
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

    # C. Aset kendaraan
    "punya mobil": {
        "score_group": "skor_aset_kendaraan",
        "max": 2.0,
        "mapping": {
            "tidak": 2.0,
            "iya": 0.0,
        },
        "note": "Tidak memiliki mobil menunjukkan aset lebih rendah.",
    },
    "punya motor": {
        "score_group": "skor_aset_kendaraan",
        "max": 1.0,
        "mapping": {
            "tidak": 1.0,
            "iya": 0.0,
        },
        "note": "Tidak memiliki motor menunjukkan aset lebih rendah.",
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

    # D. Pendidikan dan pekerjaan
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
        "note": "Jenis pekerjaan diberi bobot berdasarkan kerentanan pekerjaan.",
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
        maxima[rule["score_group"]] += float(rule["max"])

    return maxima


SCORE_MAXIMA = get_score_maxima()


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LOAD, CLEANING, DAN PEMBENTUKAN SKOR
# ══════════════════════════════════════════════════════════════════════════════

def validate_score_grouping() -> None:
    grouped = []
    for features in SCORE_GROUPS.values():
        grouped.extend(features)

    grouped_set = set(grouped)
    rules_set = set(SCORE_COMPONENT_RULES.keys())

    if grouped_set != rules_set:
        missing_in_rules = sorted(grouped_set - rules_set)
        missing_in_groups = sorted(rules_set - grouped_set)
        raise RuntimeError(
            f"Ketidaksesuaian SCORE_GROUPS dan SCORE_COMPONENT_RULES.\n"
            f"Missing in rules: {missing_in_rules}\n"
            f"Missing in groups: {missing_in_groups}"
        )

    duplicate = sorted([x for x in grouped if grouped.count(x) > 1])
    if duplicate:
        raise RuntimeError("Ada variabel duplikat di SCORE_GROUPS: " + str(sorted(set(duplicate))))

    # Pastikan baju memang tidak masuk.
    if "mampu beli baju 2x setahun" in grouped_set:
        raise RuntimeError("Eksperimen B salah: 'mampu beli baju 2x setahun' masih masuk skor.")


def detect_constant_columns(df: pd.DataFrame) -> List[str]:
    constants = []
    for col in ADMIN_FEATURES:
        if col not in df.columns:
            continue
        if col == TARGET_COL:
            continue
        if df[col].nunique(dropna=False) <= 1:
            constants.append(col)
    return constants


def load_and_prepare_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 1 — LOAD DATASET, CLEANING, DAN PEMBENTUKAN 4 SKOR")

    validate_score_grouping()

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df_raw = pd.read_excel(data_path)
    print(f"  Ukuran awal: {df_raw.shape[0]} baris × {df_raw.shape[1]} kolom")

    required_cols = ADMIN_FEATURES + [TARGET_COL]
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing))

    # Normalisasi teks.
    for col in df_raw.select_dtypes(include=["object"]).columns:
        df_raw[col] = df_raw[col].apply(normalisasi_teks)

    # Cek missing.
    mv = df_raw.isna().sum()
    mv_rows = mv[mv > 0].reset_index()
    mv_rows.columns = ["kolom", "jumlah_missing"] if not mv_rows.empty else ["kolom", "jumlah_missing"]
    mv_rows.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

    if mv.sum() == 0:
        print("  Missing value: tidak ada.")
    else:
        print("  Missing value ditemukan. Detail disimpan ke 01_missing_value.csv")

    # Cek duplikasi.
    dup_count = int(df_raw.duplicated().sum())
    pd.DataFrame([{"jumlah_duplikasi": dup_count}]).to_csv(
        os.path.join(OUTPUT_DIR, "02_duplikasi.csv"),
        index=False,
    )
    print(f"  Duplikasi baris: {dup_count}")

    # Cleaning kolom konstan.
    constant_cols = detect_constant_columns(df_raw)
    constant_rows = []
    if constant_cols:
        print("\n  Kolom konstan terdeteksi dan dikeluarkan dari data aktif:")
        for col in constant_cols:
            val = df_raw[col].dropna().unique().tolist()
            print(f"    - {col}: {val}")
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, val)),
                "status": "dikeluarkan sebelum skor/model",
            })
    else:
        print("\n  Tidak ada kolom konstan.")

    pd.DataFrame(constant_rows).to_csv(
        os.path.join(OUTPUT_DIR, "03_kolom_konstan_dihapus.csv"),
        index=False,
    )

    # Drop kolom konstan, tetapi df_raw tetap disimpan untuk audit.
    df_clean = df_raw.drop(columns=constant_cols, errors="ignore").copy()

    # Encode target.
    df_clean["target"] = df_clean[TARGET_COL].map(LABEL_MAP)
    if df_clean["target"].isna().any():
        bad = df_clean.loc[df_clean["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Nilai target tidak sesuai LABEL_MAP: {bad}")

    # Bentuk skor.
    df_score, detail_df = add_4_scores_with_details(df_clean)

    # Simpan dataset dengan skor.
    extra_score_cols = []
    for score in SCORE_FEATURES:
        extra_score_cols.extend([score, f"{score}_raw", f"{score}_max"])

    audit_cols = [c for c in ADMIN_FEATURES + [TARGET_COL, "target"] + extra_score_cols if c in df_score.columns]
    df_score[audit_cols].to_csv(
        os.path.join(OUTPUT_DIR, "04_dataset_dengan_4_skor_tanpa_baju.csv"),
        index=False,
    )

    detail_df.to_csv(
        os.path.join(OUTPUT_DIR, "05_detail_komponen_skor_tanpa_baju.csv"),
        index=False,
    )

    # Statistik skor.
    df_score[SCORE_FEATURES].describe().round(4).to_csv(
        os.path.join(OUTPUT_DIR, "06_statistik_4_skor_tanpa_baju.csv")
    )

    print(f"\n  Fitur model eksperimen B: {SCORE_FEATURES}")
    print("  Maksimum skor:")
    for score in SCORE_FEATURES:
        print(f"    - {score:<32}: {SCORE_MAXIMA[score]:g}")

    print("\n  [CSV] 04_dataset_dengan_4_skor_tanpa_baju.csv")
    print("  [CSV] 05_detail_komponen_skor_tanpa_baju.csv")
    print("  [CSV] 06_statistik_4_skor_tanpa_baju.csv")

    return df_raw, df_score, detail_df


def add_4_scores_with_details(df_input: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_score = df_input.copy()

    raw_by_score = {
        score: np.zeros(len(df_score), dtype=float)
        for score in SCORE_FEATURES
    }

    detail_rows = []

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
        df_score[f"{score}_raw"] = raw_by_score[score]
        df_score[f"{score}_max"] = max_score

    return df_score, pd.DataFrame(detail_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — METRIK DAN TRAINING HELPER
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
        "roc_auc": safe_roc_auc(y_true, y_prob),
    }


def fit_model_once(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = RANDOM_STATE,
    verbose: bool = False,
) -> CatBoostClassifier:
    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = 50 if verbose else False

    model = CatBoostClassifier(**params)
    model.fit(
        Pool(X_tr, y_tr),
        eval_set=Pool(X_val, y_val),
        plot=False,
    )
    return model


def train_holdout(df_score: pd.DataFrame) -> Dict[str, Any]:
    sep("BAGIAN 2 — TRAINING HOLD-OUT TEST SET")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    print(f"  Total data       : {len(df_score)}")
    print(f"  Train            : {len(X_train)}")
    print(f"  Validasi internal: {len(X_val)}")
    print(f"  Test             : {len(X_test)}")
    print(f"  Fitur model      : {SCORE_FEATURES}")

    sub("Training CatBoost")
    start = time.time()
    model = fit_model_once(X_tr, y_tr, X_val, y_val, RANDOM_STATE, verbose=True)
    duration = time.time() - start

    print(f"\n  Training selesai dalam {duration:.2f} detik.")
    print(f"  Best iteration : {model.get_best_iteration()}")
    print(f"  Tree count     : {getattr(model, 'tree_count_', None)}")

    # Evaluasi train dan test.
    train_pool = Pool(X_train, y_train)
    test_pool = Pool(X_test, y_test)

    y_train_pred = model.predict(train_pool)
    y_train_prob = model.predict_proba(train_pool)[:, 1]

    y_test_pred = model.predict(test_pool)
    y_test_prob = model.predict_proba(test_pool)[:, 1]

    train_m = compute_metrics(y_train, y_train_pred, y_train_prob)
    test_m = compute_metrics(y_test, y_test_pred, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    sub("Hasil Test Set")
    print(f"  Accuracy        : {test_m['accuracy']:.4f}")
    print(f"  F1 Tidak Layak  : {test_m['f1_tidak']:.4f}")
    print(f"  ROC-AUC         : {test_m['roc_auc']:.4f}")
    print(f"  Precision Tidak : {test_m['precision_tidak']:.4f}")
    print(f"  Recall Tidak    : {test_m['recall_tidak']:.4f}")
    print(f"  Confusion Matrix: TN={tn} | FP={fp} | FN={fn} | TP={tp}")

    metrics_row = {
        **{f"train_{k}": v for k, v in train_m.items()},
        **{f"test_{k}": v for k, v in test_m.items()},
        "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
        "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
        "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "best_iteration": model.get_best_iteration(),
        "tree_count": getattr(model, "tree_count_", None),
        "training_time_sec": duration,
    }

    pd.DataFrame([metrics_row]).to_csv(
        os.path.join(OUTPUT_DIR, "07_metrik_holdout_test.csv"),
        index=False,
    )

    report = classification_report(
        y_test,
        y_test_pred,
        target_names=["Tidak Layak", "Layak"],
        digits=4,
        zero_division=0,
    )

    with open(os.path.join(OUTPUT_DIR, "08_classification_report_holdout.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # Confusion matrix plot.
    fig, ax = plt.subplots(figsize=(6, 5))
    mat = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Tidak", "Pred Layak"])
    ax.set_yticklabels(["Aktual Tidak", "Aktual Layak"])
    ax.set_title("Confusion Matrix — Eksperimen B", fontweight="bold")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=13, fontweight="bold")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    save_fig(fig, "08_confusion_matrix_holdout.png")

    # Feature importance.
    fi = model.get_feature_importance(test_pool, type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "feature": SCORE_FEATURES,
        "feature_display": [SCORE_DISPLAY_NAME.get(c, c) for c in SCORE_FEATURES],
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)

    fi_df.to_csv(os.path.join(OUTPUT_DIR, "09_feature_importance_4skor_tanpa_baju.csv"), index=False)
    plot_feature_importance(fi_df, "09_feature_importance_4skor_tanpa_baju.png")

    # Kurva training F1.
    try:
        evals = model.get_evals_result()
        val_f1 = evals.get("validation", {}).get("F1", [])
        train_f1 = evals.get("learn", {}).get("F1", [])

        if val_f1:
            fig, ax = plt.subplots(figsize=(11, 5))
            x_axis = np.arange(1, len(val_f1) + 1)
            if train_f1:
                ax.plot(x_axis, train_f1, label="F1 Train", linewidth=2)
            ax.plot(x_axis, val_f1, label="F1 Validasi", linewidth=2)
            best_iter = model.get_best_iteration()
            if best_iter is not None and best_iter >= 0:
                ax.axvline(best_iter + 1, linestyle="--", color=WARNA["tidak"], label=f"Best Iter {best_iter + 1}")
            ax.set_title("Kurva Training F1 — Eksperimen B", fontweight="bold")
            ax.set_xlabel("Iterasi")
            ax.set_ylabel("F1-score")
            ax.set_ylim(0, 1.05)
            ax.legend()
            fig.tight_layout()
            save_fig(fig, "10_kurva_training_f1.png")
    except Exception as e:
        print(f"  [INFO] Kurva training dilewati: {e}")

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_metrics": train_m,
        "test_metrics": test_m,
        "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "feature_importance": fi_df,
        "metrics_row": metrics_row,
    }


def plot_feature_importance(fi_df: pd.DataFrame, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    plot = fi_df.sort_values("importance")

    ax.barh(plot["feature_display"], plot["importance"], edgecolor="white")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Feature Importance — Eksperimen B 4 Skor Tanpa Baju", fontweight="bold")

    max_v = max(plot["importance"].max(), 1e-6)
    for y, v in enumerate(plot["importance"]):
        ax.text(v + max_v * 0.01, y, f"{v:.4f}", va="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, filename)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — EVALUASI TAMBAHAN: GAP, K-FOLD, ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════════════

def write_train_test_gap(train_result: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 3 — TRAIN VS TEST GAP / OVERFITTING CHECK")

    rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        train_v = train_result["train_metrics"][metric]
        test_v = train_result["test_metrics"][metric]
        gap = abs(train_v - test_v)

        rows.append({
            "metric": metric,
            "train": train_v,
            "test": test_v,
            "gap_abs": gap,
            "status": (
                "AMAN" if gap <= 0.05 else
                "WASPADA" if gap <= 0.10 else
                "INDIKASI OVERFITTING"
            ),
        })

    gap_df = pd.DataFrame(rows)
    gap_df.to_csv(os.path.join(OUTPUT_DIR, "11_train_test_gap.csv"), index=False)

    print(gap_df.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(gap_df))
    w = 0.35
    ax.bar(x - w / 2, gap_df["train"], width=w, label="Train", edgecolor="white")
    ax.bar(x + w / 2, gap_df["test"], width=w, label="Test", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(gap_df["metric"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Train vs Test Gap — Eksperimen B", fontweight="bold")
    ax.legend()

    for i, row in gap_df.iterrows():
        ax.text(i, max(row["train"], row["test"]) + 0.02, f"gap={row['gap_abs']:.3f}",
                ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "11_train_test_gap.png")

    return gap_df


def run_kfold(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 4 — K-FOLD VALIDATION")

    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    skf = StratifiedKFold(n_splits=N_SPLITS_KFOLD, shuffle=True, random_state=RANDOM_STATE)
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

        model = fit_model_once(X_tr, y_tr, X_val, y_val, random_state=RANDOM_STATE + fold)

        y_pred = model.predict(Pool(X_test, y_test))
        y_prob = model.predict_proba(Pool(X_test, y_test))[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_prob)

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        row = {
            "fold": fold,
            **metrics,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "best_iteration": model.get_best_iteration(),
        }
        rows.append(row)

        print(
            f"  Fold {fold}: "
            f"Acc={metrics['accuracy']:.4f} | "
            f"F1 Tidak={metrics['f1_tidak']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(OUTPUT_DIR, "12_kfold_detail.csv"), index=False)

    agg_rows = []
    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        agg_rows.append({
            "metric": metric,
            "mean": detail[metric].mean(),
            "std": detail[metric].std(),
            "min": detail[metric].min(),
            "max": detail[metric].max(),
        })

    agg = pd.DataFrame(agg_rows)
    agg.to_csv(os.path.join(OUTPUT_DIR, "13_kfold_agregat.csv"), index=False)

    print("\n  Ringkasan K-Fold:")
    print(agg.round(4).to_string(index=False))

    return detail, agg


def train_evaluate_random_state(df_score: pd.DataFrame, random_state: int) -> Dict[str, Any]:
    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=y,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE_FROM_TRAIN,
        random_state=random_state,
        stratify=y_train,
    )

    model = fit_model_once(X_tr, y_tr, X_val, y_val, random_state=random_state)

    y_train_pred = model.predict(Pool(X_train, y_train))
    y_train_prob = model.predict_proba(Pool(X_train, y_train))[:, 1]

    y_test_pred = model.predict(Pool(X_test, y_test))
    y_test_prob = model.predict_proba(Pool(X_test, y_test))[:, 1]

    train_m = compute_metrics(y_train, y_train_pred, y_train_prob)
    test_m = compute_metrics(y_test, y_test_pred, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    return {
        "random_state": random_state,
        **test_m,
        "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
        "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
        "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "best_iteration": model.get_best_iteration(),
    }


def run_multi_random_state(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 5 — MULTI-RANDOM-STATE ROBUSTNESS")

    rows = []
    for i, rs in enumerate(MULTI_RS, start=1):
        row = train_evaluate_random_state(df_score, rs)
        rows.append(row)

        print(
            f"  [{i:>2}/{len(MULTI_RS)}] RS={rs:<3} "
            f"Acc={row['accuracy']:.4f} | "
            f"F1 Tidak={row['f1_tidak']:.4f} | "
            f"AUC={row['roc_auc']:.4f} | "
            f"Recall Tidak={row['recall_tidak']:.4f}"
        )

    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(OUTPUT_DIR, "14_multi_random_state_detail.csv"), index=False)

    agg_rows = []
    for metric in [
        "accuracy", "f1_tidak", "roc_auc",
        "precision_tidak", "recall_tidak",
        "gap_accuracy", "gap_f1_tidak", "gap_roc_auc",
    ]:
        agg_rows.append({
            "metric": metric,
            "mean": detail[metric].mean(),
            "std": detail[metric].std(),
            "min": detail[metric].min(),
            "max": detail[metric].max(),
        })

    agg = pd.DataFrame(agg_rows)
    agg.to_csv(os.path.join(OUTPUT_DIR, "15_multi_random_state_agregat.csv"), index=False)

    print("\n  Ringkasan Multi-Random-State:")
    print(agg.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(detail["random_state"], detail["accuracy"], marker="o", label="Accuracy")
    ax.plot(detail["random_state"], detail["f1_tidak"], marker="o", label="F1 Tidak Layak")
    ax.plot(detail["random_state"], detail["roc_auc"], marker="o", label="ROC-AUC")
    ax.axhline(0.85, linestyle="--", linewidth=1.5, color=WARNA["tidak"], label="Target 0.85")
    ax.set_xlabel("Random State")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Robustness Multi-Random-State — Eksperimen B", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "15_trend_multi_random_state.png")

    return detail, agg


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — LEAKAGE AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def one_node_tree_audit(df_score: pd.DataFrame, audit_features: List[str]) -> pd.DataFrame:
    y = df_score["target"].copy()
    rows = []

    for col in audit_features:
        if col not in df_score.columns:
            continue

        x = encode_series_for_audit(df_score[col]).to_frame(name=col)

        tree = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
        tree.fit(x, y)
        pred = tree.predict(x)

        try:
            prob = tree.predict_proba(x)[:, 1]
            auc = roc_auc_score(y, prob)
        except Exception:
            auc = np.nan

        rows.append({
            "feature": col,
            "source": (
                "model_score" if col in SCORE_FEATURES else
                "active_component" if col in SCORE_COMPONENT_RULES else
                "excluded_reference"
            ),
            "one_node_accuracy": accuracy_score(y, pred),
            "one_node_f1_tidak": f1_score(y, pred, pos_label=0, zero_division=0),
            "one_node_roc_auc": auc,
            "n_unique": df_score[col].nunique(dropna=False),
        })

    out = pd.DataFrame(rows).sort_values(
        ["one_node_accuracy", "one_node_f1_tidak", "one_node_roc_auc"],
        ascending=False,
    ).reset_index(drop=True)

    out["risk_level"] = np.select(
        [
            out["one_node_accuracy"] >= 0.95,
            out["one_node_accuracy"] >= 0.90,
            out["one_node_accuracy"] >= 0.85,
        ],
        ["SANGAT TINGGI", "TINGGI", "SEDANG"],
        default="RENDAH",
    )

    return out


def correlation_mutual_info_audit(df_score: pd.DataFrame, audit_features: List[str]) -> pd.DataFrame:
    y = df_score["target"].copy()

    X_enc = {}
    for col in audit_features:
        if col in df_score.columns:
            X_enc[col] = encode_series_for_audit(df_score[col])

    X_enc = pd.DataFrame(X_enc)

    if X_enc.empty:
        return pd.DataFrame()

    try:
        mi = mutual_info_classif(X_enc, y, discrete_features="auto", random_state=RANDOM_STATE)
        mi_map = dict(zip(X_enc.columns, mi))
    except Exception:
        mi_map = {c: np.nan for c in X_enc.columns}

    rows = []
    for col in X_enc.columns:
        corr = X_enc[col].corr(y, method="spearman")
        rows.append({
            "feature": col,
            "source": (
                "model_score" if col in SCORE_FEATURES else
                "active_component" if col in SCORE_COMPONENT_RULES else
                "excluded_reference"
            ),
            "spearman_signed": corr,
            "spearman_abs": abs(corr) if pd.notna(corr) else np.nan,
            "mutual_info": mi_map.get(col, np.nan),
            "n_unique": df_score[col].nunique(dropna=False),
        })

    out = pd.DataFrame(rows).sort_values(
        ["spearman_abs", "mutual_info"],
        ascending=False,
    ).reset_index(drop=True)

    out["risk_level"] = np.select(
        [
            out["spearman_abs"] >= 0.90,
            out["spearman_abs"] >= 0.75,
            out["spearman_abs"] >= 0.60,
        ],
        ["SANGAT TINGGI", "TINGGI", "SEDANG"],
        default="RENDAH",
    )

    return out


def run_leakage_audit(df_score: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 6 — LEAKAGE AUDIT")

    active_components = list(SCORE_COMPONENT_RULES.keys())

    # Audit excluded_reference hanya untuk pembanding, bukan model.
    reference_excluded = [
        "gaji",
        "mampu beli baju 2x setahun",
        "gaji untuk makan",
        "anggota keluarga penerima beasiswa",
    ]

    audit_features = active_components + SCORE_FEATURES + reference_excluded
    audit_features = [c for c in audit_features if c in df_score.columns]

    sub("One-node Decision Tree Audit")
    tree_df = one_node_tree_audit(df_score, audit_features)
    tree_df.to_csv(os.path.join(OUTPUT_DIR, "16_leakage_one_node_tree.csv"), index=False)

    print(tree_df.head(20).round(4).to_string(index=False))

    sub("Correlation dan Mutual Information Audit")
    corr_df = correlation_mutual_info_audit(df_score, audit_features)
    corr_df.to_csv(os.path.join(OUTPUT_DIR, "17_leakage_correlation_mutual_info.csv"), index=False)

    print(corr_df.head(20).round(4).to_string(index=False))

    # Plot one-node top 15.
    top = tree_df.head(15).sort_values("one_node_accuracy")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"], top["one_node_accuracy"], edgecolor="white")
    ax.axvline(0.95, linestyle="--", color=WARNA["tidak"], label="Sangat tinggi >= 0.95")
    ax.axvline(0.90, linestyle="--", color=WARNA["oranye"], label="Tinggi >= 0.90")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Accuracy Decision Tree 1 Node")
    ax.set_title("Leakage Audit — One-node Decision Tree", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "16_leakage_one_node_tree.png")

    return tree_df, corr_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — AUDIT KOMPONEN SKOR DAN PERMUTATION IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def component_dominance_audit(df_score: pd.DataFrame, detail_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for component, g in detail_df.groupby("component"):
        rule = SCORE_COMPONENT_RULES[component]
        group = rule["score_group"]

        temp = g[["row_position", "component_score"]].copy()
        temp["target"] = df_score.iloc[temp["row_position"].values]["target"].values

        layak_mean = temp.loc[temp["target"] == 1, "component_score"].mean()
        tidak_mean = temp.loc[temp["target"] == 0, "component_score"].mean()

        rows.append({
            "score_group": group,
            "component": component,
            "component_max": float(rule["max"]),
            "mean_component_score": temp["component_score"].mean(),
            "std_component_score": temp["component_score"].std(),
            "min_component_score": temp["component_score"].min(),
            "max_component_score": temp["component_score"].max(),
            "used_range_pct": (
                (temp["component_score"].max() - temp["component_score"].min()) / float(rule["max"]) * 100
                if float(rule["max"]) > 0 else 0
            ),
            "mean_layak": layak_mean,
            "mean_tidak_layak": tidak_mean,
            "difference_tidak_minus_layak": tidak_mean - layak_mean,
            "abs_difference": abs(tidak_mean - layak_mean),
            "n_unique_input": df_score[component].nunique(dropna=False) if component in df_score.columns else np.nan,
        })

    out = pd.DataFrame(rows).sort_values(
        ["abs_difference"],
        ascending=False,
    ).reset_index(drop=True)

    return out


def run_component_audit(df_score: pd.DataFrame, detail_df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 7 — AUDIT KOMPONEN SKOR")

    comp_df = component_dominance_audit(df_score, detail_df)
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "18_audit_dominasi_komponen_skor.csv"), index=False)

    print("  Top komponen berdasarkan selisih absolut mean skor antar kelas:")
    print(comp_df.head(20).round(4).to_string(index=False))

    # Ringkasan distribusi skor per kelas.
    rows = []
    for score in SCORE_FEATURES:
        for target_val, label in [(1, "layak"), (0, "tidak layak")]:
            s = df_score.loc[df_score["target"] == target_val, score]
            rows.append({
                "score_feature": score,
                "target": label,
                "n": len(s),
                "mean": s.mean(),
                "median": s.median(),
                "std": s.std(),
                "min": s.min(),
                "max": s.max(),
            })

    dist_df = pd.DataFrame(rows)
    dist_df.to_csv(os.path.join(OUTPUT_DIR, "19_distribusi_skor_per_kelas.csv"), index=False)

    # Plot boxplot tiap skor.
    for score in SCORE_FEATURES:
        fig, ax = plt.subplots(figsize=(8, 5))
        layak = df_score.loc[df_score["target"] == 1, score]
        tidak = df_score.loc[df_score["target"] == 0, score]
        ax.boxplot([layak, tidak], labels=["Layak", "Tidak Layak"])
        ax.set_ylabel("Skor 0–100")
        ax.set_title(f"Distribusi {SCORE_DISPLAY_NAME[score]} per Kelas", fontweight="bold")
        fig.tight_layout()
        save_fig(fig, f"19_boxplot_{score}.png")

    return comp_df


def run_permutation_importance(train_result: Dict[str, Any]) -> pd.DataFrame:
    sep("BAGIAN 8 — PERMUTATION IMPORTANCE")

    model = train_result["model"]
    X_test = train_result["X_test"]
    y_test = train_result["y_test"]

    class CatBoostWrapper:
        def __init__(self, cb_model):
            self.cb_model = cb_model

        def predict(self, X):
            return self.cb_model.predict(Pool(X))

        def score(self, X, y):
            pred = self.predict(X)
            return f1_score(y, pred, pos_label=0, zero_division=0)

    wrapper = CatBoostWrapper(model)

    result = permutation_importance(
        wrapper,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
    )

    pi_df = pd.DataFrame({
        "feature": SCORE_FEATURES,
        "feature_display": [SCORE_DISPLAY_NAME[c] for c in SCORE_FEATURES],
        "importance_mean_f1_tidak_drop": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean_f1_tidak_drop", ascending=False).reset_index(drop=True)

    pi_df.to_csv(os.path.join(OUTPUT_DIR, "20_permutation_importance_f1_tidak.csv"), index=False)

    print(pi_df.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 5))
    plot = pi_df.sort_values("importance_mean_f1_tidak_drop")
    ax.barh(
        plot["feature_display"],
        plot["importance_mean_f1_tidak_drop"],
        xerr=plot["importance_std"],
        edgecolor="white",
    )
    ax.set_xlabel("Rata-rata penurunan F1 Tidak Layak")
    ax.set_title("Permutation Importance — Eksperimen B", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "20_permutation_importance_f1_tidak.png")

    return pi_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — SIMPAN MODEL DAN METADATA
# ══════════════════════════════════════════════════════════════════════════════

def save_model_and_metadata(
    df_score: pd.DataFrame,
    detail_df: pd.DataFrame,
    train_result: Dict[str, Any],
    kfold_agg: pd.DataFrame,
    rs_agg: pd.DataFrame,
    leakage_tree_df: pd.DataFrame,
    leakage_corr_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 9 — SIMPAN MODEL KANDIDAT DAN METADATA")

    model = train_result["model"]

    model_path = os.path.join(MODEL_DIR, "catboost_eksperimen_B_4skor_tanpa_baju.cbm")
    model.save_model(model_path)

    print(f"  [MODEL] Model kandidat disimpan -> {model_path}")

    # Save as final only if explicitly enabled.
    final_model_path = os.path.join(BASE_DIR, "models", "catboost_final.cbm")
    final_meta_path = os.path.join(BASE_DIR, "models", "model_metadata.pkl")

    meta = {
        "model_variant": "Eksperimen B - CatBoost 4 Skor Tanpa Mampu Beli Baju",
        "feature_cols": SCORE_FEATURES,
        "cat_features": [],
        "num_features": SCORE_FEATURES,
        "score_features": SCORE_FEATURES,
        "score_display_name": SCORE_DISPLAY_NAME,
        "score_groups": SCORE_GROUPS,
        "score_component_rules": SCORE_COMPONENT_RULES,
        "score_maxima": SCORE_MAXIMA,
        "excluded_from_score_and_model": EXCLUDED_FROM_SCORE_AND_MODEL,
        "target_col": TARGET_COL,
        "label_map": LABEL_MAP,
        "label_inv": LABEL_INV,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "val_size_from_train": VAL_SIZE_FROM_TRAIN,
        "cb_params": CB_PARAMS,
        "test_metrics": train_result["test_metrics"],
        "train_metrics": train_result["train_metrics"],
        "confusion": train_result["confusion"],
        "feature_importance": train_result["feature_importance"].to_dict(orient="records"),
        "kfold_summary": kfold_agg.to_dict(orient="records"),
        "multi_random_state_summary": rs_agg.to_dict(orient="records"),
        "top_leakage_one_node": leakage_tree_df.head(10).to_dict(orient="records"),
        "top_leakage_corr_mi": leakage_corr_df.head(10).to_dict(orient="records"),
        "top_component_dominance": comp_df.head(10).to_dict(orient="records"),
        "permutation_importance": perm_df.to_dict(orient="records"),
        "note": (
            "Eksperimen B tidak memakai gaji, kolom konstan, dan mampu beli baju 2x setahun. "
            "Model hanya memakai 4 skor komposit sebagai fitur."
        ),
        "X_train": train_result["X_train"],
        "X_test": train_result["X_test"],
        "y_train": train_result["y_train"],
        "y_test": train_result["y_test"],
    }

    meta_path = os.path.join(MODEL_DIR, "metadata_eksperimen_B_4skor_tanpa_baju.pkl")
    joblib.dump(meta, meta_path)

    print(f"  [META] Metadata kandidat disimpan -> {meta_path}")

    # Simpan metadata JSON ringan tanpa dataframe besar.
    meta_json = {
        k: v for k, v in meta.items()
        if k not in ["X_train", "X_test", "y_train", "y_test"]
    }
    with open(os.path.join(OUTPUT_DIR, "21_metadata_ringkas_eksperimen_B.json"), "w", encoding="utf-8") as f:
        json.dump(meta_json, f, ensure_ascii=False, indent=4, default=str)

    print("  [JSON] 21_metadata_ringkas_eksperimen_B.json")

    if SAVE_AS_FINAL_MODEL:
        os.makedirs(os.path.dirname(final_model_path), exist_ok=True)
        model.save_model(final_model_path)
        joblib.dump(meta, final_meta_path)
        print(f"  [FINAL] Model final ditimpa -> {final_model_path}")
        print(f"  [FINAL] Metadata final ditimpa -> {final_meta_path}")
    else:
        print("\n  Catatan:")
        print("  SAVE_AS_FINAL_MODEL=False, jadi model final lama TIDAK ditimpa.")
        print("  Kalau eksperimen ini benar-benar mau dijadikan final, ubah SAVE_AS_FINAL_MODEL=True.")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — RINGKASAN AKHIR
# ══════════════════════════════════════════════════════════════════════════════

def write_final_summary(
    train_result: Dict[str, Any],
    gap_df: pd.DataFrame,
    kfold_agg: pd.DataFrame,
    rs_agg: pd.DataFrame,
    leakage_tree_df: pd.DataFrame,
    leakage_corr_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 10 — RINGKASAN AKHIR EKSPERIMEN B")

    m = train_result["test_metrics"]
    cm = train_result["confusion"]
    fi_df = train_result["feature_importance"]

    kfold_f1 = kfold_agg[kfold_agg["metric"] == "f1_tidak"].iloc[0]
    rs_f1 = rs_agg[rs_agg["metric"] == "f1_tidak"].iloc[0]
    top_fi = fi_df.iloc[0]
    top_leak = leakage_tree_df.iloc[0]
    top_comp = comp_df.iloc[0]
    top_perm = perm_df.iloc[0]
    gap_f1 = gap_df[gap_df["metric"] == "f1_tidak"].iloc[0]

    lines = []
    lines.append("RINGKASAN AKHIR — EKSPERIMEN B 4 SKOR TANPA MAMPU BELI BAJU")
    lines.append("=" * 82)
    lines.append("")
    lines.append("A. KONSEP MODEL")
    lines.append("-" * 82)
    lines.append("Model hanya memakai 4 skor komposit:")
    for score in SCORE_FEATURES:
        lines.append(f"- {score} ({SCORE_DISPLAY_NAME[score]})")
    lines.append("")
    lines.append("Variabel yang tidak digunakan dalam skor/model:")
    for col in EXCLUDED_FROM_SCORE_AND_MODEL:
        lines.append(f"- {col}")
    lines.append("")
    lines.append("B. RUMUS SKOR")
    lines.append("-" * 82)
    for score in SCORE_FEATURES:
        lines.append(f"{score}:")
        lines.append(f"  Komponen : {', '.join(SCORE_GROUPS[score])}")
        lines.append(f"  Maksimum : {SCORE_MAXIMA[score]:g}")
        lines.append(f"  Rumus    : raw_{score} / {SCORE_MAXIMA[score]:g} × 100")
    lines.append("")
    lines.append("C. HASIL HOLD-OUT TEST SET")
    lines.append("-" * 82)
    lines.append(f"Accuracy             : {m['accuracy']:.4f}")
    lines.append(f"F1 Tidak Layak       : {m['f1_tidak']:.4f}")
    lines.append(f"ROC-AUC              : {m['roc_auc']:.4f}")
    lines.append(f"Precision Tidak      : {m['precision_tidak']:.4f}")
    lines.append(f"Recall Tidak         : {m['recall_tidak']:.4f}")
    lines.append(f"Confusion Matrix     : TN={cm['TN']} | FP={cm['FP']} | FN={cm['FN']} | TP={cm['TP']}")
    lines.append("")
    lines.append("D. OVERFITTING CHECK")
    lines.append("-" * 82)
    lines.append(f"Gap F1 Tidak Layak   : {gap_f1['gap_abs']:.4f} ({gap_f1['status']})")
    lines.append("")
    lines.append("E. K-FOLD DAN ROBUSTNESS")
    lines.append("-" * 82)
    lines.append(f"K-Fold F1 Tidak      : {kfold_f1['mean']:.4f} ± {kfold_f1['std']:.4f}")
    lines.append(f"Multi-RS F1 Tidak    : {rs_f1['mean']:.4f} ± {rs_f1['std']:.4f}")
    lines.append(f"Multi-RS F1 min-max  : {rs_f1['min']:.4f} - {rs_f1['max']:.4f}")
    lines.append("")
    lines.append("F. FEATURE IMPORTANCE")
    lines.append("-" * 82)
    lines.append(f"Skor paling dominan  : {top_fi['feature']} ({top_fi['feature_display']})")
    lines.append(f"Importance           : {top_fi['importance']:.4f}")
    lines.append(f"Importance pct       : {top_fi['importance_pct']:.2f}%")
    lines.append(f"Permutation tertinggi: {top_perm['feature']} ({top_perm['feature_display']})")
    lines.append("")
    lines.append("G. LEAKAGE AUDIT")
    lines.append("-" * 82)
    lines.append(f"One-node tertinggi   : {top_leak['feature']} [{top_leak['source']}]")
    lines.append(f"One-node accuracy    : {top_leak['one_node_accuracy']:.4f}")
    lines.append(f"Risk level           : {top_leak['risk_level']}")
    lines.append("")
    lines.append("H. KOMPONEN PALING MEMBEDAKAN KELAS")
    lines.append("-" * 82)
    lines.append(f"Komponen tertinggi   : {top_comp['component']} ({top_comp['score_group']})")
    lines.append(f"Mean Layak           : {top_comp['mean_layak']:.4f}")
    lines.append(f"Mean Tidak Layak     : {top_comp['mean_tidak_layak']:.4f}")
    lines.append(f"Selisih absolut      : {top_comp['abs_difference']:.4f}")
    lines.append("")
    lines.append("I. KESIMPULAN SEMENTARA")
    lines.append("-" * 82)
    lines.append("1. Eksperimen ini menguji apakah penghapusan 'mampu beli baju 2x setahun'")
    lines.append("   dapat mengurangi dominasi skor kemampuan dasar dan indikasi target-proxy.")
    lines.append("2. Bandingkan hasil ini dengan model 4 skor sebelumnya dan model lama 16 fitur + 4 skor.")
    lines.append("3. Model ini belum otomatis menjadi model final. Keputusan final harus melihat:")
    lines.append("   - F1 Tidak Layak test set")
    lines.append("   - rata-rata F1 K-Fold")
    lines.append("   - rata-rata F1 multi-random-state")
    lines.append("   - feature importance")
    lines.append("   - leakage audit")
    lines.append("   - kemudahan pembelaan metodologis saat sidang")
    lines.append("")
    lines.append("J. FILE OUTPUT PENTING")
    lines.append("-" * 82)
    lines.append("- 07_metrik_holdout_test.csv")
    lines.append("- 09_feature_importance_4skor_tanpa_baju.csv")
    lines.append("- 11_train_test_gap.csv")
    lines.append("- 13_kfold_agregat.csv")
    lines.append("- 15_multi_random_state_agregat.csv")
    lines.append("- 16_leakage_one_node_tree.csv")
    lines.append("- 17_leakage_correlation_mutual_info.csv")
    lines.append("- 18_audit_dominasi_komponen_skor.csv")
    lines.append("- 20_permutation_importance_f1_tidak.csv")
    lines.append("")

    summary = "\n".join(lines)
    print(summary)

    path = os.path.join(OUTPUT_DIR, "Z_RINGKASAN_EKSPERIMEN_B.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"\n  [TXT] {path}")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 11 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI EKSPERIMEN B — 4 SKOR TANPA MAMPU BELI BAJU")

    df_raw, df_score, detail_df = load_and_prepare_dataset()

    train_result = train_holdout(df_score)
    gap_df = write_train_test_gap(train_result)

    kfold_detail, kfold_agg = run_kfold(df_score)
    rs_detail, rs_agg = run_multi_random_state(df_score)

    leakage_tree_df, leakage_corr_df = run_leakage_audit(df_score)
    comp_df = run_component_audit(df_score, detail_df)
    perm_df = run_permutation_importance(train_result)

    save_model_and_metadata(
        df_score=df_score,
        detail_df=detail_df,
        train_result=train_result,
        kfold_agg=kfold_agg,
        rs_agg=rs_agg,
        leakage_tree_df=leakage_tree_df,
        leakage_corr_df=leakage_corr_df,
        comp_df=comp_df,
        perm_df=perm_df,
    )

    write_final_summary(
        train_result=train_result,
        gap_df=gap_df,
        kfold_agg=kfold_agg,
        rs_agg=rs_agg,
        leakage_tree_df=leakage_tree_df,
        leakage_corr_df=leakage_corr_df,
        comp_df=comp_df,
        perm_df=perm_df,
    )

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File pertama yang perlu dibaca:")
    print("  - Z_RINGKASAN_EKSPERIMEN_B.txt")
    print("  - 07_metrik_holdout_test.csv")
    print("  - 13_kfold_agregat.csv")
    print("  - 15_multi_random_state_agregat.csv")
    print("  - 16_leakage_one_node_tree.csv")
    print("  - 18_audit_dominasi_komponen_skor.csv")


if __name__ == "__main__":
    main()
