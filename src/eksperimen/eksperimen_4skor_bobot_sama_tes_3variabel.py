"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     eksperimen_4skor_bobot_sama_tes_3variabel.py                            ║
║  Uji Apakah 3 Variabel Kandidat Perlu Dikembalikan pada Model 4 Skor        ║
║  Kandidat: gaji, atap, mampu beli baju 2x setahun                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Konsep final yang diuji:                                                    ║
║  - Semua variabel mentah TIDAK masuk langsung ke CatBoost.                   ║
║  - Variabel mentah hanya dipakai untuk membentuk 4 skor komposit.            ║
║  - Bobot antar variabel dalam satu skor dibuat sama.                         ║
║  - Arah skor: semakin tinggi skor = semakin rentan = semakin layak SKTM.     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Varian model:                                                               ║
║  1. BASE_TANPA_3          : tanpa gaji, atap, baju                           ║
║  2. PLUS_ATAP             : atap masuk skor hunian                           ║
║  3. PLUS_BAJU             : baju masuk skor kemampuan dasar                  ║
║  4. PLUS_GAJI             : gaji masuk skor kemampuan dasar/ekonomi          ║
║  5. PLUS_ATAP_BAJU        : atap + baju                                      ║
║  6. PLUS_ATAP_GAJI        : atap + gaji                                      ║
║  7. PLUS_BAJU_GAJI        : baju + gaji                                      ║
║  8. PLUS_ALL_3            : gaji + atap + baju                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Evaluasi:                                                                   ║
║  - Cleaning: missing, duplikasi, kolom konstan                               ║
║  - Crosstab kandidat terhadap target                                         ║
║  - One-node audit kandidat                                                   ║
║  - Single-feature majority audit kandidat                                    ║
║  - Hold-out + threshold tuning berdasarkan validation set                    ║
║  - K-Fold + threshold tuning per fold                                        ║
║  - Multi-random-state robustness                                             ║
║  - Feature importance 4 skor                                                 ║
║  - Keputusan otomatis ambil/buang kandidat                                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Jalankan dari root project:                                                 ║
║      python src/eksperimen/eksperimen_4skor_bobot_sama_tes_3variabel.py      ║
║                                                                            ║
║  Output:                                                                     ║
║      outputs/eksperimen_4skor_bobot_sama_tes_3variabel/                      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT DAN KONFIGURASI
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import re
import time
import warnings
from typing import Any, Dict, List, Tuple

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

warnings.filterwarnings("ignore")


# ── Direktori ────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

if os.path.basename(SCRIPT_DIR).lower() in ["src", "eksperimen"]:
    BASE_DIR = SCRIPT_DIR
    while os.path.basename(BASE_DIR).lower() in ["src", "eksperimen"]:
        BASE_DIR = os.path.dirname(BASE_DIR)
else:
    BASE_DIR = SCRIPT_DIR

DATA_FILENAME = "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx"

DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "data", DATA_FILENAME),
    os.path.join(BASE_DIR, DATA_FILENAME),
    os.path.join(os.getcwd(), "data", DATA_FILENAME),
    os.path.join(os.getcwd(), DATA_FILENAME),
]

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "eksperimen_4skor_bobot_sama_tes_3variabel")
MODEL_DIR = os.path.join(OUTPUT_DIR, "candidate_models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Konfigurasi umum ─────────────────────────────────────────────────────────
TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_FROM_TRAIN = 0.20
N_SPLITS_KFOLD = 5

# Kalau laptop lambat, ubah ke range(1, 11). Kalau mau kuat untuk skripsi, range(1, 101).
MULTI_RS = list(range(1, 31))

# Untuk final metodologis, True lebih bersih. Semua varian tetap dibandingkan dalam kondisi sama.
DROP_DUPLICATES = True

# Threshold tuning untuk F1 kelas Tidak Layak.
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

# Script audit/eksperimen, bukan final.
SAVE_AS_FINAL_MODEL = False


# ── Kolom dataset ────────────────────────────────────────────────────────────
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

CANDIDATE_FEATURES = ["gaji", "atap", "mampu beli baju 2x setahun"]

FIXED_REMOVED_FEATURES = [
    "gaji untuk makan",
    "anggota keluarga penerima beasiswa",
]


# ── Varian kandidat ──────────────────────────────────────────────────────────
MODEL_VARIANTS = {
    "BASE_TANPA_3": {
        "include_gaji": False,
        "include_atap": False,
        "include_baju": False,
    },
    "PLUS_ATAP": {
        "include_gaji": False,
        "include_atap": True,
        "include_baju": False,
    },
    "PLUS_BAJU": {
        "include_gaji": False,
        "include_atap": False,
        "include_baju": True,
    },
    "PLUS_GAJI": {
        "include_gaji": True,
        "include_atap": False,
        "include_baju": False,
    },
    "PLUS_ATAP_BAJU": {
        "include_gaji": False,
        "include_atap": True,
        "include_baju": True,
    },
    "PLUS_ATAP_GAJI": {
        "include_gaji": True,
        "include_atap": True,
        "include_baju": False,
    },
    "PLUS_BAJU_GAJI": {
        "include_gaji": True,
        "include_atap": False,
        "include_baju": True,
    },
    "PLUS_ALL_3": {
        "include_gaji": True,
        "include_atap": True,
        "include_baju": True,
    },
}


SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]


CB_PARAMS = {
    "iterations": 800,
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

def sep(title: str, width: int = 92) -> None:
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def sub(title: str, width: int = 84) -> None:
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


def safe_roc_auc(y_true, y_prob) -> float:
    try:
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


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


def encode_series_for_audit(s: pd.Series) -> pd.Series:
    if str(s.dtype) in ("object", "string", "category"):
        return s.astype(str).fillna("__missing__").astype("category").cat.codes
    return pd.to_numeric(s, errors="coerce").fillna(-999)


def parse_money(value: Any) -> float:
    """
    Mengubah gaji ke angka.
    Aman untuk input seperti:
    - 2500000
    - "2.500.000"
    - "Rp 2.500.000"
    - "2,500,000"
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    s = str(value).lower().strip()
    s = s.replace("rp", "").replace(" ", "")

    # Ambil digit saja. Manusia suka menaruh titik dan koma di tempat yang membuat parser sedih.
    digits = re.sub(r"[^0-9]", "", s)

    if digits == "":
        return np.nan

    try:
        return float(digits)
    except Exception:
        return np.nan


def pred_from_threshold(prob_layak: np.ndarray, threshold: float) -> np.ndarray:
    """
    prob_layak = probabilitas kelas Layak (1).
    Prediksi:
    - jika prob_layak >= threshold => Layak (1)
    - jika prob_layak < threshold  => Tidak Layak (0)
    """
    return (prob_layak >= threshold).astype(int)


def tune_threshold_for_f1_tidak(y_val, prob_val) -> Tuple[float, float]:
    best_thr = 0.50
    best_f1 = -1.0

    for thr in THRESHOLDS:
        pred = pred_from_threshold(prob_val, thr)
        f1 = f1_score(y_val, pred, pos_label=0, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    return best_thr, best_f1


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — MAPPING SKOR BOBOT SAMA
# ══════════════════════════════════════════════════════════════════════════════

def map_tempat_tinggal(v: Any) -> float:
    return {
        "milik sendiri": 0.0,
        "menyewa": 0.5,
        "menumpang": 1.0,
    }.get(str(v).strip().lower(), 0.0)


def map_atap(v: Any) -> float:
    return {
        "seng kualitas baik": 0.0,
        "seng kualitas rendah": 1.0,
        "rumbia": 1.0,
        "asbes": 0.5,
        "genteng": 0.0,
    }.get(str(v).strip().lower(), 0.0)


def map_dinding(v: Any) -> float:
    return {
        "tembok kualitas baik": 0.0,
        "tembok kualitas rendah": 0.5,
        "kayu": 1.0,
        "papan": 1.0,
        "bambu": 1.0,
    }.get(str(v).strip().lower(), 0.0)


def map_dinding_keseluruhan(v: Any) -> float:
    return {
        "beton": 0.0,
        "plester": 1.0,
        "papan": 1.0,
        "bambu": 1.0,
    }.get(str(v).strip().lower(), 0.0)


def map_lantai(v: Any) -> float:
    return {
        "keramik": 0.0,
        "semen": 1.0,
        "tanah": 1.0,
        "papan": 1.0,
    }.get(str(v).strip().lower(), 0.0)


def map_bahan_bakar(v: Any) -> float:
    return {
        "gas 12 kg": 0.0,
        "lpg 12 kg": 0.0,
        "gas 5 kg": 0.25,
        "gas 3 kg": 0.5,
        "minyak tanah": 0.75,
        "kayu bakar": 1.0,
    }.get(str(v).strip().lower(), 0.5)


def map_listrik(v: Any) -> float:
    try:
        x = float(v)
    except Exception:
        return 0.0

    if x <= 450:
        return 1.0
    if x <= 900:
        return 0.5
    return 0.0


def map_yes_no_rentanan(v: Any) -> float:
    """
    Untuk variabel kemampuan:
    - iya = mampu = tidak rentan = 0
    - tidak = tidak mampu = rentan = 1
    """
    return {
        "iya": 0.0,
        "ya": 0.0,
        "tidak": 1.0,
        "tdk": 1.0,
    }.get(str(v).strip().lower(), 0.0)


def map_frekuensi_makan(v: Any) -> float:
    try:
        x = int(float(v))
    except Exception:
        return 0.0

    if x >= 3:
        return 0.0
    if x == 2:
        return 1.0
    if x <= 1:
        return 1.0
    return 0.0


def map_baju(v: Any) -> float:
    """
    - iya mampu beli baju 2x setahun = lebih mampu = 0
    - tidak mampu = lebih rentan = 1
    """
    return map_yes_no_rentanan(v)


def map_gaji(v: Any) -> float:
    """
    Arah:
    - gaji rendah = rentan = 1
    - gaji sedang = 0.5
    - gaji tinggi = 0

    Threshold dibuat eksplisit agar bisa dipertanggungjawabkan dan diubah bila dosen meminta.
    """
    x = parse_money(v)

    if pd.isna(x):
        return 0.0

    if x <= 1_500_000:
        return 1.0
    if x <= 2_500_000:
        return 0.5
    return 0.0


def map_punya_mobil(v: Any) -> float:
    # Tidak punya mobil = lebih rentan.
    return map_yes_no_rentanan(v)


def map_punya_motor(v: Any) -> float:
    # Tidak punya motor = lebih rentan.
    return map_yes_no_rentanan(v)


def map_jumlah_kendaraan(v: Any) -> float:
    try:
        x = int(float(v))
    except Exception:
        return 0.0

    if x <= 0:
        return 1.0
    if x == 1:
        return 0.5
    return 0.0


def map_kegunaan_kendaraan(v: Any) -> float:
    return {
        "tidak punya kenderaan": 1.0,
        "tidak punya kendaraan": 1.0,
        "untuk bekerja": 0.5,
        "untuk mobilitas": 0.0,
    }.get(str(v).strip().lower(), 0.0)


def map_pendidikan(v: Any) -> float:
    return {
        "sd": 1.0,
        "smp": 0.667,
        "sma": 0.333,
        "smk": 0.333,
        "d3": 0.0,
        "s1": 0.0,
    }.get(str(v).strip().lower(), 0.0)


def map_pekerjaan(v: Any) -> float:
    return {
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
    }.get(str(v).strip().lower(), 0.0)


BASE_COMPONENTS = {
    "skor_kondisi_hunian": [
        ("tempat tinggal", map_tempat_tinggal),
        ("dinding", map_dinding),
        ("dinding keseluruhan", map_dinding_keseluruhan),
        ("lantai", map_lantai),
        ("bahan bakar memasak sehari hari", map_bahan_bakar),
    ],
    "skor_kemampuan_dasar": [
        ("konsumsi listrik", map_listrik),
        ("mampu berobat", map_yes_no_rentanan),
        ("mampu menyekolahkan anak", map_yes_no_rentanan),
        ("frekuensi makan per hari", map_frekuensi_makan),
        ("mampu beli makan yang bergizi", map_yes_no_rentanan),
    ],
    "skor_aset_kendaraan": [
        ("punya mobil", map_punya_mobil),
        ("punya motor", map_punya_motor),
        ("kegunaan kenderaan", map_kegunaan_kendaraan),
        ("jumlah kenderaan", map_jumlah_kendaraan),
    ],
    "skor_pendidikan_pekerjaan": [
        ("pendidikan tertinggi", map_pendidikan),
        ("pekerjaan", map_pekerjaan),
    ],
}


def get_components_for_variant(flags: Dict[str, bool]) -> Dict[str, List[Tuple[str, Any]]]:
    comps = {k: list(v) for k, v in BASE_COMPONENTS.items()}

    if flags.get("include_atap", False):
        comps["skor_kondisi_hunian"].append(("atap", map_atap))

    if flags.get("include_baju", False):
        comps["skor_kemampuan_dasar"].append(("mampu beli baju 2x setahun", map_baju))

    if flags.get("include_gaji", False):
        comps["skor_kemampuan_dasar"].append(("gaji", map_gaji))

    return comps


def add_equal_scores_for_variant(
    df_input: pd.DataFrame,
    variant_name: str,
    flags: Dict[str, bool],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menghasilkan 4 skor bobot sama untuk satu varian.
    Setiap komponen di dalam satu skor punya bobot sama:
        skor = rata-rata nilai komponen × 100
    """
    df = df_input.copy()
    comps = get_components_for_variant(flags)
    detail_rows = []

    for score_name, comp_list in comps.items():
        score_values = []
        raw_values = []

        for row_pos, (idx, row) in enumerate(df.iterrows()):
            component_scores = []

            for comp_name, func in comp_list:
                value = row.get(comp_name)
                comp_score = float(func(value))
                component_scores.append(comp_score)

                detail_rows.append({
                    "variant": variant_name,
                    "row_index": idx,
                    "row_position": row_pos,
                    "score_feature": score_name,
                    "component": comp_name,
                    "input_value": value,
                    "component_score_0_1": comp_score,
                    "component_weight": 1 / len(comp_list),
                    "n_components_in_score": len(comp_list),
                })

            raw = float(np.mean(component_scores)) if component_scores else 0.0
            raw_values.append(raw)
            score_values.append(round(raw * 100, 4))

        df[score_name] = score_values
        df[f"{score_name}_raw_mean"] = raw_values
        df[f"{score_name}_n_components"] = len(comp_list)

    return df, pd.DataFrame(detail_rows)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — LOAD DAN CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean() -> pd.DataFrame:
    sep("BAGIAN 1 — LOAD DAN CLEANING DATA")

    data_path = find_dataset_path()
    print(f"  Dataset: {data_path}")

    df = pd.read_excel(data_path)
    n_awal = len(df)

    missing_cols = [c for c in ADMIN_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError("Kolom wajib tidak ditemukan: " + str(missing_cols))

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(normalisasi_teks)

    mv = df.isna().sum()
    mv_df = mv[mv > 0].reset_index()
    if not mv_df.empty:
        mv_df.columns = ["kolom", "jumlah_missing"]
    else:
        mv_df = pd.DataFrame(columns=["kolom", "jumlah_missing"])
    mv_df.to_csv(os.path.join(OUTPUT_DIR, "01_missing_value.csv"), index=False)

    duplicate_count = int(df.duplicated().sum())
    if DROP_DUPLICATES:
        df = df.drop_duplicates().reset_index(drop=True)

    constant_rows = []
    for col in ADMIN_FEATURES:
        if df[col].nunique(dropna=False) <= 1:
            vals = df[col].dropna().unique().tolist()
            constant_rows.append({
                "kolom": col,
                "nilai_unik": ", ".join(map(str, vals)),
                "status": "konstan",
            })

    pd.DataFrame(constant_rows).to_csv(
        os.path.join(OUTPUT_DIR, "02_kolom_konstan.csv"),
        index=False,
    )

    df["target"] = df[TARGET_COL].map(LABEL_MAP)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), TARGET_COL].unique().tolist()
        raise ValueError("Nilai target tidak sesuai LABEL_MAP: " + str(bad))

    summary = pd.DataFrame([{
        "n_awal": n_awal,
        "missing_total": int(mv.sum()),
        "duplicate_count": duplicate_count,
        "drop_duplicates": DROP_DUPLICATES,
        "n_setelah_cleaning": len(df),
        "constant_columns": ", ".join([r["kolom"] for r in constant_rows]),
        "candidate_features": ", ".join(CANDIDATE_FEATURES),
        "direction": "skor tinggi = lebih rentan = lebih layak SKTM",
    }])
    summary.to_csv(os.path.join(OUTPUT_DIR, "00_cleaning_summary.csv"), index=False)

    print(f"  Data awal             : {n_awal}")
    print(f"  Missing total         : {int(mv.sum())}")
    print(f"  Duplikasi             : {duplicate_count}")
    print(f"  DROP_DUPLICATES       : {DROP_DUPLICATES}")
    print(f"  Data setelah cleaning : {len(df)}")
    print(f"  Kolom konstan         : {[r['kolom'] for r in constant_rows]}")

    return df


def save_mapping_document() -> None:
    rows = []

    for variant, flags in MODEL_VARIANTS.items():
        comps = get_components_for_variant(flags)
        for score, comp_list in comps.items():
            for comp_name, func in comp_list:
                rows.append({
                    "variant": variant,
                    "score_feature": score,
                    "component": comp_name,
                    "component_weight": 1 / len(comp_list),
                    "n_components_in_score": len(comp_list),
                    "direction": "0 = lebih mampu/lebih baik, 1 = lebih rentan/lebih buruk",
                })

    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "03_mapping_komponen_per_varian.csv"), index=False)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — AUDIT VARIABEL KANDIDAT
# ══════════════════════════════════════════════════════════════════════════════

def candidate_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 2 — CROSSTAB KANDIDAT TERHADAP TARGET")

    rows = []

    for feature in CANDIDATE_FEATURES:
        if feature not in df.columns:
            continue

        # Untuk gaji, buat bucket supaya tabel tidak menjadi monster Excel.
        if feature == "gaji":
            gaji_num = df[feature].apply(parse_money)
            temp_feature = pd.cut(
                gaji_num,
                bins=[-np.inf, 1_500_000, 2_500_000, np.inf],
                labels=["<=1.5jt", "1.5jt-2.5jt", ">2.5jt"],
            ).astype(str)
        else:
            temp_feature = df[feature].astype(str)

        ct = pd.crosstab(temp_feature, df[TARGET_COL], dropna=False)
        pct = pd.crosstab(temp_feature, df[TARGET_COL], normalize="index", dropna=False) * 100

        for value in ct.index:
            layak_count = int(ct.loc[value].get("layak", 0))
            tidak_count = int(ct.loc[value].get("tidak layak", 0))
            layak_pct = float(pct.loc[value].get("layak", 0))
            tidak_pct = float(pct.loc[value].get("tidak layak", 0))

            rows.append({
                "feature": feature,
                "value_or_bucket": value,
                "count_layak": layak_count,
                "count_tidak_layak": tidak_count,
                "pct_layak": layak_pct,
                "pct_tidak_layak": tidak_pct,
                "dominant_class": "layak" if layak_pct >= tidak_pct else "tidak layak",
                "dominant_pct": max(layak_pct, tidak_pct),
            })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "04_crosstab_kandidat.csv"), index=False)
    print(out.round(2).to_string(index=False))

    return out


def one_node_candidate_audit(df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 3 — ONE-NODE DAN KORELASI KANDIDAT")

    y = df["target"].copy()
    rows = []

    for feature in CANDIDATE_FEATURES:
        if feature not in df.columns:
            continue

        if feature == "gaji":
            x = df[feature].apply(parse_money).fillna(-999)
        else:
            x = encode_series_for_audit(df[feature])

        X_col = pd.DataFrame({feature: x})

        tree = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
        tree.fit(X_col, y)
        pred = tree.predict(X_col)

        try:
            prob = tree.predict_proba(X_col)[:, 1]
            auc = roc_auc_score(y, prob)
        except Exception:
            auc = np.nan

        try:
            mi = mutual_info_classif(X_col, y, discrete_features="auto", random_state=RANDOM_STATE)[0]
        except Exception:
            mi = np.nan

        corr = X_col[feature].corr(y, method="spearman")

        acc = accuracy_score(y, pred)
        f1_tidak = f1_score(y, pred, pos_label=0, zero_division=0)

        risk = (
            "SANGAT TINGGI" if acc >= 0.95 else
            "TINGGI" if acc >= 0.90 else
            "SEDANG" if acc >= 0.85 else
            "RENDAH"
        )

        rows.append({
            "feature": feature,
            "one_node_accuracy": acc,
            "one_node_f1_tidak": f1_tidak,
            "one_node_roc_auc": auc,
            "spearman_signed": corr,
            "spearman_abs": abs(corr) if pd.notna(corr) else np.nan,
            "mutual_info": mi,
            "risk_level": risk,
        })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "05_one_node_corr_kandidat.csv"), index=False)
    print(out.round(4).to_string(index=False))

    return out


def single_feature_majority_audit(df: pd.DataFrame) -> pd.DataFrame:
    sep("BAGIAN 4 — SINGLE-FEATURE MAJORITY AUDIT")

    rows = []

    for feature in CANDIDATE_FEATURES:
        if feature == "gaji":
            gaji_num = df[feature].apply(parse_money)
            x = pd.cut(
                gaji_num,
                bins=[-np.inf, 1_500_000, 2_500_000, np.inf],
                labels=["<=1.5jt", "1.5jt-2.5jt", ">2.5jt"],
            ).astype(str)
        else:
            x = df[feature].astype(str)

        y = df["target"].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            x.to_frame(name=feature),
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        train_temp = X_train.copy()
        train_temp["target"] = y_train.values

        global_majority = int(y_train.mode().iloc[0])
        global_prob = float(y_train.mean())

        pred_map = {}
        prob_map = {}

        for value, group in train_temp.groupby(feature, dropna=False):
            pred_map[value] = int(group["target"].value_counts().idxmax())
            prob_map[value] = float(group["target"].mean())

        y_pred = []
        y_prob = []

        for value in X_test[feature].values:
            y_pred.append(pred_map.get(value, global_majority))
            y_prob.append(prob_map.get(value, global_prob))

        y_pred = np.array(y_pred)
        y_prob = np.array(y_prob)

        metrics = compute_metrics(y_test, y_pred, y_prob)

        risk = (
            "SANGAT TINGGI" if metrics["accuracy"] >= 0.95 else
            "TINGGI" if metrics["accuracy"] >= 0.90 else
            "SEDANG" if metrics["accuracy"] >= 0.85 else
            "RENDAH"
        )

        rows.append({
            "feature": feature,
            **metrics,
            "risk_level": risk,
            "method": "category_majority_mapping",
        })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTPUT_DIR, "06_single_feature_majority_kandidat.csv"), index=False)
    print(out.round(4).to_string(index=False))

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — TRAINING VARIAN MODEL
# ══════════════════════════════════════════════════════════════════════════════

def build_variant_dataset(df_base: pd.DataFrame, variant_name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    flags = MODEL_VARIANTS[variant_name]
    df_score, detail_df = add_equal_scores_for_variant(df_base, variant_name, flags)

    out_cols = SCORE_FEATURES + ["target", TARGET_COL]
    return df_score[out_cols].copy(), detail_df


def train_variant(df_base: pd.DataFrame, variant_name: str, random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    df_score, detail_df = build_variant_dataset(df_base, variant_name)

    X = df_score[SCORE_FEATURES].copy()
    y = df_score["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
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

    params = CB_PARAMS.copy()
    params["random_seed"] = random_state
    params["verbose"] = False

    model = CatBoostClassifier(**params)
    model.fit(
        Pool(X_tr, y_tr),
        eval_set=Pool(X_val, y_val),
        plot=False,
    )

    train_pool = Pool(X_train, y_train)
    val_pool = Pool(X_val, y_val)
    test_pool = Pool(X_test, y_test)

    prob_val = model.predict_proba(val_pool)[:, 1]
    best_thr, best_val_f1 = tune_threshold_for_f1_tidak(y_val, prob_val)

    prob_train = model.predict_proba(train_pool)[:, 1]
    prob_test = model.predict_proba(test_pool)[:, 1]

    pred_train_default = pred_from_threshold(prob_train, 0.50)
    pred_test_default = pred_from_threshold(prob_test, 0.50)

    pred_train_tuned = pred_from_threshold(prob_train, best_thr)
    pred_test_tuned = pred_from_threshold(prob_test, best_thr)

    train_default_m = compute_metrics(y_train, pred_train_default, prob_train)
    test_default_m = compute_metrics(y_test, pred_test_default, prob_test)

    train_tuned_m = compute_metrics(y_train, pred_train_tuned, prob_train)
    test_tuned_m = compute_metrics(y_test, pred_test_tuned, prob_test)

    cm = confusion_matrix(y_test, pred_test_tuned, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fi = model.get_feature_importance(test_pool, type="PredictionValuesChange")
    fi_df = pd.DataFrame({
        "variant": variant_name,
        "feature": SCORE_FEATURES,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    total_fi = fi_df["importance"].sum()
    fi_df["importance_pct"] = fi_df["importance"] / total_fi * 100 if total_fi > 0 else 0
    fi_df["rank"] = range(1, len(fi_df) + 1)

    model_path = os.path.join(MODEL_DIR, f"{variant_name}.cbm")
    model.save_model(model_path)

    return {
        "variant": variant_name,
        "model": model,
        "threshold": best_thr,
        "val_best_f1_tidak": best_val_f1,
        "X_test": X_test,
        "y_test": y_test,
        "prob_test": prob_test,
        "pred_test_tuned": pred_test_tuned,
        "train_default_metrics": train_default_m,
        "test_default_metrics": test_default_m,
        "train_tuned_metrics": train_tuned_m,
        "test_tuned_metrics": test_tuned_m,
        "confusion_tuned": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "feature_importance": fi_df,
        "detail_score": detail_df,
        "best_iteration": model.get_best_iteration(),
    }


def holdout_all_variants(df_base: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    sep("BAGIAN 5 — HOLD-OUT SEMUA VARIAN")

    rows = []
    fi_list = []
    detail_list = []
    result_map = {}

    for variant in MODEL_VARIANTS:
        res = train_variant(df_base, variant, RANDOM_STATE)
        result_map[variant] = res

        test_tuned = res["test_tuned_metrics"]
        test_default = res["test_default_metrics"]
        train_tuned = res["train_tuned_metrics"]
        cm = res["confusion_tuned"]
        top = res["feature_importance"].iloc[0]

        rows.append({
            "variant": variant,
            "include_gaji": MODEL_VARIANTS[variant]["include_gaji"],
            "include_atap": MODEL_VARIANTS[variant]["include_atap"],
            "include_baju": MODEL_VARIANTS[variant]["include_baju"],
            "threshold_tuned": res["threshold"],
            "val_best_f1_tidak": res["val_best_f1_tidak"],
            **{f"test_tuned_{k}": v for k, v in test_tuned.items()},
            **{f"test_default_{k}": v for k, v in test_default.items()},
            **{f"train_tuned_{k}": v for k, v in train_tuned.items()},
            "gap_tuned_accuracy": abs(train_tuned["accuracy"] - test_tuned["accuracy"]),
            "gap_tuned_f1_tidak": abs(train_tuned["f1_tidak"] - test_tuned["f1_tidak"]),
            "gap_tuned_roc_auc": abs(train_tuned["roc_auc"] - test_tuned["roc_auc"]),
            **cm,
            "best_iteration": res["best_iteration"],
            "top_score_feature": top["feature"],
            "top_score_importance_pct": top["importance_pct"],
        })

        fi_list.append(res["feature_importance"])
        detail_list.append(res["detail_score"])

        report = classification_report(
            res["y_test"],
            res["pred_test_tuned"],
            target_names=["Tidak Layak", "Layak"],
            digits=4,
            zero_division=0,
        )
        with open(os.path.join(OUTPUT_DIR, f"report_{variant}.txt"), "w", encoding="utf-8") as f:
            f.write(report)

        print(
            f"  {variant:<18} "
            f"F1 Tidak={test_tuned['f1_tidak']:.4f} | "
            f"Acc={test_tuned['accuracy']:.4f} | "
            f"AUC={test_tuned['roc_auc']:.4f} | "
            f"Thr={res['threshold']:.2f} | "
            f"Top={top['feature']} ({top['importance_pct']:.2f}%)"
        )

    holdout_df = pd.DataFrame(rows)
    fi_df = pd.concat(fi_list, ignore_index=True)
    detail_df = pd.concat(detail_list, ignore_index=True)

    holdout_df.to_csv(os.path.join(OUTPUT_DIR, "07_holdout_all_variants.csv"), index=False)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "08_feature_importance_all_variants.csv"), index=False)
    detail_df.to_csv(os.path.join(OUTPUT_DIR, "09_detail_score_all_variants.csv"), index=False)

    # Delta vs base
    base = holdout_df[holdout_df["variant"] == "BASE_TANPA_3"].iloc[0]
    delta_rows = []
    for _, row in holdout_df.iterrows():
        delta_rows.append({
            "variant": row["variant"],
            "delta_accuracy_vs_base": row["test_tuned_accuracy"] - base["test_tuned_accuracy"],
            "delta_f1_tidak_vs_base": row["test_tuned_f1_tidak"] - base["test_tuned_f1_tidak"],
            "delta_roc_auc_vs_base": row["test_tuned_roc_auc"] - base["test_tuned_roc_auc"],
            "delta_recall_tidak_vs_base": row["test_tuned_recall_tidak"] - base["test_tuned_recall_tidak"],
            "delta_precision_tidak_vs_base": row["test_tuned_precision_tidak"] - base["test_tuned_precision_tidak"],
            "top_score_feature": row["top_score_feature"],
            "top_score_importance_pct": row["top_score_importance_pct"],
        })
    pd.DataFrame(delta_rows).to_csv(os.path.join(OUTPUT_DIR, "10_delta_holdout_vs_base.csv"), index=False)

    # Plot holdout
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(holdout_df))
    w = 0.25

    ax.bar(x - w, holdout_df["test_tuned_accuracy"], width=w, label="Accuracy", edgecolor="white")
    ax.bar(x, holdout_df["test_tuned_f1_tidak"], width=w, label="F1 Tidak Layak", edgecolor="white")
    ax.bar(x + w, holdout_df["test_tuned_roc_auc"], width=w, label="ROC-AUC", edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(holdout_df["variant"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Hold-out Tuned: Uji Gaji, Atap, dan Baju pada 4 Skor Bobot Sama", fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "07_holdout_all_variants.png")

    return holdout_df, fi_df, result_map, detail_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — K-FOLD DAN MULTI-RS
# ══════════════════════════════════════════════════════════════════════════════

def kfold_variant(df_base: pd.DataFrame, variant: str) -> Dict[str, Any]:
    df_score, _ = build_variant_dataset(df_base, variant)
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

        params = CB_PARAMS.copy()
        params["random_seed"] = RANDOM_STATE + fold
        params["verbose"] = False

        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X_tr, y_tr),
            eval_set=Pool(X_val, y_val),
            plot=False,
        )

        prob_val = model.predict_proba(Pool(X_val, y_val))[:, 1]
        best_thr, best_val_f1 = tune_threshold_for_f1_tidak(y_val, prob_val)

        prob_test = model.predict_proba(Pool(X_test, y_test))[:, 1]
        pred_test = pred_from_threshold(prob_test, best_thr)

        metrics = compute_metrics(y_test, pred_test, prob_test)

        rows.append({
            "variant": variant,
            "fold": fold,
            "threshold_tuned": best_thr,
            "val_best_f1_tidak": best_val_f1,
            **metrics,
            "best_iteration": model.get_best_iteration(),
        })

    detail = pd.DataFrame(rows)
    agg = {"variant": variant}

    for metric in ["accuracy", "f1_tidak", "roc_auc", "precision_tidak", "recall_tidak"]:
        agg[f"{metric}_mean"] = detail[metric].mean()
        agg[f"{metric}_std"] = detail[metric].std()
        agg[f"{metric}_min"] = detail[metric].min()
        agg[f"{metric}_max"] = detail[metric].max()

    agg["threshold_mean"] = detail["threshold_tuned"].mean()
    agg["threshold_std"] = detail["threshold_tuned"].std()

    return {"detail": detail, "agg": agg}


def kfold_all(df_base: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 6 — K-FOLD VALIDATION")

    details = []
    aggs = []

    for variant in MODEL_VARIANTS:
        res = kfold_variant(df_base, variant)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<18} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "11_kfold_detail.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "12_kfold_summary.csv"), index=False)

    return detail_df, agg_df


def multi_rs_variant(df_base: pd.DataFrame, variant: str) -> Dict[str, Any]:
    rows = []

    for rs in MULTI_RS:
        res = train_variant(df_base, variant, random_state=rs)

        test_m = res["test_tuned_metrics"]
        train_m = res["train_tuned_metrics"]
        top = res["feature_importance"].iloc[0]

        rows.append({
            "variant": variant,
            "random_state": rs,
            "threshold_tuned": res["threshold"],
            **test_m,
            "gap_accuracy": abs(train_m["accuracy"] - test_m["accuracy"]),
            "gap_f1_tidak": abs(train_m["f1_tidak"] - test_m["f1_tidak"]),
            "gap_roc_auc": abs(train_m["roc_auc"] - test_m["roc_auc"]),
            **res["confusion_tuned"],
            "top_score_feature": top["feature"],
            "top_score_importance_pct": top["importance_pct"],
        })

    detail = pd.DataFrame(rows)
    agg = {"variant": variant}

    for metric in [
        "accuracy",
        "f1_tidak",
        "roc_auc",
        "precision_tidak",
        "recall_tidak",
        "gap_accuracy",
        "gap_f1_tidak",
        "gap_roc_auc",
    ]:
        agg[f"{metric}_mean"] = detail[metric].mean()
        agg[f"{metric}_std"] = detail[metric].std()
        agg[f"{metric}_min"] = detail[metric].min()
        agg[f"{metric}_max"] = detail[metric].max()

    agg["threshold_mean"] = detail["threshold_tuned"].mean()
    agg["threshold_std"] = detail["threshold_tuned"].std()

    return {"detail": detail, "agg": agg}


def multi_rs_all(df_base: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 7 — MULTI-RANDOM-STATE")

    details = []
    aggs = []

    for variant in MODEL_VARIANTS:
        res = multi_rs_variant(df_base, variant)
        details.append(res["detail"])
        aggs.append(res["agg"])

        print(
            f"  {variant:<18} F1 Tidak={res['agg']['f1_tidak_mean']:.4f} ± "
            f"{res['agg']['f1_tidak_std']:.4f} | AUC={res['agg']['roc_auc_mean']:.4f} | "
            f"Gap F1={res['agg']['gap_f1_tidak_mean']:.4f}"
        )

    detail_df = pd.concat(details, ignore_index=True)
    agg_df = pd.DataFrame(aggs)

    detail_df.to_csv(os.path.join(OUTPUT_DIR, "13_multi_rs_detail.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "14_multi_rs_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(agg_df["variant"], agg_df["f1_tidak_mean"], yerr=agg_df["f1_tidak_std"], edgecolor="white")
    ax.axhline(0.85, linestyle="--", color=WARNA["tidak"], label="Target 0.85")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean F1 Tidak Layak")
    ax.set_title("Multi-RS F1 Tidak Layak: Uji 3 Variabel", fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "14_multi_rs_f1_mean.png")

    return detail_df, agg_df


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — KEPUTUSAN KANDIDAT
# ══════════════════════════════════════════════════════════════════════════════

def pairwise_candidate_effect(
    candidate: str,
    metric_col: str,
    df: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    Menghitung dampak kandidat dengan membandingkan pasangan varian
    yang hanya berbeda pada kandidat tersebut.
    """
    if candidate == "atap":
        pairs = [
            ("BASE_TANPA_3", "PLUS_ATAP"),
            ("PLUS_BAJU", "PLUS_ATAP_BAJU"),
            ("PLUS_GAJI", "PLUS_ATAP_GAJI"),
            ("PLUS_BAJU_GAJI", "PLUS_ALL_3"),
        ]
    elif candidate == "mampu beli baju 2x setahun":
        pairs = [
            ("BASE_TANPA_3", "PLUS_BAJU"),
            ("PLUS_ATAP", "PLUS_ATAP_BAJU"),
            ("PLUS_GAJI", "PLUS_BAJU_GAJI"),
            ("PLUS_ATAP_GAJI", "PLUS_ALL_3"),
        ]
    elif candidate == "gaji":
        pairs = [
            ("BASE_TANPA_3", "PLUS_GAJI"),
            ("PLUS_ATAP", "PLUS_ATAP_GAJI"),
            ("PLUS_BAJU", "PLUS_BAJU_GAJI"),
            ("PLUS_ATAP_BAJU", "PLUS_ALL_3"),
        ]
    else:
        return []

    rows = []
    for base_v, plus_v in pairs:
        if base_v not in df["variant"].values or plus_v not in df["variant"].values:
            continue

        base_val = float(df.loc[df["variant"] == base_v, metric_col].iloc[0])
        plus_val = float(df.loc[df["variant"] == plus_v, metric_col].iloc[0])

        rows.append({
            "candidate": candidate,
            "metric": metric_col,
            "base_variant": base_v,
            "plus_variant": plus_v,
            "base_value": base_val,
            "plus_value": plus_val,
            "delta": plus_val - base_val,
        })

    return rows


def make_decision_table(
    crosstab_df: pd.DataFrame,
    one_df: pd.DataFrame,
    single_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sep("BAGIAN 8 — KEPUTUSAN AMBIL/Buang 3 VARIABEL")

    pair_rows = []

    metric_specs = [
        ("holdout", "test_tuned_f1_tidak", holdout_df),
        ("kfold", "f1_tidak_mean", kfold_df),
        ("multi_rs", "f1_tidak_mean", rs_df),
        ("holdout_auc", "test_tuned_roc_auc", holdout_df),
    ]

    for candidate in CANDIDATE_FEATURES:
        for source_name, metric_col, source_df in metric_specs:
            effects = pairwise_candidate_effect(candidate, metric_col, source_df)
            for r in effects:
                r["source"] = source_name
                pair_rows.append(r)

    pairwise_df = pd.DataFrame(pair_rows)
    pairwise_df.to_csv(os.path.join(OUTPUT_DIR, "15_pairwise_delta_kandidat.csv"), index=False)

    decision_rows = []

    for candidate in CANDIDATE_FEATURES:
        cand_pairs = pairwise_df[pairwise_df["candidate"] == candidate]

        holdout_delta_mean = cand_pairs[
            (cand_pairs["source"] == "holdout") &
            (cand_pairs["metric"] == "test_tuned_f1_tidak")
        ]["delta"].mean()

        kfold_delta_mean = cand_pairs[
            (cand_pairs["source"] == "kfold") &
            (cand_pairs["metric"] == "f1_tidak_mean")
        ]["delta"].mean()

        rs_delta_mean = cand_pairs[
            (cand_pairs["source"] == "multi_rs") &
            (cand_pairs["metric"] == "f1_tidak_mean")
        ]["delta"].mean()

        auc_delta_mean = cand_pairs[
            (cand_pairs["source"] == "holdout_auc") &
            (cand_pairs["metric"] == "test_tuned_roc_auc")
        ]["delta"].mean()

        one_row = one_df[one_df["feature"] == candidate]
        single_row = single_df[single_df["feature"] == candidate]
        cross = crosstab_df[crosstab_df["feature"] == candidate]

        one_acc = float(one_row["one_node_accuracy"].iloc[0]) if not one_row.empty else np.nan
        single_acc = float(single_row["accuracy"].iloc[0]) if not single_row.empty else np.nan
        single_f1 = float(single_row["f1_tidak"].iloc[0]) if not single_row.empty else np.nan
        max_dom_pct = float(cross["dominant_pct"].max()) if not cross.empty else np.nan

        red_flags = []
        positives = []

        if one_acc >= 0.95:
            red_flags.append("one-node sangat tinggi")
        elif one_acc >= 0.90:
            red_flags.append("one-node tinggi")

        if single_acc >= 0.95:
            red_flags.append("single-feature sangat tinggi")
        elif single_acc >= 0.90:
            red_flags.append("single-feature tinggi")

        if max_dom_pct >= 95:
            red_flags.append("kategori target hampir mutlak")
        elif max_dom_pct >= 90:
            red_flags.append("kategori target sangat dominan")

        if holdout_delta_mean > 0.02:
            positives.append("menaikkan F1 holdout")
        if kfold_delta_mean > 0.02:
            positives.append("menaikkan F1 K-Fold")
        if rs_delta_mean > 0.02:
            positives.append("menaikkan F1 Multi-RS")
        if auc_delta_mean > 0.02:
            positives.append("menaikkan ROC-AUC")

        if candidate == "gaji":
            if holdout_delta_mean > 0.02 or rs_delta_mean > 0.02:
                recommendation = "TETAP BUANG DARI FINAL"
                reason = "Walaupun mungkin membantu performa, gaji terlalu dekat dengan target kelayakan ekonomi."
            else:
                recommendation = "TETAP BUANG DARI FINAL"
                reason = "Tidak memberi keuntungan stabil dan tetap berisiko leakage ekonomi."
        elif candidate == "mampu beli baju 2x setahun":
            if len(positives) >= 3 and len(red_flags) == 0:
                recommendation = "BOLEH DIPERTIMBANGKAN, TAPI SANGAT HATI-HATI"
                reason = "Ada kenaikan stabil dan tidak ada red flag ekstrem."
            elif len(positives) >= 2 and "single-feature sangat tinggi" not in red_flags:
                recommendation = "BOLEH SEBAGAI EKSPERIMEN PEMBANDING, BELUM FINAL"
                reason = "Ada sinyal performa, tetapi variabel ini dekat dengan kemampuan ekonomi."
            else:
                recommendation = "BUANG DARI FINAL"
                reason = "Tidak memberi peningkatan stabil yang cukup untuk menanggung risiko target-proxy."
        else:  # atap
            if len(positives) >= 3 and len(red_flags) <= 1:
                recommendation = "LAYAK DIPERTIMBANGKAN MASUK FINAL"
                reason = "Memberi peningkatan cukup konsisten dan masih relevan secara domain hunian."
            elif len(positives) >= 2:
                recommendation = "BOLEH DIUJI LANJUT, BELUM FINAL"
                reason = "Ada sinyal positif, tetapi belum cukup kuat."
            else:
                recommendation = "LEBIH BAIK TETAP DIBUANG"
                reason = "Tidak memberi peningkatan performa/stabilitas yang jelas."

        decision_rows.append({
            "candidate": candidate,
            "holdout_f1_delta_mean": holdout_delta_mean,
            "kfold_f1_delta_mean": kfold_delta_mean,
            "multi_rs_f1_delta_mean": rs_delta_mean,
            "holdout_auc_delta_mean": auc_delta_mean,
            "one_node_accuracy": one_acc,
            "single_feature_accuracy": single_acc,
            "single_feature_f1_tidak": single_f1,
            "max_crosstab_dominant_pct": max_dom_pct,
            "red_flags": "; ".join(red_flags),
            "positive_signals": "; ".join(positives),
            "recommendation": recommendation,
            "reason": reason,
        })

    decision_df = pd.DataFrame(decision_rows)
    decision_df.to_csv(os.path.join(OUTPUT_DIR, "16_keputusan_ambil_balik_3variabel.csv"), index=False)

    print(decision_df.round(4).to_string(index=False))

    return decision_df, pairwise_df


def choose_best_variant(holdout_df: pd.DataFrame, kfold_df: pd.DataFrame, rs_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for variant in MODEL_VARIANTS:
        h = holdout_df[holdout_df["variant"] == variant].iloc[0]
        k = kfold_df[kfold_df["variant"] == variant].iloc[0]
        r = rs_df[rs_df["variant"] == variant].iloc[0]

        # Skor seleksi sederhana: lebih penting F1 Tidak, lalu AUC, penalti gap dan dominansi.
        selection_score = (
            0.35 * h["test_tuned_f1_tidak"] +
            0.25 * r["f1_tidak_mean"] +
            0.20 * k["f1_tidak_mean"] +
            0.10 * h["test_tuned_roc_auc"] +
            0.10 * r["roc_auc_mean"] -
            0.10 * h["gap_tuned_f1_tidak"] -
            0.05 * (h["top_score_importance_pct"] / 100)
        )

        rows.append({
            "variant": variant,
            "selection_score": selection_score,
            "holdout_f1_tidak": h["test_tuned_f1_tidak"],
            "kfold_f1_tidak_mean": k["f1_tidak_mean"],
            "multi_rs_f1_tidak_mean": r["f1_tidak_mean"],
            "holdout_auc": h["test_tuned_roc_auc"],
            "multi_rs_auc_mean": r["roc_auc_mean"],
            "gap_f1_tidak": h["gap_tuned_f1_tidak"],
            "top_score_feature": h["top_score_feature"],
            "top_score_importance_pct": h["top_score_importance_pct"],
            "threshold_tuned": h["threshold_tuned"],
        })

    out = pd.DataFrame(rows).sort_values("selection_score", ascending=False).reset_index(drop=True)
    out["rank"] = range(1, len(out) + 1)
    out.to_csv(os.path.join(OUTPUT_DIR, "17_ranking_varian_model.csv"), index=False)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — RINGKASAN
# ══════════════════════════════════════════════════════════════════════════════

def write_summary(
    holdout_df: pd.DataFrame,
    kfold_df: pd.DataFrame,
    rs_df: pd.DataFrame,
    decision_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
) -> None:
    sep("BAGIAN 9 — RINGKASAN AKHIR")

    best = ranking_df.iloc[0]

    lines = []
    lines.append("RINGKASAN — UJI AMBIL KEMBALI GAJI, ATAP, DAN MAMPU BELI BAJU")
    lines.append("=" * 92)
    lines.append("")
    lines.append("A. KONSEP")
    lines.append("-" * 92)
    lines.append("Model menggunakan 4 skor bobot sama.")
    lines.append("Variabel mentah tidak masuk langsung ke CatBoost.")
    lines.append("Arah skor: semakin tinggi skor = semakin rentan = semakin layak SKTM.")
    lines.append("Tujuan eksperimen adalah menguji apakah gaji, atap, dan mampu beli baju perlu")
    lines.append("dikembalikan sebagai komponen skor, bukan sebagai fitur mentah.")
    lines.append("")
    lines.append("B. VARIAN MODEL")
    lines.append("-" * 92)
    for variant, flags in MODEL_VARIANTS.items():
        lines.append(f"{variant}: gaji={flags['include_gaji']}, atap={flags['include_atap']}, baju={flags['include_baju']}")
    lines.append("")
    lines.append("C. HASIL HOLD-OUT TUNED")
    lines.append("-" * 92)
    for _, r in holdout_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['test_tuned_f1_tidak']:.4f}, "
            f"Acc={r['test_tuned_accuracy']:.4f}, AUC={r['test_tuned_roc_auc']:.4f}, "
            f"Thr={r['threshold_tuned']:.2f}, Top={r['top_score_feature']} ({r['top_score_importance_pct']:.2f}%)"
        )
    lines.append("")
    lines.append("D. HASIL K-FOLD")
    lines.append("-" * 92)
    for _, r in kfold_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}"
        )
    lines.append("")
    lines.append("E. HASIL MULTI-RANDOM-STATE")
    lines.append("-" * 92)
    for _, r in rs_df.iterrows():
        lines.append(
            f"{r['variant']}: F1 Tidak={r['f1_tidak_mean']:.4f} ± {r['f1_tidak_std']:.4f}, "
            f"AUC={r['roc_auc_mean']:.4f}, Gap F1={r['gap_f1_tidak_mean']:.4f}"
        )
    lines.append("")
    lines.append("F. KEPUTUSAN PER VARIABEL")
    lines.append("-" * 92)
    for _, r in decision_df.iterrows():
        lines.append(f"{r['candidate']}:")
        lines.append(f"  Rekomendasi : {r['recommendation']}")
        lines.append(f"  Alasan      : {r['reason']}")
        lines.append(f"  Delta F1 holdout rata : {r['holdout_f1_delta_mean']:.4f}")
        lines.append(f"  Delta F1 K-Fold rata  : {r['kfold_f1_delta_mean']:.4f}")
        lines.append(f"  Delta F1 Multi-RS rata: {r['multi_rs_f1_delta_mean']:.4f}")
        lines.append(f"  Red flags             : {r['red_flags']}")
        lines.append(f"  Positive signals      : {r['positive_signals']}")
        lines.append("")
    lines.append("G. RANKING VARIAN")
    lines.append("-" * 92)
    for _, r in ranking_df.iterrows():
        lines.append(
            f"Rank {int(r['rank'])}: {r['variant']} | selection_score={r['selection_score']:.4f} | "
            f"F1 Holdout={r['holdout_f1_tidak']:.4f} | F1 Multi-RS={r['multi_rs_f1_tidak_mean']:.4f}"
        )
    lines.append("")
    lines.append("H. VARIAN TERBAIK MENURUT SKOR SELEKSI")
    lines.append("-" * 92)
    lines.append(f"Varian terbaik sementara: {best['variant']}")
    lines.append("Catatan: keputusan final tetap harus mempertimbangkan alasan metodologis,")
    lines.append("khususnya risiko leakage pada gaji dan target-proxy pada mampu beli baju.")
    lines.append("")
    lines.append("I. FILE PENTING")
    lines.append("-" * 92)
    lines.append("- 04_crosstab_kandidat.csv")
    lines.append("- 05_one_node_corr_kandidat.csv")
    lines.append("- 06_single_feature_majority_kandidat.csv")
    lines.append("- 07_holdout_all_variants.csv")
    lines.append("- 08_feature_importance_all_variants.csv")
    lines.append("- 10_delta_holdout_vs_base.csv")
    lines.append("- 12_kfold_summary.csv")
    lines.append("- 14_multi_rs_summary.csv")
    lines.append("- 15_pairwise_delta_kandidat.csv")
    lines.append("- 16_keputusan_ambil_balik_3variabel.csv")
    lines.append("- 17_ranking_varian_model.csv")

    summary = "\n".join(lines)

    print(summary)

    with open(os.path.join(OUTPUT_DIR, "Z_RINGKASAN_UJI_3VARIABEL_BOBOT_SAMA.txt"), "w", encoding="utf-8") as f:
        f.write(summary)


def save_metadata(decision_df: pd.DataFrame, ranking_df: pd.DataFrame) -> None:
    meta = {
        "script": "eksperimen_4skor_bobot_sama_tes_3variabel.py",
        "drop_duplicates": DROP_DUPLICATES,
        "candidate_features": CANDIDATE_FEATURES,
        "fixed_removed_features": FIXED_REMOVED_FEATURES,
        "score_direction": "semakin tinggi skor = semakin rentan = semakin layak SKTM",
        "model_variants": MODEL_VARIANTS,
        "score_features": SCORE_FEATURES,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "multi_rs": MULTI_RS,
        "thresholds": THRESHOLDS.tolist(),
        "cb_params": CB_PARAMS,
        "decision": decision_df.to_dict(orient="records"),
        "ranking": ranking_df.to_dict(orient="records"),
        "note": "Script eksperimen. Tidak menimpa model final.",
    }

    with open(os.path.join(OUTPUT_DIR, "metadata_uji_3variabel_bobot_sama.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4, default=str)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    sep("MULAI EKSPERIMEN — 4 SKOR BOBOT SAMA, UJI 3 VARIABEL")

    df = load_and_clean()
    save_mapping_document()

    crosstab_df = candidate_crosstab(df)
    one_df = one_node_candidate_audit(df)
    single_df = single_feature_majority_audit(df)

    holdout_df, fi_df, result_map, detail_df = holdout_all_variants(df)
    kfold_detail_df, kfold_summary_df = kfold_all(df)
    multi_detail_df, multi_summary_df = multi_rs_all(df)

    decision_df, pairwise_df = make_decision_table(
        crosstab_df=crosstab_df,
        one_df=one_df,
        single_df=single_df,
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
    )

    ranking_df = choose_best_variant(
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
    )

    write_summary(
        holdout_df=holdout_df,
        kfold_df=kfold_summary_df,
        rs_df=multi_summary_df,
        decision_df=decision_df,
        ranking_df=ranking_df,
    )

    save_metadata(decision_df, ranking_df)

    sep("SELESAI")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Model kandidat: {MODEL_DIR}")
    print(f"  Durasi total  : {time.time() - start:.1f} detik")
    print("\n  File pertama yang harus dibaca:")
    print("  - Z_RINGKASAN_UJI_3VARIABEL_BOBOT_SAMA.txt")
    print("  - 16_keputusan_ambil_balik_3variabel.csv")
    print("  - 17_ranking_varian_model.csv")
    print("  - 07_holdout_all_variants.csv")
    print("  - 12_kfold_summary.csv")
    print("  - 14_multi_rs_summary.csv")


if __name__ == "__main__":
    main()
