"""
app.py — Streamlit SKTM Final 4 Skor
====================================

Aplikasi Streamlit untuk Sistem Rekomendasi Kelayakan SKTM berbasis CatBoost.

Pipeline final:
    22 kolom awal
    = 21 variabel administrasi + 1 target

    Cleaning:
        - gaji dibuang karena leakage
        - gaji untuk makan dibuang karena konstan
        - anggota keluarga penerima beasiswa dibuang karena konstan
        - duplikasi dibuang saat training/evaluasi

    Model final:
        18 variabel bersih → 4 skor komposit → CatBoost

Urutan fitur model WAJIB sama dengan training.py:
    1. skor_kondisi_hunian
    2. skor_kemampuan_dasar
    3. skor_aset_kendaraan
    4. skor_pendidikan_pekerjaan

Fitur aplikasi:
    - Dashboard
    - Analisis Pemohon
    - Data Pemohon
    - Riwayat Analisis
    - Detail Analisis
    - Cetak Draft SKTM
    - Ringkasan Model

Catatan:
    SHAP asli hanya level 4 skor karena model hanya menerima 4 skor.
    Drill-down di bawah setiap skor menampilkan variabel pembentuk skor,
    nilai variabel, skor komponen, dan kalimat interpretasi.

Jalankan:
    streamlit run src/app.py
atau:
    streamlit run app.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# IMPORT
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import uuid
import math
from pathlib import Path
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    from catboost import CatBoostClassifier, Pool
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False


try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.units import cm
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# KONFIGURASI DASAR
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="SKTM System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name.lower() == "src":
    BASE_DIR = SCRIPT_DIR.parent
else:
    BASE_DIR = SCRIPT_DIR

DATA_DIR = BASE_DIR / "app_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PEMOHON_DB = DATA_DIR / "data_pemohon.csv"
RIWAYAT_DB = DATA_DIR / "riwayat_analisis.csv"

OUTPUTS_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH_CANDIDATES = [
    MODEL_DIR / "catboost_final.cbm",
    BASE_DIR / "catboost_final.cbm",
    OUTPUTS_DIR / "training" / "catboost_model_4skor.cbm",
    OUTPUTS_DIR / "training" / "catboost_model.cbm",
]

METADATA_PATH_CANDIDATES = [
    MODEL_DIR / "model_metadata.pkl",
    OUTPUTS_DIR / "training" / "pipeline_meta.pkl",
    BASE_DIR / "model_metadata.pkl",
]

SHAP_IMPORTANCE_CANDIDATES = [
    OUTPUTS_DIR / "shap" / "S1_shap_feature_importance_global_4skor.csv",
]

ROBUSTNESS_SUMMARY_CANDIDATES = [
    OUTPUTS_DIR / "robustness" / "R7_checkpoint_summary.csv",
]

EVALUASI_METRIC_CANDIDATES = [
    OUTPUTS_DIR / "evaluasi" / "E1_metrik_test_set_dan_train.csv",
]

ABLATION_SUMMARY_CANDIDATES = [
    OUTPUTS_DIR / "ablation" / "A5_final_ablation_comparison.csv",
]


TARGET_COL = "status kelayakan"
LABEL_MAP = {"layak": 1, "tidak layak": 0}
LABEL_INV = {1: "Layak", 0: "Tidak Layak"}

SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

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

# Pilihan CRUD/Form disamakan dengan nilai yang memang ada pada dataset.
# Gaji, gaji untuk makan, dan anggota keluarga penerima beasiswa tetap boleh dicatat sebagai data administrasi,
# tetapi TIDAK dipakai sebagai fitur model final.
PILIHAN_DEFAULT = {
    "pekerjaan": ["buruh", "karyawan", "keamanan", "mandor", "pedagang", "pekerja jasa", "pekerja lepas", "pemulung", "pengemudi", "sektor agro", "tukang"],
    "gaji untuk makan": ["iya", "tidak"],
    "tempat tinggal": ["menumpang", "menyewa", "milik sendiri"],
    "atap": ["seng kualitas rendah", "seng kualitas baik"],
    "dinding": ["kayu", "tembok kualitas rendah", "tembok kualitas baik"],
    "dinding keseluruhan": ["plester", "beton"],
    "lantai": ["semen", "keramik"],
    "mampu berobat": ["tidak", "iya"],
    "pendidikan tertinggi": ["sd", "smp", "sma", "smk", "d3", "s1"],
    "mampu menyekolahkan anak": ["tidak", "iya"],
    "anggota keluarga penerima beasiswa": ["tidak", "iya"],
    "mampu beli makan yang bergizi": ["tidak", "iya"],
    "punya mobil": ["tidak", "iya"],
    "punya motor": ["tidak", "iya"],
    "kegunaan kenderaan": ["tidak punya kenderaan", "untuk bekerja", "untuk mobilitas"],
    "mampu beli baju 2x setahun": ["tidak", "iya"],
    "bahan bakar memasak sehari hari": ["kayu bakar", "gas 3 kg"],

    # Field numerik dibuat dropdown/rentang agar input konsisten dengan aturan skor.
    "gaji": ["0-500000", "500001-1000000", "1000001-1500000", "1500001-2000000", ">2000000"],
    "konsumsi listrik": ["0-450", "451-900", ">900"],
    "frekuensi makan per hari": ["≤2 kali", "3 kali atau lebih"],
    "jumlah kenderaan": ["0 kendaraan", "1 kendaraan", "2 kendaraan", "3 kendaraan", ">=4 kendaraan"],
}

NUMERIC_FIELDS = [
    "gaji",
    "konsumsi listrik",
    "frekuensi makan per hari",
    "jumlah kenderaan",
]

SCORE_DESCRIPTIONS = {
    "skor_kondisi_hunian": "menilai kualitas fisik dan kelayakan tempat tinggal.",
    "skor_kemampuan_dasar": "menilai pemenuhan kebutuhan dasar seperti pangan, kesehatan, energi rumah tangga, dan sandang.",
    "skor_aset_kendaraan": "menilai kepemilikan aset mobilitas/kendaraan.",
    "skor_pendidikan_pekerjaan": "menilai kapasitas ekonomi struktural melalui pekerjaan, pendidikan, pendidikan anak, dan konsumsi listrik.",
}

DEFAULT_THRESHOLD = 0.50


# ══════════════════════════════════════════════════════════════════════════════
# CSS — MENDekATI WIREFRAME
# ══════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
<style>
    :root {
        --bg: #f8fafc;
        --card: #ffffff;
        --border: #d9e2ec;
        --text: #0f172a;
        --muted: #64748b;
        --primary: #111827;
        --primary-soft: #e5e7eb;
        --green: #16a34a;
        --red: #dc2626;
        --blue: #2563eb;
        --orange: #f97316;
    }

    .stApp {
        background: var(--bg);
        color: var(--text);
    }

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e2e8f0;
        width: 245px !important;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.2rem;
    }

    .main .block-container {
        padding-top: 1.3rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1280px;
    }

    h1, h2, h3 {
        color: #0f172a;
        letter-spacing: -0.02em;
    }

    .page-title {
        font-size: 22px;
        font-weight: 800;
        margin-bottom: 6px;
        color: #0f172a;
    }

    .page-subtitle {
        font-size: 14px;
        color: #64748b;
        margin-bottom: 18px;
    }

    .card {
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 10px;
        padding: 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        min-height: 100px;
    }

    .card-small-title {
        color: #64748b;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 8px;
    }

    .card-value {
        color: #0f172a;
        font-size: 28px;
        font-weight: 900;
        line-height: 1.2;
    }

    .metric-card {
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    .metric-title {
        color: #64748b;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 26px;
        color: #0f172a;
        font-weight: 900;
    }

    .section-label {
        font-size: 13px;
        color: #334155;
        font-weight: 800;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin: 22px 0 12px 0;
    }

    .panel {
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    .result-layak {
        background: #ecfdf5;
        border: 1px solid #86efac;
        color: #166534;
        border-radius: 10px;
        padding: 18px;
        font-weight: 800;
    }

    .result-tidak {
        background: #fef2f2;
        border: 1px solid #fecaca;
        color: #991b1b;
        border-radius: 10px;
        padding: 18px;
        font-weight: 800;
    }

    .badge-layak {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        padding: 4px 9px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 800;
    }

    .badge-tidak {
        display: inline-block;
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
        padding: 4px 9px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 800;
    }

    .muted {
        color: #64748b;
        font-size: 13px;
    }

    .score-row {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 8px;
    }

    .component-line {
        font-size: 13px;
        color: #334155;
        padding: 7px 10px;
        border-left: 3px solid #cbd5e1;
        background: #f8fafc;
        margin-bottom: 6px;
        border-radius: 6px;
    }

    .warning-box {
        background: #fffbeb;
        border: 1px solid #fde68a;
        color: #92400e;
        padding: 12px 14px;
        border-radius: 8px;
        font-size: 13px;
        margin-top: 8px;
    }

    .info-box {
        background: #f8fafc;
        border: 1px solid #d9e2ec;
        color: #334155;
        padding: 12px 14px;
        border-radius: 8px;
        font-size: 13px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #d9e2ec;
        border-radius: 10px;
        overflow: hidden;
    }

    .stButton > button {
        background: #111827;
        color: white;
        border-radius: 8px;
        border: 1px solid #111827;
        padding: 0.45rem 0.9rem;
        font-weight: 700;
    }

    .stButton > button:hover {
        background: #1f2937;
        border-color: #1f2937;
        color: white;
    }

    .stDownloadButton > button {
        background: #111827;
        color: white;
        border-radius: 8px;
        border: 1px solid #111827;
        padding: 0.45rem 0.9rem;
        font-weight: 700;
    }

    [data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #d9e2ec !important;
        border-radius: 10px !important;
        margin-bottom: 10px;
        overflow: hidden;
    }

    [data-testid="stExpander"] details summary {
        font-weight: 800;
        color: #0f172a;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# FUNGSI MAPPING 18 VARIABEL → 4 SKOR
# ══════════════════════════════════════════════════════════════════════════════

def cat_score(value: Any, mapping: Dict[str, float], feature: str, default: float = 0.0) -> float:
    if pd.isna(value):
        return default

    key = str(value).strip().lower()
    return float(mapping.get(key, default))


def interpret_component_score(score_01: float) -> str:
    if score_01 >= 0.75:
        return "menunjukkan kerentanan tinggi"
    if score_01 >= 0.50:
        return "menunjukkan kerentanan sedang"
    if score_01 > 0:
        return "menunjukkan kerentanan rendah"
    return "tidak meningkatkan kerentanan"


def kalimat_komponen(component: str, input_value: Any, component_score: float, score_feature: str) -> str:
    nilai = "kosong" if pd.isna(input_value) else str(input_value)
    dampak = interpret_component_score(component_score)
    return f"{component_score:.2f} → {component} = {nilai}; komponen ini {dampak} pada {score_feature}."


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
    if pd.isna(v):
        return 0.0

    s = str(v).strip().lower()
    if s == "0-450":
        return 1.0
    if s == "451-900":
        return 0.5
    if s == ">900":
        return 0.0

    try:
        x = float(s.replace(",", "."))
    except Exception:
        return 0.0

    if x <= 450:
        return 1.0
    if x <= 900:
        return 0.5
    return 0.0


def map_tidak_mampu(v: Any, feature: str) -> float:
    return cat_score(v, {
        "iya": 0.0,
        "ya": 0.0,
        "tidak": 1.0,
        "tdk": 1.0,
    }, feature)


def map_frekuensi_makan(v: Any) -> float:
    if pd.isna(v):
        return 0.0

    s = str(v).strip().lower()
    if s in ["≤2 kali", "<=2 kali", "2 kali atau kurang", "1-2 kali"]:
        return 1.0
    if s in ["3 kali atau lebih", ">=3 kali", "≥3 kali"]:
        return 0.0

    try:
        x = int(float(s.replace(",", ".")))
    except Exception:
        return 0.0

    if x >= 3:
        return 0.0
    if x <= 2:
        return 1.0
    return 0.0


def map_punya_aset(v: Any, feature: str) -> float:
    return map_tidak_mampu(v, feature)


def map_jumlah_kenderaan(v: Any) -> float:
    if pd.isna(v):
        return 0.0

    s = str(v).strip().lower()

    if s == "0 kendaraan":
        return 1.0
    if s == "1 kendaraan":
        return 0.75
    if s == "2 kendaraan":
        return 0.50
    if s == "3 kendaraan":
        return 0.25
    if s in [">=4 kendaraan", "≥4 kendaraan", "4 kendaraan atau lebih"]:
        return 0.0

    try:
        x = int(float(s.replace(",", ".")))
    except Exception:
        return 0.0

    if x <= 0:
        return 1.0
    if x == 1:
        return 0.75
    if x == 2:
        return 0.50
    if x == 3:
        return 0.25
    return 0.0


def map_kegunaan_kenderaan(v: Any) -> float:
    return cat_score(v, {
        "tidak punya kenderaan": 1.0,
        "tidak punya kendaraan": 1.0,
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
    "skor_kondisi_hunian": [
        ("tempat tinggal", map_tempat_tinggal),
        ("atap", map_atap),
        ("dinding", map_dinding),
        ("dinding keseluruhan", map_dinding_keseluruhan),
        ("lantai", map_lantai),
    ],
    "skor_kemampuan_dasar": [
        ("frekuensi makan per hari", map_frekuensi_makan),
        ("mampu beli makan yang bergizi", lambda v: map_tidak_mampu(v, "mampu beli makan yang bergizi")),
        ("mampu berobat", lambda v: map_tidak_mampu(v, "mampu berobat")),
        ("bahan bakar memasak sehari hari", map_bahan_bakar),
        ("mampu beli baju 2x setahun", lambda v: map_tidak_mampu(v, "mampu beli baju 2x setahun")),
    ],
    "skor_aset_kendaraan": [
        ("punya mobil", lambda v: map_punya_aset(v, "punya mobil")),
        ("punya motor", lambda v: map_punya_aset(v, "punya motor")),
        ("jumlah kenderaan", map_jumlah_kenderaan),
        ("kegunaan kenderaan", map_kegunaan_kenderaan),
    ],
    "skor_pendidikan_pekerjaan": [
        ("pekerjaan", map_pekerjaan),
        ("pendidikan tertinggi", map_pendidikan),
        ("mampu menyekolahkan anak", lambda v: map_tidak_mampu(v, "mampu menyekolahkan anak")),
        ("konsumsi listrik", map_listrik),
    ],
}


def build_scores(input_data: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    score_values = {}
    component_rows = []

    for score_name, components in SCORE_COMPONENTS.items():
        n_comp = len(components)
        weight = 1 / n_comp
        comp_scores = []

        for component_name, func in components:
            raw_value = input_data.get(component_name)
            comp_score = float(func(raw_value))
            comp_scores.append(comp_score)

            component_rows.append({
                "score_feature": score_name,
                "score_description": SCORE_DESCRIPTIONS.get(score_name, "-"),
                "component": component_name,
                "input_value": raw_value,
                "component_score_0_1": comp_score,
                "component_weight": weight,
                "weighted_component_score_0_100": comp_score * weight * 100,
                "component_sentence": kalimat_komponen(component_name, raw_value, comp_score, score_name),
            })

        score_values[score_name] = round(float(np.mean(comp_scores)) * 100, 4)

    X = pd.DataFrame([{col: score_values[col] for col in SCORE_FEATURES}])
    detail = pd.DataFrame(component_rows)

    return X, detail


# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL DAN DATA
# ══════════════════════════════════════════════════════════════════════════════

def find_existing(candidates: List[Path]) -> Path | None:
    for p in candidates:
        if Path(p).exists():
            return Path(p)
    return None


@st.cache_resource(show_spinner=False)
def load_model():
    if not CATBOOST_AVAILABLE:
        return None, None

    model_path = find_existing(MODEL_PATH_CANDIDATES)
    if model_path is None:
        return None, None

    model = CatBoostClassifier()
    model.load_model(str(model_path))
    return model, model_path


@st.cache_data(show_spinner=False)
def load_metadata():
    meta_path = find_existing(METADATA_PATH_CANDIDATES)
    if meta_path is None:
        return {}, None

    try:
        meta = joblib.load(meta_path)
        if not isinstance(meta, dict):
            meta = {}
        return meta, meta_path
    except Exception:
        return {}, meta_path


def get_threshold() -> float:
    meta, _ = load_metadata()
    try:
        return float(meta.get("selected_threshold", DEFAULT_THRESHOLD))
    except Exception:
        return DEFAULT_THRESHOLD


def predict_with_model(X: pd.DataFrame) -> Dict[str, Any]:
    model, model_path = load_model()
    threshold = get_threshold()

    if model is None:
        # Fallback rule kalau model belum ada.
        avg_score = float(X[SCORE_FEATURES].mean(axis=1).iloc[0])
        prob_layak = min(max(avg_score / 100, 0.05), 0.95)
        pred = 1 if prob_layak >= threshold else 0
        return {
            "model_available": False,
            "model_path": None,
            "threshold": threshold,
            "prob_layak": prob_layak,
            "prob_tidak": 1 - prob_layak,
            "prediction": pred,
            "prediction_label": LABEL_INV[pred],
            "shap_score_df": build_fallback_shap(X, prob_layak),
            "base_value": 0.0,
        }

    X = X[SCORE_FEATURES].copy()
    prob_layak = float(model.predict_proba(Pool(X))[:, 1][0])
    pred = 1 if prob_layak >= threshold else 0
    shap_score_df, base_value = compute_local_shap(model, X)

    return {
        "model_available": True,
        "model_path": str(model_path),
        "threshold": threshold,
        "prob_layak": prob_layak,
        "prob_tidak": 1 - prob_layak,
        "prediction": pred,
        "prediction_label": LABEL_INV[pred],
        "shap_score_df": shap_score_df,
        "base_value": base_value,
    }


def compute_local_shap(model, X: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    try:
        shap_raw = model.get_feature_importance(Pool(X), type="ShapValues")
        shap_raw = np.asarray(shap_raw)

        if shap_raw.ndim == 2:
            shap_values = shap_raw[0, :-1]
            base_value = float(shap_raw[0, -1])
        elif shap_raw.ndim == 3:
            if shap_raw.shape[0] == len(X):
                class_idx = 1 if shap_raw.shape[1] > 1 else 0
                arr = shap_raw[0, class_idx, :]
            else:
                class_idx = 1 if shap_raw.shape[0] > 1 else 0
                arr = shap_raw[class_idx, 0, :]
            shap_values = arr[:-1]
            base_value = float(arr[-1])
        else:
            shap_values = np.zeros(len(SCORE_FEATURES))
            base_value = 0.0

        rows = []
        for col, shap_val in zip(SCORE_FEATURES, shap_values):
            rows.append({
                "score_feature": col,
                "score_value_0_100": float(X[col].iloc[0]),
                "shap_value": float(shap_val),
                "abs_shap": abs(float(shap_val)),
                "arah": "mendorong_layak" if shap_val > 0 else "mendorong_tidak_layak",
                "score_description": SCORE_DESCRIPTIONS.get(col, "-"),
            })

        df = pd.DataFrame(rows).sort_values("abs_shap", ascending=False)
        return df, base_value

    except Exception:
        return build_fallback_shap(X, float(X.mean(axis=1).iloc[0] / 100)), 0.0


def build_fallback_shap(X: pd.DataFrame, prob_layak: float) -> pd.DataFrame:
    # Fallback visual kalau model belum ada. Bukan SHAP asli.
    scores = X[SCORE_FEATURES].iloc[0]
    centered = scores - 50
    vals = centered / 250
    rows = []
    for col in SCORE_FEATURES:
        shap_val = float(vals[col])
        rows.append({
            "score_feature": col,
            "score_value_0_100": float(scores[col]),
            "shap_value": shap_val,
            "abs_shap": abs(shap_val),
            "arah": "mendorong_layak" if shap_val > 0 else "mendorong_tidak_layak",
            "score_description": SCORE_DESCRIPTIONS.get(col, "-"),
        })
    return pd.DataFrame(rows).sort_values("abs_shap", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE CSV SEDERHANA
# ══════════════════════════════════════════════════════════════════════════════

def init_db():
    if not PEMOHON_DB.exists():
        pd.DataFrame(columns=[
            "pemohon_id",
            "nama pemohon",
            "nik",
            "alamat",
            "created_at",
            *RAW_21_FEATURES,
            "gaji_kategori",
            "konsumsi_listrik_representatif",
            "frekuensi_makan_representatif",
            "jumlah_kenderaan_representatif",
        ]).to_csv(PEMOHON_DB, index=False)

    if not RIWAYAT_DB.exists():
        pd.DataFrame(columns=[
            "analysis_id",
            "pemohon_id",
            "tanggal_analisis",
            "nama pemohon",
            "nik",
            "alamat",
            "hasil_prediksi",
            "prob_layak",
            "prob_tidak",
            "threshold",
            "skor_kondisi_hunian",
            "skor_kemampuan_dasar",
            "skor_aset_kendaraan",
            "skor_pendidikan_pekerjaan",
            "status_pdf",
            "input_json",
            "score_detail_json",
            "shap_json",
        ]).to_csv(RIWAYAT_DB, index=False)


def read_csv_safe(path: Path) -> pd.DataFrame:
    init_db()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def save_pemohon(input_data: Dict[str, Any]) -> str:
    df = read_csv_safe(PEMOHON_DB)
    pemohon_id = str(uuid.uuid4())[:8]

    row = {
        "pemohon_id": pemohon_id,
        "nama pemohon": input_data.get("nama pemohon", ""),
        "nik": input_data.get("nik", ""),
        "alamat": input_data.get("alamat", ""),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    for col in RAW_21_FEATURES:
        row[col] = input_data.get(col, "")

    for col in ["gaji_kategori", "konsumsi_listrik_representatif", "frekuensi_makan_representatif", "jumlah_kenderaan_representatif"]:
        row[col] = input_data.get(col, "")

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(PEMOHON_DB, index=False)
    return pemohon_id


def save_riwayat(
    pemohon_id: str,
    input_data: Dict[str, Any],
    X: pd.DataFrame,
    detail_df: pd.DataFrame,
    pred_result: Dict[str, Any],
) -> str:
    df = read_csv_safe(RIWAYAT_DB)
    analysis_id = str(uuid.uuid4())[:8]

    shap_df = pred_result.get("shap_score_df", pd.DataFrame())

    row = {
        "analysis_id": analysis_id,
        "pemohon_id": pemohon_id,
        "tanggal_analisis": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nama pemohon": input_data.get("nama pemohon", ""),
        "nik": input_data.get("nik", ""),
        "alamat": input_data.get("alamat", ""),
        "hasil_prediksi": pred_result.get("prediction_label", "-"),
        "prob_layak": pred_result.get("prob_layak", 0),
        "prob_tidak": pred_result.get("prob_tidak", 0),
        "threshold": pred_result.get("threshold", DEFAULT_THRESHOLD),
        "skor_kondisi_hunian": float(X["skor_kondisi_hunian"].iloc[0]),
        "skor_kemampuan_dasar": float(X["skor_kemampuan_dasar"].iloc[0]),
        "skor_aset_kendaraan": float(X["skor_aset_kendaraan"].iloc[0]),
        "skor_pendidikan_pekerjaan": float(X["skor_pendidikan_pekerjaan"].iloc[0]),
        "status_pdf": "Belum dicetak",
        "input_json": json.dumps(input_data, ensure_ascii=False),
        "score_detail_json": detail_df.to_json(orient="records", force_ascii=False),
        "shap_json": shap_df.to_json(orient="records", force_ascii=False),
    }

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(RIWAYAT_DB, index=False)
    return analysis_id


def update_pdf_status(analysis_id: str, status: str = "Sudah dicetak"):
    df = read_csv_safe(RIWAYAT_DB)
    if "analysis_id" in df.columns:
        df.loc[df["analysis_id"].astype(str) == str(analysis_id), "status_pdf"] = status
        df.to_csv(RIWAYAT_DB, index=False)


# ══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def page_header(title: str, subtitle: str | None = None):
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def metric_card(title: str, value: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(label: str):
    if str(label).lower() == "layak":
        return '<span class="badge-layak">LAYAK</span>'
    return '<span class="badge-tidak">TIDAK LAYAK</span>'


def make_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    temp = df.sort_values(x_col, ascending=True)
    ax.barh(temp[y_col], temp[x_col])
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(x_col)
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    return fig


def parse_json_records(value: Any) -> pd.DataFrame:
    try:
        if pd.isna(value):
            return pd.DataFrame()
    except Exception:
        pass

    try:
        data = json.loads(value)
        return pd.DataFrame(data)
    except Exception:
        return pd.DataFrame()


def render_score_expanders(X: pd.DataFrame, detail_df: pd.DataFrame, shap_df: pd.DataFrame | None = None):
    st.markdown('<div class="section-label">Drill-down 4 Skor Komposit</div>', unsafe_allow_html=True)

    shap_map = {}
    arah_map = {}
    if shap_df is not None and not shap_df.empty:
        shap_map = shap_df.set_index("score_feature")["shap_value"].to_dict()
        arah_map = shap_df.set_index("score_feature")["arah"].to_dict()

    for score in SCORE_FEATURES:
        score_val = float(X[score].iloc[0])
        shap_val = shap_map.get(score, None)
        arah = arah_map.get(score, "-")

        shap_text = ""
        if shap_val is not None:
            shap_text = f" | SHAP: {shap_val:+.4f} | {arah}"

        with st.expander(f"▼ {score} | Skor: {score_val:.2f}{shap_text}", expanded=False):
            st.markdown(f'<div class="muted">{SCORE_DESCRIPTIONS.get(score, "-")}</div>', unsafe_allow_html=True)
            st.write("")

            part = detail_df[detail_df["score_feature"] == score].copy()
            if part.empty:
                st.info("Detail komponen tidak tersedia.")
                continue

            for _, row in part.iterrows():
                st.markdown(
                    f"""
                    <div class="component-line">
                        <b>{row['component_score_0_1']:.2f} → {row['component']} = {row['input_value']}</b><br>
                        {row['component_sentence']}<br>
                        <span class="muted">Bobot: {row['component_weight']:.2f} | Kontribusi ke skor: {row['weighted_component_score_0_100']:.2f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_shap_score_table(shap_df: pd.DataFrame):
    if shap_df is None or shap_df.empty:
        st.info("SHAP belum tersedia.")
        return

    df_show = shap_df[["score_feature", "score_value_0_100", "shap_value", "arah"]].copy()
    df_show["score_value_0_100"] = df_show["score_value_0_100"].round(2)
    df_show["shap_value"] = df_show["shap_value"].round(4)

    st.dataframe(df_show, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    temp = df_show.sort_values("shap_value")
    colors = ["#16a34a" if v > 0 else "#dc2626" for v in temp["shap_value"]]
    ax.barh(temp["score_feature"], temp["shap_value"], color=colors)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("SHAP Local — 4 Skor", fontweight="bold")
    ax.set_xlabel("SHAP value")
    st.pyplot(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# FORM INPUT
# ══════════════════════════════════════════════════════════════════════════════

def select_from_dataset(label: str, field: str, index: int = 0, disabled: bool = False, key: str | None = None):
    return st.selectbox(label, PILIHAN_DEFAULT[field], index=index, disabled=disabled, key=key)


def input_form():
    with st.form("form_analisis_pemohon", clear_on_submit=False):
        st.markdown("#### Formulir Data Pemohon")
        st.caption("Semua pilihan dibuat dropdown agar konsisten dengan nilai dataset dan aturan skor. Yang diketik manual hanya nama, NIK, dan alamat.")
        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            nama = st.text_input("Nama pemohon", placeholder="[ Input ]")
            nik = st.text_input("NIK", placeholder="[ Input ]")
            alamat = st.text_area("Alamat", placeholder="[ Input ]", height=80)

            pekerjaan = select_from_dataset("Pekerjaan", "pekerjaan", index=0)
            gaji_label = select_from_dataset("Gaji", "gaji", index=0)
            gaji_untuk_makan = select_from_dataset("Gaji untuk makan", "gaji untuk makan", index=0)

            pendidikan = select_from_dataset("Pendidikan tertinggi", "pendidikan tertinggi", index=0)
            mampu_sekolah = select_from_dataset("Mampu menyekolahkan anak", "mampu menyekolahkan anak", index=0)
            anggota_beasiswa = select_from_dataset("Anggota keluarga penerima beasiswa", "anggota keluarga penerima beasiswa", index=0)

            tempat_tinggal = select_from_dataset("Tempat tinggal", "tempat tinggal", index=0)
            atap = select_from_dataset("Atap", "atap", index=0)
            dinding = select_from_dataset("Dinding", "dinding", index=0)
            dinding_keseluruhan = select_from_dataset("Dinding keseluruhan", "dinding keseluruhan", index=0)
            lantai = select_from_dataset("Lantai", "lantai", index=0)

        with col2:
            konsumsi_listrik_label = select_from_dataset("Konsumsi listrik", "konsumsi listrik", index=1)
            frekuensi_makan_label = select_from_dataset("Frekuensi makan per hari", "frekuensi makan per hari", index=1)

            mampu_gizi = select_from_dataset("Mampu beli makan yang bergizi", "mampu beli makan yang bergizi", index=0)
            mampu_berobat = select_from_dataset("Mampu berobat", "mampu berobat", index=0)
            mampu_baju = select_from_dataset("Mampu beli baju 2x setahun", "mampu beli baju 2x setahun", index=0)
            bahan_bakar = select_from_dataset("Bahan bakar memasak sehari hari", "bahan bakar memasak sehari hari", index=0)

            punya_mobil = select_from_dataset("Punya mobil", "punya mobil", index=0)
            punya_motor = select_from_dataset("Punya motor", "punya motor", index=0)

            kegunaan_kenderaan = select_from_dataset("Kegunaan kenderaan", "kegunaan kenderaan", index=0)
            tidak_punya_kenderaan = kegunaan_kenderaan == "tidak punya kenderaan"

            if tidak_punya_kenderaan:
                jumlah_kenderaan_label = select_from_dataset(
                    "Jumlah kenderaan",
                    "jumlah kenderaan",
                    index=0,
                    disabled=True,
                )
                st.caption("Jumlah kendaraan otomatis 0 karena kegunaan kendaraan dipilih 'tidak punya kenderaan'.")
            else:
                jumlah_kenderaan_label = select_from_dataset(
                    "Jumlah kenderaan",
                    "jumlah kenderaan",
                    index=1,
                    disabled=False,
                )

        submitted = st.form_submit_button("Analisis Kelayakan")

    # Nilai label tetap disimpan agar drill-down sesuai bahasa pengguna.
    # Nilai representatif juga disediakan untuk data administrasi jika suatu saat perlu.
    input_data = {
        "nama pemohon": nama,
        "nik": nik,
        "alamat": alamat,
        "pekerjaan": pekerjaan,
        "gaji": angka_dari_label_rentang(gaji_label),
        "gaji_kategori": gaji_label,
        "gaji untuk makan": gaji_untuk_makan,
        "pendidikan tertinggi": pendidikan,
        "mampu menyekolahkan anak": mampu_sekolah,
        "anggota keluarga penerima beasiswa": anggota_beasiswa,
        "tempat tinggal": tempat_tinggal,
        "atap": atap,
        "dinding": dinding,
        "dinding keseluruhan": dinding_keseluruhan,
        "lantai": lantai,
        "konsumsi listrik": konsumsi_listrik_label,
        "konsumsi_listrik_representatif": angka_dari_label_rentang(konsumsi_listrik_label),
        "frekuensi makan per hari": frekuensi_makan_label,
        "frekuensi_makan_representatif": angka_dari_label_rentang(frekuensi_makan_label),
        "mampu beli makan yang bergizi": mampu_gizi,
        "mampu berobat": mampu_berobat,
        "mampu beli baju 2x setahun": mampu_baju,
        "bahan bakar memasak sehari hari": bahan_bakar,
        "punya mobil": punya_mobil,
        "punya motor": punya_motor,
        "jumlah kenderaan": jumlah_kenderaan_label,
        "jumlah_kenderaan_representatif": angka_dari_label_rentang(jumlah_kenderaan_label),
        "kegunaan kenderaan": kegunaan_kenderaan,
    }

    return submitted, input_data


# ══════════════════════════════════════════════════════════════════════════════
# HALAMAN
# ══════════════════════════════════════════════════════════════════════════════

def page_dashboard():
    page_header(
        "Sistem Rekomendasi Kelayakan SKTM",
        "Sistem pendukung keputusan berbasis machine learning untuk membantu penentuan kelayakan penerima Surat Keterangan Tidak Mampu (SKTM).",
    )

    pemohon_df = read_csv_safe(PEMOHON_DB)
    riwayat_df = read_csv_safe(RIWAYAT_DB)

    total_pemohon = len(pemohon_df)
    total_analisis = len(riwayat_df)

    if not riwayat_df.empty and "hasil_prediksi" in riwayat_df.columns:
        jumlah_layak = int((riwayat_df["hasil_prediksi"].astype(str).str.lower() == "layak").sum())
        jumlah_tidak = int((riwayat_df["hasil_prediksi"].astype(str).str.lower() == "tidak layak").sum())
    else:
        jumlah_layak = 0
        jumlah_tidak = 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Pemohon", f"{total_pemohon:,}")
    with c2:
        metric_card("Total Analisis", f"{total_analisis:,}")
    with c3:
        metric_card("Jumlah Layak", f"{jumlah_layak:,}")
    with c4:
        metric_card("Jumlah Tidak Layak", f"{jumlah_tidak:,}")

    st.markdown('<div class="section-label">Performa Model</div>', unsafe_allow_html=True)

    metrics = load_model_metrics()
    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card("Accuracy", metrics["accuracy"])
    with m2:
        metric_card("F1-score (Tidak Layak)", metrics["f1_tidak"])
    with m3:
        metric_card("ROC-AUC", metrics["roc_auc"])

    st.markdown('<div class="section-label">Ringkasan Interpretasi</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Fitur Paling Berpengaruh")
        imp_df = load_feature_importance()
        if not imp_df.empty:
            for i, row in imp_df.head(5).reset_index(drop=True).iterrows():
                name = row.get("fitur", row.get("feature", "-"))
                pct = row.get("importance_pct", None)
                if pct is not None and not pd.isna(pct):
                    st.markdown(f"**{i+1}.** `{name}` — {float(pct):.1f}%")
                else:
                    st.markdown(f"**{i+1}.** `{name}`")
        else:
            for i, name in enumerate(SCORE_FEATURES, 1):
                st.markdown(f"**{i}.** `{name}`")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### SHAP Feature Importance")
        imp_df = load_feature_importance()
        if not imp_df.empty:
            plot_df = imp_df.copy()
            if "mean_abs_shap" in plot_df.columns:
                x_col = "mean_abs_shap"
            elif "importance_pct" in plot_df.columns:
                x_col = "importance_pct"
            else:
                numeric_cols = plot_df.select_dtypes(include=[np.number]).columns.tolist()
                x_col = numeric_cols[0] if numeric_cols else None

            y_col = "fitur" if "fitur" in plot_df.columns else "feature"
            if x_col and y_col in plot_df.columns:
                fig = make_bar_chart(plot_df, x_col, y_col, "Feature Importance 4 Skor")
                st.pyplot(fig, use_container_width=True)
            else:
                st.info("Data feature importance belum tersedia.")
        else:
            st.info("Jalankan interpretasi_shap.py dulu agar grafik SHAP global muncul.")
        st.markdown("</div>", unsafe_allow_html=True)


def load_model_metrics() -> Dict[str, str]:
    # Default dari hasil ablation final, biar dashboard tidak kosong.
    metrics = {
        "accuracy": "93.0%",
        "f1_tidak": "0.81",
        "roc_auc": "0.88",
    }

    path = find_existing(ABLATION_SUMMARY_CANDIDATES)
    if path is not None:
        try:
            df = pd.read_csv(path)
            full = df[df["variant_name"] == "FULL_4_SKOR"]
            if not full.empty:
                row = full.iloc[0]
                metrics["accuracy"] = f"{float(row['multi_test_accuracy_mean']) * 100:.1f}%"
                metrics["f1_tidak"] = f"{float(row['multi_test_f1_tidak_mean']):.2f}"
                metrics["roc_auc"] = f"{float(row['multi_test_roc_auc_mean']):.2f}"
                return metrics
        except Exception:
            pass

    path = find_existing(ROBUSTNESS_SUMMARY_CANDIDATES)
    if path is not None:
        try:
            df = pd.read_csv(path)
            last = df.iloc[-1]
            metrics["accuracy"] = f"{float(last['accuracy_mean']) * 100:.1f}%"
            metrics["f1_tidak"] = f"{float(last['f1_tidak_mean']):.2f}"
            metrics["roc_auc"] = f"{float(last['roc_auc_mean']):.2f}"
            return metrics
        except Exception:
            pass

    return metrics


def load_feature_importance() -> pd.DataFrame:
    path = find_existing(SHAP_IMPORTANCE_CANDIDATES)
    if path is not None:
        try:
            return pd.read_csv(path)
        except Exception:
            pass

    return pd.DataFrame({
        "fitur": SCORE_FEATURES,
        "importance_pct": [32.9, 31.4, 7.4, 28.3],
    })


def page_analisis_pemohon():
    page_header("Analisis Pemohon")

    with st.container():
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        submitted, input_data = input_form()
        st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        if not input_data.get("nama pemohon") or not input_data.get("nik"):
            st.warning("Nama pemohon dan NIK sebaiknya diisi. Ya, identitas itu lumayan penting untuk surat resmi.")
            return

        X, detail_df = build_scores(input_data)
        pred_result = predict_with_model(X)

        pemohon_id = save_pemohon(input_data)
        analysis_id = save_riwayat(pemohon_id, input_data, X, detail_df, pred_result)

        st.session_state["last_analysis_id"] = analysis_id
        st.session_state["last_input_data"] = input_data
        st.session_state["last_X"] = X
        st.session_state["last_detail_df"] = detail_df
        st.session_state["last_pred_result"] = pred_result

        render_analysis_result(input_data, X, detail_df, pred_result, analysis_id)


def build_draft_sktm_from_analysis(input_data: Dict[str, Any], X: pd.DataFrame, pred_result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "nama": input_data.get("nama pemohon", "-"),
        "nik": input_data.get("nik", "-"),
        "alamat": input_data.get("alamat", "-"),
        "hasil": pred_result.get("prediction_label", "-"),
        "prob_layak": float(pred_result.get("prob_layak", 0)),
        "prob_tidak": float(pred_result.get("prob_tidak", 0)),
        "threshold": float(pred_result.get("threshold", DEFAULT_THRESHOLD)),
        "tanggal": datetime.now().strftime("%d-%m-%Y"),
        "skor_kondisi_hunian": float(X["skor_kondisi_hunian"].iloc[0]),
        "skor_kemampuan_dasar": float(X["skor_kemampuan_dasar"].iloc[0]),
        "skor_aset_kendaraan": float(X["skor_aset_kendaraan"].iloc[0]),
        "skor_pendidikan_pekerjaan": float(X["skor_pendidikan_pekerjaan"].iloc[0]),
    }


def create_draft_sktm_pdf_bytes(input_data: Dict[str, Any], X: pd.DataFrame, pred_result: Dict[str, Any]) -> bytes:
    data = build_draft_sktm_from_analysis(input_data, X, pred_result)

    if not REPORTLAB_AVAILABLE:
        # Fallback minimal kalau reportlab belum dipasang. Namanya tetap .pdf tidak ideal,
        # jadi app akan menampilkan instruksi install reportlab sebelum tombol PDF aktif.
        return b""

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCenter",
        parent=styles["Title"],
        alignment=1,
        fontSize=14,
        leading=18,
        spaceAfter=14,
    )
    normal = ParagraphStyle(
        "NormalCustom",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
    )
    small = ParagraphStyle(
        "SmallCustom",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#475569"),
    )

    story = []
    story.append(Paragraph("DRAFT SURAT KETERANGAN TIDAK MAMPU", title_style))
    story.append(Paragraph("Sistem Rekomendasi Kelayakan SKTM", normal))
    story.append(Spacer(1, 0.35 * cm))

    identitas = [
        ["Nama", ":", data["nama"]],
        ["NIK", ":", data["nik"]],
        ["Alamat", ":", data["alamat"]],
        ["Tanggal Analisis", ":", data["tanggal"]],
    ]

    t_identitas = Table(identitas, colWidths=[4.0 * cm, 0.4 * cm, 10.5 * cm])
    t_identitas.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_identitas)
    story.append(Spacer(1, 0.45 * cm))

    story.append(Paragraph("Hasil Rekomendasi Sistem", styles["Heading3"]))

    hasil_table = [
        ["Hasil Prediksi", data["hasil"]],
        ["Probabilitas Layak", f"{data['prob_layak']:.2%}"],
        ["Probabilitas Tidak Layak", f"{data['prob_tidak']:.2%}"],
        ["Threshold Model", f"{data['threshold']:.2f}"],
    ]
    t_hasil = Table(hasil_table, colWidths=[6.0 * cm, 8.0 * cm])
    t_hasil.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ecfdf5")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#94a3b8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(t_hasil)
    story.append(Spacer(1, 0.45 * cm))

    story.append(Paragraph("Ringkasan 4 Skor Komposit", styles["Heading3"]))
    skor_table = [
        ["Skor", "Nilai"],
        ["Kondisi Hunian", f"{data['skor_kondisi_hunian']:.2f}"],
        ["Kemampuan Dasar", f"{data['skor_kemampuan_dasar']:.2f}"],
        ["Aset Kendaraan", f"{data['skor_aset_kendaraan']:.2f}"],
        ["Pendidikan-Pekerjaan", f"{data['skor_pendidikan_pekerjaan']:.2f}"],
    ]
    t_skor = Table(skor_table, colWidths=[7.0 * cm, 7.0 * cm])
    t_skor.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#94a3b8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(t_skor)
    story.append(Spacer(1, 0.45 * cm))

    story.append(Paragraph(
        "Catatan: Dokumen ini merupakan draft pendukung berdasarkan hasil sistem rekomendasi. "
        "Keputusan akhir dan verifikasi lapangan tetap berada pada petugas berwenang.",
        small,
    ))

    story.append(Spacer(1, 1.2 * cm))
    tanda_tangan = [
        ["Petugas", "", "Mengetahui"],
        ["", "", ""],
        ["", "", ""],
        ["(____________________)", "", "(____________________)"],
    ]
    t_ttd = Table(tanda_tangan, colWidths=[6.0 * cm, 2.0 * cm, 6.0 * cm])
    t_ttd.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 1), (-1, 2), 28),
    ]))
    story.append(t_ttd)

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def mark_pdf_printed_callback(analysis_id: str | None):
    if analysis_id:
        update_pdf_status(analysis_id, "Sudah dicetak")


def render_analysis_result(input_data, X, detail_df, pred_result, analysis_id=None):
    st.markdown('<div class="section-label">Hasil Analisis</div>', unsafe_allow_html=True)

    label = pred_result["prediction_label"]
    prob_layak = pred_result["prob_layak"]
    prob_tidak = pred_result["prob_tidak"]

    result_class = "result-layak" if label == "Layak" else "result-tidak"

    st.markdown(
        f"""
        <div class="{result_class}">
            Hasil Prediksi: {label.upper()}<br>
            <span style="font-size:13px;font-weight:600;">
                Probabilitas Layak: {prob_layak:.2%} | Probabilitas Tidak Layak: {prob_tidak:.2%}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Skor Kondisi Hunian", f"{float(X['skor_kondisi_hunian'].iloc[0]):.2f}")
    with c2:
        metric_card("Skor Kemampuan Dasar", f"{float(X['skor_kemampuan_dasar'].iloc[0]):.2f}")
    with c3:
        metric_card("Skor Aset Kendaraan", f"{float(X['skor_aset_kendaraan'].iloc[0]):.2f}")
    with c4:
        metric_card("Skor Pendidikan-Pekerjaan", f"{float(X['skor_pendidikan_pekerjaan'].iloc[0]):.2f}")

    if not pred_result.get("model_available", False):
        st.markdown(
            """
            <div class="warning-box">
                Model CatBoost belum ditemukan. Hasil ini memakai fallback berbasis rata-rata skor.
                Letakkan file <b>catboost_final.cbm</b> di folder <b>models/</b> agar prediksi memakai model final asli.
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3 = st.tabs(["Drill-down Skor", "SHAP Local", "Data Input"])

    with tab1:
        render_score_expanders(X, detail_df, pred_result.get("shap_score_df"))

    with tab2:
        st.markdown('<div class="info-box">SHAP asli hanya level 4 skor. Komponen di bawah skor adalah drill-down pembentuk skor, bukan SHAP independen variabel mentah.</div>', unsafe_allow_html=True)
        st.write("")
        render_shap_score_table(pred_result.get("shap_score_df"))

    with tab3:
        input_df = pd.DataFrame([input_data]).T.reset_index()
        input_df.columns = ["Field", "Nilai"]
        st.dataframe(input_df, use_container_width=True, hide_index=True)

    if label == "Layak":
        st.markdown('<div class="section-label">Cetak Draft SKTM</div>', unsafe_allow_html=True)
        if REPORTLAB_AVAILABLE:
            pdf_bytes = create_draft_sktm_pdf_bytes(input_data, X, pred_result)
            safe_nama = str(input_data.get("nama pemohon", "pemohon")).replace(" ", "_").lower()
            st.download_button(
                "Download Draft SKTM PDF",
                data=pdf_bytes,
                file_name=f"draft_sktm_{safe_nama}_{analysis_id or 'baru'}.pdf",
                mime="application/pdf",
                on_click=mark_pdf_printed_callback,
                args=(analysis_id,),
            )
        else:
            st.warning("Fitur PDF membutuhkan library reportlab. Install dulu dengan: pip install reportlab")
    else:
        st.markdown(
            """
            <div class="info-box">
                Opsi cetak draft PDF tidak ditampilkan karena hasil prediksi adalah <b>Tidak Layak</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analysis_id:
        st.success(f"Analisis tersimpan dengan ID: {analysis_id}")


def page_data_pemohon():
    page_header("Data Pemohon")

    df = read_csv_safe(PEMOHON_DB)

    col1, col2 = st.columns([3, 1])
    with col1:
        keyword = st.text_input("Cari pemohon...", placeholder="Cari berdasarkan nama atau NIK")
    with col2:
        st.write("")
        st.write("")
        show_all = st.button("Refresh")

    if not df.empty and keyword:
        mask = (
            df["nama pemohon"].astype(str).str.contains(keyword, case=False, na=False)
            | df["nik"].astype(str).str.contains(keyword, case=False, na=False)
        )
        df = df[mask]

    if df.empty:
        st.info("Belum ada data pemohon. Tambahkan melalui halaman Analisis Pemohon.")
    else:
        show_cols = ["pemohon_id", "nama pemohon", "nik", "alamat", "pekerjaan", "created_at"]
        show_cols = [c for c in show_cols if c in df.columns]
        st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

    with st.expander("Tambah pemohon manual", expanded=False):
        submitted, input_data = input_form()
        if submitted:
            pemohon_id = save_pemohon(input_data)
            st.success(f"Data pemohon tersimpan: {pemohon_id}")
            st.rerun()


def page_riwayat_analisis():
    page_header("Riwayat Analisis")

    df = read_csv_safe(RIWAYAT_DB)

    col1, col2 = st.columns([3, 1])
    with col1:
        keyword = st.text_input("Cari berdasarkan nama atau NIK...", key="search_riwayat")
    with col2:
        status = st.selectbox("Status", ["Semua", "Layak", "Tidak Layak"])

    if not df.empty:
        if keyword:
            mask = (
                df["nama pemohon"].astype(str).str.contains(keyword, case=False, na=False)
                | df["nik"].astype(str).str.contains(keyword, case=False, na=False)
            )
            df = df[mask]

        if status != "Semua":
            df = df[df["hasil_prediksi"].astype(str).str.lower() == status.lower()]

    if df.empty:
        st.info("Belum ada riwayat analisis.")
        return

    show_df = df.copy()
    show_df["prob_layak"] = pd.to_numeric(show_df["prob_layak"], errors="coerce").map(lambda x: f"{x:.0%}" if pd.notna(x) else "-")
    show_cols = ["analysis_id", "tanggal_analisis", "nama pemohon", "nik", "hasil_prediksi", "prob_layak", "status_pdf"]
    show_cols = [c for c in show_cols if c in show_df.columns]
    st.dataframe(show_df[show_cols], use_container_width=True, hide_index=True)


def page_detail_analisis():
    page_header("Detail Analisis")

    df = read_csv_safe(RIWAYAT_DB)

    if df.empty:
        st.info("Belum ada analisis yang bisa ditampilkan.")
        return

    options = [
        f"{row['analysis_id']} | {row['nama pemohon']} | {row['tanggal_analisis']} | {row['hasil_prediksi']}"
        for _, row in df.iterrows()
    ]

    selected = st.selectbox("Pilih riwayat analisis", options)
    analysis_id = selected.split("|")[0].strip()

    row = df[df["analysis_id"].astype(str) == analysis_id].iloc[0]

    input_data = json.loads(row["input_json"])
    X = pd.DataFrame([{
        "skor_kondisi_hunian": row["skor_kondisi_hunian"],
        "skor_kemampuan_dasar": row["skor_kemampuan_dasar"],
        "skor_aset_kendaraan": row["skor_aset_kendaraan"],
        "skor_pendidikan_pekerjaan": row["skor_pendidikan_pekerjaan"],
    }])[SCORE_FEATURES]

    detail_df = parse_json_records(row["score_detail_json"])
    shap_df = parse_json_records(row["shap_json"])

    pred_result = {
        "prediction_label": row["hasil_prediksi"],
        "prob_layak": float(row["prob_layak"]),
        "prob_tidak": float(row["prob_tidak"]),
        "threshold": float(row["threshold"]),
        "model_available": True,
        "shap_score_df": shap_df,
    }

    render_analysis_result(input_data, X, detail_df, pred_result)


def build_draft_sktm(row: pd.Series) -> str:
    nama = row.get("nama pemohon", "-")
    nik = row.get("nik", "-")
    alamat = row.get("alamat", "-")
    hasil = row.get("hasil_prediksi", "-")
    prob = float(row.get("prob_layak", 0))

    tanggal = datetime.now().strftime("%d-%m-%Y")

    draft = f"""
DRAFT SURAT KETERANGAN TIDAK MAMPU

Yang bertanda tangan di bawah ini menerangkan bahwa:

Nama            : {nama}
NIK             : {nik}
Alamat          : {alamat}

Berdasarkan hasil analisis sistem rekomendasi kelayakan SKTM, pemohon tersebut memperoleh hasil:

Hasil Prediksi  : {hasil}
Probabilitas Layak : {prob:.2%}

Catatan:
Hasil ini merupakan rekomendasi pendukung keputusan dan bukan keputusan mutlak.
Verifikasi lapangan serta keputusan akhir tetap berada pada petugas berwenang.

Tanggal cetak: {tanggal}

Petugas,

(____________________)
"""
    return draft.strip()


def page_cetak_draft():
    page_header("Cetak Draft SKTM")

    df = read_csv_safe(RIWAYAT_DB)

    if df.empty:
        st.info("Belum ada riwayat analisis untuk dicetak.")
        return

    options = [
        f"{row['analysis_id']} | {row['nama pemohon']} | {row['tanggal_analisis']} | {row['hasil_prediksi']}"
        for _, row in df.iterrows()
    ]

    selected = st.selectbox("Pilih data analisis", options)
    analysis_id = selected.split("|")[0].strip()
    row = df[df["analysis_id"].astype(str) == analysis_id].iloc[0]

    draft = build_draft_sktm(row)

    st.text_area("Preview Draft SKTM", draft, height=420)

    col1, col2 = st.columns([1, 3])
    with col1:
        st.download_button(
            "Download Draft TXT",
            data=draft.encode("utf-8"),
            file_name=f"draft_sktm_{analysis_id}.txt",
            mime="text/plain",
        )
    with col2:
        if st.button("Tandai Sudah Dicetak"):
            update_pdf_status(analysis_id)
            st.success("Status cetak diperbarui.")
            st.rerun()


def page_ringkasan_model():
    page_header("Ringkasan Model")

    model, model_path = load_model()
    meta, meta_path = load_metadata()

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### Informasi Model")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Nama Model", "CatBoostClassifier")
    with c2:
        metric_card("Dataset", "SKTM Final 4 Skor")
    with c3:
        metric_card("Total Fitur", "4 Skor")
    with c4:
        metric_card("Status Model", "Ada" if model is not None else "Belum Ada")

    st.write("")
    st.markdown(f"**Model path:** `{model_path if model_path else 'Tidak ditemukan'}`")
    st.markdown(f"**Metadata path:** `{meta_path if meta_path else 'Tidak ditemukan'}`")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-label">Metrik Performa</div>', unsafe_allow_html=True)
    metrics = load_model_metrics()

    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card("Accuracy", metrics["accuracy"])
    with m2:
        metric_card("F1-score (Kelas Tidak Layak)", metrics["f1_tidak"])
    with m3:
        metric_card("ROC-AUC", metrics["roc_auc"])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Fitur Paling Berpengaruh")
        imp_df = load_feature_importance()
        st.dataframe(imp_df.head(10), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Catatan Penggunaan")
        st.markdown(
            """
            <div class="info-box">
            Model digunakan sebagai alat bantu rekomendasi untuk mempercepat proses seleksi,
            bukan sebagai keputusan mutlak. Verifikasi lapangan dan keputusan akhir tetap berada
            pada petugas berwenang.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("#### Struktur Skor")
        for score in SCORE_FEATURES:
            with st.expander(score):
                st.write(SCORE_DESCRIPTIONS.get(score, "-"))
                st.write(", ".join([c[0] for c in SCORE_COMPONENTS[score]]))
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR DAN MAIN
# ══════════════════════════════════════════════════════════════════════════════

def sidebar_nav():
    st.sidebar.markdown("### SKTM System")
    st.sidebar.caption("Final 4 Skor CatBoost")
    st.sidebar.divider()

    pages = {
        "Dashboard": "▦ Dashboard",
        "Analisis Pemohon": "☤ Analisis Pemohon",
        "Data Pemohon": "☷ Data Pemohon",
        "Riwayat Analisis": "↺ Riwayat Analisis",
        "Detail Analisis": "☷ Detail Analisis",
        "Ringkasan Model": "⚙ Ringkasan Model",
    }

    selected_label = st.sidebar.radio(
        "Menu",
        list(pages.values()),
        label_visibility="collapsed",
    )

    for key, label in pages.items():
        if selected_label == label:
            return key

    return "Dashboard"


def main():
    init_db()

    page = sidebar_nav()

    if page == "Dashboard":
        page_dashboard()
    elif page == "Analisis Pemohon":
        page_analisis_pemohon()
    elif page == "Data Pemohon":
        page_data_pemohon()
    elif page == "Riwayat Analisis":
        page_riwayat_analisis()
    elif page == "Detail Analisis":
        page_detail_analisis()
    elif page == "Ringkasan Model":
        page_ringkasan_model()


if __name__ == "__main__":
    main()
