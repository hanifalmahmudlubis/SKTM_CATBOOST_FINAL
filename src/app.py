from __future__ import annotations
import re
import html

import json
import time
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    from catboost import CatBoostClassifier, Pool
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.lib.units import cm
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Sistem Rekomendasi Kelayakan SKTM",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# MODERN WHITE UI — FIXED LIGHT THEME
# ══════════════════════════════════════════════════════════════════════════════
THEME_TOKENS = {
    "light": {
        "bg": "#FFFFFF", "surface": "#FFFFFF", "side": "#F0F2F6", "side-active": "#FFFFFF",
        "text": "#1F2937", "strong": "#111827", "muted": "#5B6474", "border": "#E3E6EB",
        "track": "#E8EBF0", "field": "#FFFFFF", "field-border": "#CDD2DA",
        "accent": "#1D4ED8", "pos": "#166534", "neg": "#B42318",
        "pos-text": "#166534", "neg-text": "#9F1C12",
        "ok-bg": "#E7F6EC", "ok-border": "#B7E2C4", "ok-ink": "#14532D",
        "no-bg": "#FDECEA", "no-border": "#F1B8B2", "no-ink": "#7A1A10",
        "warn-bg": "#FFF7E6", "warn-ink": "#713F12",
        "cm-good": "#DCE7FF", "cm-fn-bg": "#FFF1E0", "cm-fn-ink": "#7C2D12",
    },
    "dark": {
        "bg": "#0F1420", "surface": "#161C2A", "side": "#121826", "side-active": "#1E2638",
        "text": "#E5E7EB", "strong": "#F9FAFB", "muted": "#A3ABB9", "border": "#2A3244",
        "track": "#2A3244", "field": "#1B2232", "field-border": "#364056",
        "accent": "#7AA2FF", "pos": "#4ADE80", "neg": "#F87171",
        "pos-text": "#86EFAC", "neg-text": "#FCA5A5",
        "ok-bg": "#12301E", "ok-border": "#1F5133", "ok-ink": "#BBF7D0",
        "no-bg": "#3A1717", "no-border": "#5C2626", "no-ink": "#FECACA",
        "warn-bg": "#3A2C12", "warn-ink": "#FDE68A",
        "cm-good": "#1E2B4D", "cm-fn-bg": "#3A2814", "cm-fn-ink": "#FDBA74",
    },
}


def is_dark_mode() -> bool:
    return bool(st.session_state.get("dark_mode", False))


def inject_css():
    """Tema terang/gelap. Warna kustom memakai variabel CSS --sk-*; mode dipilih dari sakelar di sidebar."""
    tokens = THEME_TOKENS["dark" if is_dark_mode() else "light"]
    css_vars = "".join(f"--sk-{k}:{v};" for k, v in tokens.items())

    base_css = """
        .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1100px; }
        section[data-testid="stSidebar"] .stRadio label { min-height: 40px; align-items: center; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        .sk-eyebrow { color:var(--sk-accent); font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; margin-bottom:4px; }
        .sk-title { font-size:2rem; font-weight:700; line-height:1.2; margin:0 0 6px; color:var(--sk-strong); }
        .sk-sub { color:var(--sk-muted); font-size:1rem; line-height:1.55; margin:0 0 18px; }
        .sk-muted { color:var(--sk-muted); font-size:.9rem; }

        .sk-pill { display:inline-block; padding:3px 11px; border-radius:999px; font-size:.85rem; font-weight:600; white-space:nowrap; }
        .sk-ok { background:var(--sk-ok-bg); color:var(--sk-pos-text); }
        .sk-no { background:var(--sk-no-bg); color:var(--sk-neg-text); }
        .sk-up { color:var(--sk-pos-text); }
        .sk-down { color:var(--sk-neg-text); }

        .sk-brand-logo { width:36px; height:36px; border-radius:9px; background:var(--sk-accent); color:var(--sk-bg); display:grid; place-items:center; font-weight:700; }

        .sk-banner { border-radius:14px; padding:22px 24px; margin:4px 0 14px; }
        .sk-banner.ok { background:var(--sk-ok-bg); border:1px solid var(--sk-ok-border); color:var(--sk-ok-ink); }
        .sk-banner.no { background:var(--sk-no-bg); border:1px solid var(--sk-no-border); color:var(--sk-no-ink); }
        .sk-banner .who { font-size:.92rem; font-weight:600; }
        .sk-banner .verdict { font-size:1.9rem; font-weight:700; line-height:1.2; margin:2px 0 16px; }
        .sk-track { position:relative; height:12px; border-radius:6px; background:var(--sk-surface); }
        .sk-fill { height:12px; border-radius:6px; }
        .sk-banner.ok .sk-fill { background:var(--sk-pos); }
        .sk-banner.no .sk-fill { background:var(--sk-neg); }
        .sk-mark { position:absolute; top:-5px; width:2px; height:22px; background:var(--sk-strong); }
        .sk-scale { display:flex; justify-content:space-between; font-size:.82rem; margin-top:6px; }

        .sk-bar-row { margin-bottom:14px; }
        .sk-bar-head { display:flex; justify-content:space-between; font-size:.95rem; margin-bottom:5px; }
        .sk-bar-bg { height:9px; border-radius:5px; background:var(--sk-track); }
        .sk-bar { height:9px; border-radius:5px; }
        .sk-bar-note { font-size:.82rem; color:var(--sk-muted); margin-top:3px; }

        .sk-sec-head { display:flex; justify-content:space-between; align-items:baseline; gap:10px; flex-wrap:wrap; margin-bottom:4px; }
        .sk-sec-title { font-size:1.15rem; font-weight:700; color:var(--sk-strong); }
        .sk-badge { font-size:.8rem; font-weight:600; padding:3px 10px; border-radius:999px; background:var(--sk-side); color:var(--sk-text); white-space:nowrap; }
        .sk-badge.done { background:var(--sk-ok-bg); color:var(--sk-pos-text); }

        .sk-dl dt { font-size:.8rem; color:var(--sk-muted); }
        .sk-dl dd { margin:0 0 10px; font-size:.95rem; }

        .sk-cm { display:grid; grid-template-columns:120px 1fr 1fr; gap:6px; font-size:.9rem; }
        .sk-cm div { border-radius:8px; padding:12px; text-align:center; }
        .sk-cm b { font-size:1.35rem; }
        .sk-cm .good { background:var(--sk-cm-good); color:var(--sk-text); }
        .sk-cm .fp { background:var(--sk-no-bg); color:var(--sk-neg-text); }
        .sk-cm .fn { background:var(--sk-cm-fn-bg); color:var(--sk-cm-fn-ink); }
    """

    # Komponen bawaan Streamlit mengikuti tema bawaan (terang), jadi untuk mode
    # gelap warnanya ditimpa di sini.
    dark_css = """
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--sk-bg); color: var(--sk-text); }
        [data-testid="stHeader"] { background: var(--sk-bg); }
        [data-testid="stHeader"] button, [data-testid="stHeader"] svg { color: var(--sk-text); fill: var(--sk-text); }
        section[data-testid="stSidebar"] { background: var(--sk-side); }
        section[data-testid="stSidebar"] * { color: var(--sk-text); }
        .stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] {
            color: var(--sk-text);
        }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--sk-muted); }
        .stApp hr { border-color: var(--sk-border); }

        [data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--sk-border) !important; background: var(--sk-surface); }
        [data-testid="stExpander"] details { border-color: var(--sk-border); background: var(--sk-surface); }
        [data-testid="stExpander"] summary:hover { color: var(--sk-accent); }
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] p { color: var(--sk-text); }
        [data-testid="stMetricDelta"] { color: var(--sk-muted) !important; }

        .stTextInput input, .stTextArea textarea, .stNumberInput input,
        .stSelectbox [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="base-input"] {
            background: var(--sk-field) !important; color: var(--sk-text) !important; border-color: var(--sk-field-border) !important;
        }
        .stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--sk-muted) !important; }
        [data-baseweb="popover"] ul, [data-baseweb="menu"], [data-baseweb="popover"] li { background: var(--sk-surface) !important; color: var(--sk-text) !important; }
        [data-baseweb="popover"] li:hover { background: var(--sk-side-active) !important; }
        [data-baseweb="popover"] > div, [data-testid="stPopoverBody"] { background: var(--sk-surface) !important; color: var(--sk-text); border-color: var(--sk-border) !important; }

        button[kind="secondary"], button[kind="secondaryFormSubmit"], [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-segmented_control"], [data-testid="stPopover"] button {
            background: var(--sk-field) !important; color: var(--sk-text) !important; border-color: var(--sk-field-border) !important;
        }
        [data-testid="stBaseButton-segmented_controlActive"] {
            background: var(--sk-cm-good) !important; color: var(--sk-accent) !important; border-color: var(--sk-accent) !important;
        }
        button:disabled, [data-testid^="stBaseButton"]:disabled { opacity: .6; }

        .stTabs [data-baseweb="tab-list"] { border-bottom-color: var(--sk-border); }
        .stTabs [data-baseweb="tab"] { color: var(--sk-muted); background: transparent; }
        .stTabs [aria-selected="true"] { color: var(--sk-accent) !important; }

        [data-testid="stAlert"] { background: var(--sk-warn-bg); color: var(--sk-warn-ink); }
        [data-testid="stAlert"] * { color: inherit; }

        /* Tabel digambar di canvas dan tidak membaca CSS; dibalik warnanya agar gelap. */
        [data-testid="stDataFrame"] { filter: invert(0.92) hue-rotate(180deg); }
    """

    st.markdown(
        f"<style>:root{{{css_vars}}}{base_css}{dark_css if is_dark_mode() else ''}</style>",
        unsafe_allow_html=True,
    )

inject_css()

# ══════════════════════════════════════════════════════════════════════════════
# PATHS & CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
APP_DATA_DIR = BASE_DIR / "app_data"
APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_XLSX = APP_DATA_DIR / "database_sktm.xlsx"
LEGACY_RIWAYAT_CSV = APP_DATA_DIR / "riwayat_analisis.csv"

MODEL_CANDIDATES = [
    BASE_DIR / "models" / "catboost_final.cbm",
    BASE_DIR / "catboost_final.cbm",
    BASE_DIR / "outputs" / "training" / "catboost_model_4skor.cbm",
    BASE_DIR / "outputs" / "training" / "catboost_model.cbm",
]
META_CANDIDATES = [
    BASE_DIR / "models" / "model_metadata.pkl",
    BASE_DIR / "model_metadata.pkl",
    BASE_DIR / "outputs" / "training" / "pipeline_meta.pkl",
]
SHAP_IMPORTANCE_CANDIDATES = [
    BASE_DIR / "outputs" / "shap" / "S1_shap_feature_importance_global_4skor.csv",
]
TRAINING_IMPORTANCE_CANDIDATES = [
    BASE_DIR / "outputs" / "training" / "14_feature_importance_4_skor.csv",
    BASE_DIR / "outputs" / "training" / "E7_feature_importance_4_skor.csv",
]
ROBUSTNESS_IMPORTANCE_CANDIDATES = [
    BASE_DIR / "outputs" / "robustness" / "R8_feature_importance_stability.csv",
]
ABLATION_CANDIDATES = [BASE_DIR / "outputs" / "ablation" / "A5_final_ablation_comparison.csv"]
EVALUASI_CANDIDATES = [BASE_DIR / "outputs" / "evaluasi" / "E1_metrik_test_set_dan_train.csv"]
KFOLD_EVALUASI_CANDIDATES = [BASE_DIR / "outputs" / "evaluasi" / "E4_kfold_agregat.csv"]
MULTI_EVALUASI_CANDIDATES = [BASE_DIR / "outputs" / "evaluasi" / "E5_multi_rs_summary.csv"]
ROBUSTNESS_CANDIDATES = [
    BASE_DIR / "outputs" / "robustness" / "R7_checkpoint_summary.csv",
    BASE_DIR / "outputs" / "robustness" / "R_laporan_analisis_robustness.txt",
]

LABEL_INV = {1: "Layak", 0: "Tidak Layak"}
DEFAULT_THRESHOLD = 0.53

SCORE_FEATURES = ["skor_kondisi_hunian", "skor_kemampuan_dasar", "skor_aset_kendaraan", "skor_pendidikan_pekerjaan"]
SCORE_TITLES = {
    "skor_kondisi_hunian": "Kondisi Hunian",
    "skor_kemampuan_dasar": "Kemampuan Dasar",
    "skor_aset_kendaraan": "Aset Kendaraan",
    "skor_pendidikan_pekerjaan": "Pendidikan & Pekerjaan",
}
SCORE_DESCRIPTIONS = {
    "skor_kondisi_hunian": "Kualitas fisik rumah dan fasilitas dasar hunian, termasuk konsumsi listrik.",
    "skor_kemampuan_dasar": "Pemenuhan kebutuhan dasar: pangan, kesehatan, bahan bakar memasak, dan sandang.",
    "skor_aset_kendaraan": "Kepemilikan aset mobilitas atau kendaraan.",
    "skor_pendidikan_pekerjaan": "Kapasitas pendidikan keluarga dan stabilitas pekerjaan.",
}

# Label form menggunakan Bahasa Indonesia yang lebih baku.
# Nilai yang dikirim ke fungsi scoring tetap dinormalisasi melalui FORM_VALUE_NORMALIZATION
# sehingga kompatibel dengan mapping/model lama.
PILIHAN = {
    "pekerjaan": ["Buruh", "Karyawan", "Petugas Keamanan", "Mandor", "Pedagang", "Pekerja Jasa", "Pekerja Lepas", "Pemulung", "Pengemudi", "Sektor Agro", "Tukang"],
    "gaji": ["Rp0–Rp500.000", "Rp500.001–Rp1.000.000", "Rp1.000.001–Rp1.500.000", "Rp1.500.001–Rp2.000.000", "> Rp2.000.000"],
    "gaji untuk makan": ["Ya", "Tidak"],
    "tempat tinggal": ["Menumpang", "Menyewa", "Milik Sendiri"],
    "atap": ["Seng Kualitas Rendah", "Seng Kualitas Baik"],
    "dinding": ["Kayu", "Tembok Kualitas Rendah", "Tembok Kualitas Baik"],
    "dinding keseluruhan": ["Plester", "Beton"],
    "lantai": ["Semen", "Keramik"],
    "konsumsi listrik": ["0–450 VA", "451–900 VA", "> 900 VA"],
    "mampu berobat": ["Tidak", "Ya"],
    "pendidikan tertinggi": ["SD", "SMP", "SMA", "SMK", "D3", "S1"],
    "mampu menyekolahkan anak": ["Tidak", "Ya"],
    "anggota keluarga penerima beasiswa": ["Tidak", "Ya"],
    "frekuensi makan per hari": ["≤ 2 kali", "3 kali atau lebih"],
    "mampu beli makan yang bergizi": ["Tidak", "Ya"],
    "punya mobil": ["Tidak", "Ya"],
    "punya motor": ["Tidak", "Ya"],
    "kegunaan kenderaan": ["Tidak memiliki kendaraan", "Untuk bekerja", "Untuk mobilitas"],
    "jumlah kenderaan": ["0 kendaraan", "1 kendaraan", "2 kendaraan atau lebih"],
    "mampu beli baju 2x setahun": ["Tidak", "Ya"],
    "bahan bakar memasak sehari hari": ["Kayu bakar", "Gas 3 kg"],
}

FORM_DISPLAY_NAMES = {
    "nama": "Nama Lengkap Pemohon",
    "nik": "NIK",
    "alamat": "Alamat Lengkap",
    "pekerjaan": "Pekerjaan",
    "gaji": "Gaji",
    "gaji untuk makan": "Gaji untuk Makan",
    "tempat tinggal": "Tempat Tinggal",
    "atap": "Atap",
    "dinding": "Dinding",
    "dinding keseluruhan": "Dinding Keseluruhan",
    "lantai": "Lantai",
    "konsumsi listrik": "Konsumsi Listrik",
    "mampu berobat": "Mampu Berobat",
    "pendidikan tertinggi": "Pendidikan Tertinggi",
    "mampu menyekolahkan anak": "Mampu Menyekolahkan Anak",
    "anggota keluarga penerima beasiswa": "Anggota Keluarga Penerima Beasiswa",
    "frekuensi makan per hari": "Frekuensi Makan per Hari",
    "mampu beli makan yang bergizi": "Mampu Membeli Makanan Bergizi",
    "punya mobil": "Kepemilikan Mobil",
    "punya motor": "Kepemilikan Motor",
    "kegunaan kenderaan": "Kegunaan Kendaraan",
    "jumlah kenderaan": "Jumlah Kendaraan",
    "mampu beli baju 2x setahun": "Mampu Membeli Baju 2 Kali Setahun",
    "bahan bakar memasak sehari hari": "Bahan Bakar Memasak Sehari-hari",
}

FORM_VALUE_NORMALIZATION = {
    "ya": "iya",
    "tidak": "tidak",
    "petugas keamanan": "keamanan",
    "menumpang": "menumpang",
    "menyewa": "menyewa",
    "milik sendiri": "milik sendiri",
    "seng kualitas rendah": "seng kualitas rendah",
    "seng kualitas baik": "seng kualitas baik",
    "kayu": "kayu",
    "tembok kualitas rendah": "tembok kualitas rendah",
    "tembok kualitas baik": "tembok kualitas baik",
    "plester": "plester",
    "beton": "beton",
    "semen": "semen",
    "keramik": "keramik",
    "tidak memiliki kendaraan": "tidak punya kenderaan",
    "untuk bekerja": "untuk bekerja",
    "untuk mobilitas": "untuk mobilitas",
    "0 kendaraan": "0 kendaraan",
    "1 kendaraan": "1 kendaraan",
    "2 kendaraan atau lebih": "2 kendaraan atau lebih",
    "kayu bakar": "kayu bakar",
    "gas 3 kg": "gas 3 kg",
    "buruh": "buruh",
    "karyawan": "karyawan",
    "mandor": "mandor",
    "pedagang": "pedagang",
    "pekerja jasa": "pekerja jasa",
    "pekerja lepas": "pekerja lepas",
    "pemulung": "pemulung",
    "pengemudi": "pengemudi",
    "sektor agro": "sektor agro",
    "tukang": "tukang",
    "sd": "sd",
    "smp": "smp",
    "sma": "sma",
    "smk": "smk",
    "d3": "d3",
    "s1": "s1",
    "0–450 va": "0-450",
    "451–900 va": "451-900",
    "> 900 va": ">900",
    "rp0–rp500.000": "0-500000",
    "rp500.001–rp1.000.000": "500001-1000000",
    "rp1.000.001–rp1.500.000": "1000001-1500000",
    "rp1.500.001–rp2.000.000": "1500001-2000000",
    "> rp2.000.000": ">2000000",
    "≤ 2 kali": "≤2 kali",
    "3 kali atau lebih": "3 kali atau lebih",
}

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def blank(v: Any) -> bool:
    return v is None or str(v).strip() == ""

def n(v: Any) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip().lower()

def cs(v: Any, mp: Dict[str, float], default: float = 0.0) -> float:
    return float(mp.get(n(v), default))


def angka_dari_label(v: Any, default: float = 0.0) -> float:
    """
    Konversi label dropdown di app menjadi angka representatif agar rule training tetap sama.
    Contoh:
    - "0-450" -> 450
    - "451-900" -> 900
    - ">900" -> 901
    - "≤2 kali" -> 2
    - "3 kali atau lebih" -> 3
    - "0 kendaraan" -> 0
    - "1 kendaraan" -> 1
    - "2 kendaraan atau lebih" -> 2
    """
    if v is None or pd.isna(v):
        return default

    s = str(v).strip().lower()

    mapping = {
        "0-450": 450,
        "451-900": 900,
        ">900": 901,
        "≤2 kali": 2,
        "<=2 kali": 2,
        "3 kali atau lebih": 3,
        "0 kendaraan": 0,
        "1 kendaraan": 1,
        "2 kendaraan atau lebih": 2,
        "2 kendaraan": 2,
        "3 kendaraan": 3,
        ">=4 kendaraan": 4,
        "≥4 kendaraan": 4,
    }

    if s in mapping:
        return float(mapping[s])

    try:
        return float(s.replace(",", "."))
    except Exception:
        return default



def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default

def read_metric_mean_csv(candidates: List[Path], metric_name: str) -> Optional[float]:
    """Membaca file agregat evaluasi dengan format kolom: metric, mean."""
    p = first_existing(candidates)
    if p is None:
        return None
    try:
        df = pd.read_csv(p)
        if "metric" in df.columns and "mean" in df.columns:
            hit = df[df["metric"].astype(str) == metric_name]
            if not hit.empty:
                return safe_float(hit.iloc[0]["mean"], float("nan"))
    except Exception:
        return None
    return None

def decision_reason(prob_layak: float, threshold_value: float, prediction: int) -> str:
    """Keputusan mengikuti threshold, bukan sekadar probabilitas terbesar."""
    sign = "≥" if prob_layak >= threshold_value else "<"
    base = (
        f"P(Layak) {prob_layak:.2%} {sign} threshold {threshold_value:.2f}. "
        f"Keputusan sistem: {LABEL_INV[prediction]}."
    )
    if prediction == 0 and prob_layak > 0.50:
        return (
            base
            + " Walaupun probabilitas Layak lebih besar dari Tidak Layak, nilainya belum melewati threshold kelayakan."
        )
    return base

# ══════════════════════════════════════════════════════════════════════════════
# SCORING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def score_tempat(v):    return cs(v, {"milik sendiri": 0, "menyewa": 0.5, "menumpang": 1})
def score_atap(v):      return cs(v, {"seng kualitas baik": 0, "seng kualitas rendah": 1})
def score_dinding(v):   return cs(v, {"tembok kualitas baik": 0, "tembok kualitas rendah": 0.5, "kayu": 1})
def score_dinding_all(v): return cs(v, {"beton": 0, "plester": 1})
def score_lantai(v):    return cs(v, {"keramik": 0, "semen": 1})
def score_bahan(v):     return cs(v, {"gas 3 kg": 0.5, "kayu bakar": 1}, 0.5)
def score_tidak(v):     return cs(v, {"iya": 0, "tidak": 1})
def score_makan(v):
    x = angka_dari_label(v, default=None)
    if x is None:
        return 0.0
    if x >= 3:
        return 0.0
    if x <= 2:
        return 1.0
    return 0.0
def score_listrik(v):
    x = angka_dari_label(v, default=None)
    if x is None:
        return 0.0
    if x <= 450:
        return 1.0
    if x <= 900:
        return 0.5
    return 0.0
def score_jumlah(v):
    x = angka_dari_label(v, default=None)
    if x is None:
        return 0.0
    if x <= 0:
        return 1.0
    if x == 1:
        return 0.5
    return 0.0
def score_kegunaan(v):  return cs(v, {"tidak punya kenderaan": 1, "untuk bekerja": 0.5, "untuk mobilitas": 0})
def score_pendidikan(v): return cs(v, {"sd": 1, "smp": 0.667, "sma": 0.333, "smk": 0.333, "d3": 0, "s1": 0})
def score_pekerjaan(v): return cs(v, {"pemulung": 1, "pekerja lepas": 1, "buruh": 0.667, "tukang": 0.667, "pengemudi": 0.667, "sektor agro": 0.667, "pekerja jasa": 0.333, "pedagang": 0.333, "keamanan": 0.333, "karyawan": 0, "mandor": 0})

SCORE_COMPONENTS = {
    "skor_kondisi_hunian": [
        ("tempat tinggal",      score_tempat,      "milik sendiri=0, menyewa=0.5, menumpang=1"),
        ("atap",                score_atap,        "seng kualitas baik=0, seng kualitas rendah=1"),
        ("dinding",             score_dinding,     "tembok baik=0, tembok rendah=0.5, kayu=1"),
        ("dinding keseluruhan", score_dinding_all, "beton=0, plester=1"),
        ("lantai",              score_lantai,      "keramik=0, semen=1"),
        ("konsumsi listrik",    score_listrik,     "0-450=1, 451-900=0.5, >900=0"),
    ],
    "skor_kemampuan_dasar": [
        ("frekuensi makan per hari",      score_makan, "≤2 kali=1, 3 kali atau lebih=0"),
        ("mampu beli makan yang bergizi", score_tidak, "iya=0, tidak=1"),
        ("mampu berobat",                 score_tidak, "iya=0, tidak=1"),
        ("bahan bakar memasak sehari hari", score_bahan, "gas 3 kg=0.5, kayu bakar=1"),
        ("mampu beli baju 2x setahun",    score_tidak, "iya=0, tidak=1"),
    ],
    "skor_aset_kendaraan": [
        ("punya mobil",      score_tidak,   "iya=0, tidak=1"),
        ("punya motor",      score_tidak,   "iya=0, tidak=1"),
        ("jumlah kenderaan", score_jumlah,  "0=1, 1=0.5, ≥2=0"),
        ("kegunaan kenderaan", score_kegunaan, "tidak punya=1, untuk bekerja=0.5, mobilitas=0"),
    ],
    "skor_pendidikan_pekerjaan": [
        ("pekerjaan",                score_pekerjaan,  "rentan tinggi=1, sedang=0.667/0.333, stabil=0"),
        ("pendidikan tertinggi",     score_pendidikan, "sd=1, smp=0.667, sma/smk=0.333, d3/s1=0"),
        ("mampu menyekolahkan anak", score_tidak,      "iya=0, tidak=1"),
    ],
}

def component_text(score: float) -> str:
    if score >= 0.75: return "kerentanan tinggi"
    if score >= 0.50: return "kerentanan sedang"
    if score > 0:     return "kerentanan rendah"
    return "tidak menambah kerentanan"

def build_scores(inp: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    scores = {}
    rows   = []
    for sf, comps in SCORE_COMPONENTS.items():
        vals   = []
        weight = 1 / len(comps)
        for name, fn, rule in comps:
            raw  = inp.get(name, "")
            val  = float(fn(raw))
            vals.append(val)
            contrib = val * weight * 100
            rows.append({
                "score_feature": sf,
                "score_title": SCORE_TITLES[sf],
                "score_description": SCORE_DESCRIPTIONS[sf],
                "component": name,
                "input_value": raw,
                "component_score_0_1": val,
                "component_weight": weight,
                "weighted_component_score_0_100": contrib,
                "rule_summary": rule,
                "component_sentence": (
                    f"{val:.2f} → {name} = {raw}; "
                    f"komponen ini {component_text(val)}. "
                    f"Kontribusi ke skor: {contrib:.2f}."
                ),
            })
        scores[sf] = round(float(np.mean(vals)) * 100, 4)
    return (
        pd.DataFrame([{c: scores[c] for c in SCORE_FEATURES}]),
        pd.DataFrame(rows),
    )

# ══════════════════════════════════════════════════════════════════════════════
# MODEL & METADATA
# ══════════════════════════════════════════════════════════════════════════════

def first_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None

@st.cache_resource(show_spinner=False)
def load_model():
    if not CATBOOST_AVAILABLE:
        return None
    p = first_existing(MODEL_CANDIDATES)
    if p is None:
        return None
    m = CatBoostClassifier()
    m.load_model(str(p))

    # Validasi ringan: model final harus memakai 4 skor dengan urutan yang sama.
    try:
        names = list(m.feature_names_)
        if names and list(names) != SCORE_FEATURES:
            return None
    except Exception:
        pass

    return m

@st.cache_data(show_spinner=False)
def load_meta() -> Dict[str, Any]:
    p = first_existing(META_CANDIDATES)
    if p is None:
        return {}
    try:
        x = joblib.load(p)
        return x if isinstance(x, dict) else {}
    except Exception:
        return {}

def threshold() -> float:
    try:
        return float(load_meta().get("selected_threshold", DEFAULT_THRESHOLD))
    except Exception:
        return DEFAULT_THRESHOLD

# ══════════════════════════════════════════════════════════════════════════════
# SHAP
# ══════════════════════════════════════════════════════════════════════════════

def fallback_shap(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sf in SCORE_FEATURES:
        shap = float((float(X[sf].iloc[0]) - 50) / 250)
        rows.append({
            "score_feature": sf,
            "score_title": SCORE_TITLES[sf],
            "score_value_0_100": float(X[sf].iloc[0]),
            "shap_value": shap,
            "abs_shap": abs(shap),
            "arah": "mendorong_layak" if shap > 0 else "mendorong_tidak_layak",
        })
    return pd.DataFrame(rows).sort_values("abs_shap", ascending=False)

def local_shap(model, X: pd.DataFrame) -> pd.DataFrame:
    try:
        raw = np.asarray(model.get_feature_importance(Pool(X[SCORE_FEATURES]), type="ShapValues"))
        if raw.ndim == 2:
            vals = raw[0, :-1]
        elif raw.ndim == 3:
            arr  = raw[0, 1, :] if raw.shape[0] == len(X) and raw.shape[1] > 1 else raw[-1, 0, :]
            vals = arr[:-1]
        else:
            return fallback_shap(X)
        rows = []
        for sf, v in zip(SCORE_FEATURES, vals):
            rows.append({
                "score_feature": sf,
                "score_title": SCORE_TITLES[sf],
                "score_value_0_100": float(X[sf].iloc[0]),
                "shap_value": float(v),
                "abs_shap": abs(float(v)),
                "arah": "mendorong_layak" if v > 0 else "mendorong_tidak_layak",
            })
        return pd.DataFrame(rows).sort_values("abs_shap", ascending=False)
    except Exception:
        return fallback_shap(X)

def predict(X: pd.DataFrame) -> Dict[str, Any]:
    th    = threshold()
    model = load_model()
    if model is None:
        prob = min(max(float(X[SCORE_FEATURES].mean(axis=1).iloc[0]) / 100, 0.05), 0.95)
        pred = 1 if prob >= th else 0
        return {
            "model_available": False, "threshold": th,
            "prob_layak": prob, "prob_tidak": 1 - prob,
            "prediction": pred, "prediction_label": LABEL_INV[pred],
            "decision_reason": decision_reason(prob, th, pred),
            "shap_df": fallback_shap(X),
        }
    prob = float(model.predict_proba(Pool(X[SCORE_FEATURES]))[:, 1][0])
    pred = 1 if prob >= th else 0
    return {
        "model_available": True, "threshold": th,
        "prob_layak": prob, "prob_tidak": 1 - prob,
        "prediction": pred, "prediction_label": LABEL_INV[pred],
        "decision_reason": decision_reason(prob, th, pred),
        "shap_df": local_shap(model, X),
    }

# ══════════════════════════════════════════════════════════════════════════════
# DATABASE (EXCEL — 2 SHEETS: PEMOHON & ANALISIS)
# ══════════════════════════════════════════════════════════════════════════════

PEMOHON_COLS = [
    "pemohon_id",
    "nama",
    "nik",
    "alamat",
    "pekerjaan",
    "gaji",
    "gaji_untuk_makan",
    "tempat_tinggal",
    "atap",
    "dinding",
    "dinding_keseluruhan",
    "lantai",
    "konsumsi_listrik",
    "mampu_berobat",
    "pendidikan_tertinggi",
    "mampu_menyekolahkan_anak",
    "anggota_keluarga_penerima_beasiswa",
    "frekuensi_makan_per_hari",
    "mampu_beli_makan_yang_bergizi",
    "punya_mobil",
    "punya_motor",
    "kegunaan_kenderaan",
    "jumlah_kenderaan",
    "mampu_beli_baju_2x_setahun",
    "bahan_bakar_memasak_sehari_hari",
    "created_at",
    "updated_at",
]

ANALISIS_COLS = [
    "analysis_id",
    "pemohon_id",
    "created_at",
    "analysis_started_at",
    "analysis_completed_at",
    "score_processing_seconds",
    "model_processing_seconds",
    "database_processing_seconds",
    "total_processing_seconds",
    "hasil_prediksi",
    "prob_layak",
    "prob_tidak",
    "threshold",
    "status_pdf",
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
    "score_detail_json",
    "shap_json",
]

# REVISI DOSEN: KOLOM NUMERIK PADA SHEET ANALISIS
# Kolom-kolom ini harus selalu bertipe numerik. Konversi ini mencegah error
# pandas ketika workbook lama memiliki sel kosong yang terbaca sebagai dtype str.
ANALISIS_NUMERIC_COLS = [
    "score_processing_seconds",
    "model_processing_seconds",
    "database_processing_seconds",
    "total_processing_seconds",
    "prob_layak",
    "prob_tidak",
    "threshold",
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

# Struktur VIEW gabungan yang tetap dipakai oleh halaman Dashboard, Riwayat,
# Detail Basis Data, dialog detail, dan PDF. Ini bukan tabel ketiga.
COLS = [
    "analysis_id", "created_at", "nama", "nik", "alamat",
    "analysis_started_at", "analysis_completed_at",
    "score_processing_seconds", "model_processing_seconds",
    "database_processing_seconds", "total_processing_seconds",
    "hasil_prediksi", "prob_layak", "prob_tidak", "threshold", "status_pdf",
    *SCORE_FEATURES,
    "input_json", "score_detail_json", "shap_json",
]

# Mapping key form (yang memakai spasi) ke nama field Excel snake_case.
INPUT_FIELD_TO_DB = {
    "nama": "nama",
    "nik": "nik",
    "alamat": "alamat",
    "pekerjaan": "pekerjaan",
    "gaji": "gaji",
    "gaji untuk makan": "gaji_untuk_makan",
    "tempat tinggal": "tempat_tinggal",
    "atap": "atap",
    "dinding": "dinding",
    "dinding keseluruhan": "dinding_keseluruhan",
    "lantai": "lantai",
    "konsumsi listrik": "konsumsi_listrik",
    "mampu berobat": "mampu_berobat",
    "pendidikan tertinggi": "pendidikan_tertinggi",
    "mampu menyekolahkan anak": "mampu_menyekolahkan_anak",
    "anggota keluarga penerima beasiswa": "anggota_keluarga_penerima_beasiswa",
    "frekuensi makan per hari": "frekuensi_makan_per_hari",
    "mampu beli makan yang bergizi": "mampu_beli_makan_yang_bergizi",
    "punya mobil": "punya_mobil",
    "punya motor": "punya_motor",
    "kegunaan kenderaan": "kegunaan_kenderaan",
    "jumlah kenderaan": "jumlah_kenderaan",
    "mampu beli baju 2x setahun": "mampu_beli_baju_2x_setahun",
    "bahan bakar memasak sehari hari": "bahan_bakar_memasak_sehari_hari",
}


def _empty_table(columns: List[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _ensure_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = ""
    return out[columns]


def _safe_json_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _input_from_row(row: pd.Series) -> Dict[str, Any]:
    """Membangun kembali format input form dari satu baris pemohon hasil merge."""
    return {
        form_key: row.get(db_col, "")
        for form_key, db_col in INPUT_FIELD_TO_DB.items()
    }


def _write_excel_database(pemohon_df: pd.DataFrame, analisis_df: pd.DataFrame) -> None:
    """Menulis dua tabel ke satu workbook Excel secara atomik."""
    pemohon_df = _ensure_columns(pemohon_df, PEMOHON_COLS)
    analisis_df = _ensure_columns(analisis_df, ANALISIS_COLS)

    temp_path = DATABASE_XLSX.with_name(DATABASE_XLSX.stem + "_tmp.xlsx")
    try:
        with pd.ExcelWriter(temp_path, engine="openpyxl", mode="w") as writer:
            pemohon_df.to_excel(writer, sheet_name="pemohon", index=False)
            analisis_df.to_excel(writer, sheet_name="analisis", index=False)
        temp_path.replace(DATABASE_XLSX)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


def _read_excel_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    init_db()

    try:
        pemohon_df = pd.read_excel(
            DATABASE_XLSX,
            sheet_name="pemohon",
            dtype=str,
            keep_default_na=False,
        )
    except Exception:
        pemohon_df = _empty_table(PEMOHON_COLS)

    try:
        analisis_df = pd.read_excel(
            DATABASE_XLSX,
            sheet_name="analisis",
            keep_default_na=False,
        )
    except Exception:
        analisis_df = _empty_table(ANALISIS_COLS)

    pemohon_df = _ensure_columns(pemohon_df, PEMOHON_COLS)
    analisis_df = _ensure_columns(analisis_df, ANALISIS_COLS)

    # ID harus selalu diperlakukan sebagai string.
    pemohon_df["pemohon_id"] = pemohon_df["pemohon_id"].astype(str)
    pemohon_df["nik"] = pemohon_df["nik"].astype(str)
    analisis_df["analysis_id"] = analisis_df["analysis_id"].astype(str)
    analisis_df["pemohon_id"] = analisis_df["pemohon_id"].astype(str)

    # REVISI DOSEN: PASTIKAN KOLOM WAKTU DAN HASIL NUMERIK BUKAN STRING
    # Workbook lama dapat memiliki kolom kosong yang dibaca pandas sebagai
    # string/ArrowStringArray. Ketika nilai float dimasukkan, hal itu memicu
    # TypeError. pd.to_numeric mengubah kolom tersebut menjadi tipe numerik.
    for col in ANALISIS_NUMERIC_COLS:
        analisis_df[col] = pd.to_numeric(analisis_df[col], errors="coerce")

    return pemohon_df, analisis_df


def _pemohon_values_from_input(inp: Dict[str, Any]) -> Dict[str, Any]:
    return {
        db_col: inp.get(form_key, "")
        for form_key, db_col in INPUT_FIELD_TO_DB.items()
    }


def _upsert_pemohon(
    pemohon_df: pd.DataFrame,
    inp: Dict[str, Any],
    now: str,
) -> Tuple[pd.DataFrame, str]:
    """
    Satu NIK merepresentasikan satu pemohon.
    - NIK sudah ada: data pemohon diperbarui, pemohon_id tetap.
    - NIK baru: dibuat pemohon_id baru.
    """
    df = _ensure_columns(pemohon_df, PEMOHON_COLS)
    nik = str(inp.get("nik", "")).strip()
    values = _pemohon_values_from_input(inp)

    matches = df.index[df["nik"].astype(str).str.strip() == nik].tolist() if nik else []

    if matches:
        idx = matches[0]
        pemohon_id = str(df.at[idx, "pemohon_id"])
        for col, value in values.items():
            df.at[idx, col] = value
        df.at[idx, "updated_at"] = now
        return df, pemohon_id

    pemohon_id = "PMH-" + uuid.uuid4().hex[:8].upper()
    row = {col: "" for col in PEMOHON_COLS}
    row.update(values)
    row.update({
        "pemohon_id": pemohon_id,
        "created_at": now,
        "updated_at": now,
    })
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    return df, pemohon_id


def _migrate_legacy_csv() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Migrasi otomatis CSV riwayat lama ke dua tabel Excel bila diperlukan."""
    pemohon_df = _empty_table(PEMOHON_COLS)
    analisis_df = _empty_table(ANALISIS_COLS)

    if not LEGACY_RIWAYAT_CSV.exists():
        return pemohon_df, analisis_df

    try:
        legacy = pd.read_csv(LEGACY_RIWAYAT_CSV, dtype={"nik": str}, keep_default_na=False)
    except Exception:
        return pemohon_df, analisis_df

    for _, old in legacy.iterrows():
        inp = _safe_json_dict(old.get("input_json", ""))

        # Fallback identitas untuk CSV versi lama yang menyimpan identitas di kolom utama.
        inp.setdefault("nama", old.get("nama", old.get("nama pemohon", "")))
        inp.setdefault("nik", old.get("nik", ""))
        inp.setdefault("alamat", old.get("alamat", ""))

        created_at = str(old.get("created_at", old.get("tanggal_analisis", ""))).strip()
        if not created_at:
            created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        pemohon_df, pemohon_id = _upsert_pemohon(pemohon_df, inp, created_at)

        analysis_id = str(old.get("analysis_id", "")).strip() or str(uuid.uuid4())[:8]
        arow = {
            "analysis_id": analysis_id,
            "pemohon_id": pemohon_id,
            "created_at": created_at,
            "analysis_started_at": old.get("analysis_started_at", created_at),
            "analysis_completed_at": old.get("analysis_completed_at", created_at),
            "score_processing_seconds": old.get("score_processing_seconds", ""),
            "model_processing_seconds": old.get("model_processing_seconds", ""),
            "database_processing_seconds": old.get("database_processing_seconds", ""),
            "total_processing_seconds": old.get("total_processing_seconds", ""),
            "hasil_prediksi": old.get("hasil_prediksi", ""),
            "prob_layak": old.get("prob_layak", ""),
            "prob_tidak": old.get("prob_tidak", old.get("prob_tidak_layak", "")),
            "threshold": old.get("threshold", ""),
            "status_pdf": old.get("status_pdf", "Belum dicetak"),
            "skor_kondisi_hunian": old.get("skor_kondisi_hunian", ""),
            "skor_kemampuan_dasar": old.get("skor_kemampuan_dasar", ""),
            "skor_aset_kendaraan": old.get("skor_aset_kendaraan", ""),
            "skor_pendidikan_pekerjaan": old.get("skor_pendidikan_pekerjaan", ""),
            "score_detail_json": old.get("score_detail_json", "[]"),
            "shap_json": old.get("shap_json", "[]"),
        }
        analisis_df = pd.concat([analisis_df, pd.DataFrame([arow])], ignore_index=True)

    return (
        _ensure_columns(pemohon_df, PEMOHON_COLS),
        _ensure_columns(analisis_df, ANALISIS_COLS),
    )


def init_db() -> None:
    """Membuat workbook Excel dengan dua tabel bila belum tersedia."""
    if DATABASE_XLSX.exists():
        return

    pemohon_df, analisis_df = _migrate_legacy_csv()
    _write_excel_database(pemohon_df, analisis_df)


def read_db() -> pd.DataFrame:
    """
    Membaca dua tabel Excel lalu menghasilkan VIEW gabungan untuk kebutuhan UI.
    VIEW ini hanya DataFrame di memori, bukan tabel/tabel ketiga.
    """
    pemohon_df, analisis_df = _read_excel_tables()

    if analisis_df.empty:
        return pd.DataFrame(columns=COLS)

    merged = analisis_df.merge(
        pemohon_df,
        on="pemohon_id",
        how="left",
        suffixes=("", "_pemohon"),
    )

    # input_json dibuat secara dinamis agar UI lama tetap berjalan tanpa
    # menyimpan data pemohon dua kali di tabel analisis.
    merged["input_json"] = merged.apply(
        lambda row: json.dumps(_input_from_row(row), ensure_ascii=False),
        axis=1,
    )

    # Pastikan kolom VIEW yang dibutuhkan UI tersedia.
    for col in COLS:
        if col not in merged.columns:
            merged[col] = ""

    return merged[COLS]


# ══════════════════════════════════════════════════════════════════════════════
# REVISI DOSEN: PENYIMPANAN WAKTU KOMPUTASI DATA BARU
# Field waktu yang disimpan pada tabel "analisis":
# - analysis_started_at: timestamp ketika proses analisis dimulai.
# - analysis_completed_at: timestamp ketika hasil selesai diproses dan disimpan.
# - score_processing_seconds: waktu pembentukan empat skor komposit.
# - model_processing_seconds: waktu prediksi CatBoost sekaligus SHAP lokal.
# - database_processing_seconds: waktu penyimpanan awal ke database.
# - total_processing_seconds: total proses dari data mulai dihitung sampai hasil
#   pertama kali berhasil disimpan.
# Pengukuran menggunakan time.perf_counter() karena lebih presisi untuk runtime.
# ══════════════════════════════════════════════════════════════════════════════

def save_analysis(
    inp,
    X,
    detail,
    result,
    timing: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Menyimpan dua tabel Excel sekaligus metadata waktu komputasi analisis."""
    timing = timing or {}
    pemohon_df, analisis_df = _read_excel_tables()

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    started_at = str(timing.get("analysis_started_at", created_at))
    score_seconds = safe_float(timing.get("score_processing_seconds"), 0.0)
    model_seconds = safe_float(timing.get("model_processing_seconds"), 0.0)

    pemohon_df, pemohon_id = _upsert_pemohon(pemohon_df, inp, created_at)

    aid = str(uuid.uuid4())[:8]
    row = {
        "analysis_id": aid,
        "pemohon_id": pemohon_id,
        "created_at": created_at,
        "analysis_started_at": started_at,
        "analysis_completed_at": "",
        "score_processing_seconds": score_seconds,
        "model_processing_seconds": model_seconds,
        "database_processing_seconds": np.nan,
        "total_processing_seconds": np.nan,
        "hasil_prediksi": result["prediction_label"],
        "prob_layak": result["prob_layak"],
        "prob_tidak": result["prob_tidak"],
        "threshold": result["threshold"],
        "status_pdf": "Belum dicetak",
        "skor_kondisi_hunian": float(X["skor_kondisi_hunian"].iloc[0]),
        "skor_kemampuan_dasar": float(X["skor_kemampuan_dasar"].iloc[0]),
        "skor_aset_kendaraan": float(X["skor_aset_kendaraan"].iloc[0]),
        "skor_pendidikan_pekerjaan": float(X["skor_pendidikan_pekerjaan"].iloc[0]),
        "score_detail_json": detail.to_json(orient="records", force_ascii=False),
        "shap_json": result["shap_df"].to_json(orient="records", force_ascii=False),
    }

    analisis_df = pd.concat([analisis_df, pd.DataFrame([row])], ignore_index=True)

    # Ukur durasi penyimpanan utama ke workbook Excel.
    database_start = time.perf_counter()
    _write_excel_database(pemohon_df, analisis_df)
    database_seconds = time.perf_counter() - database_start

    completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    total_start_counter = timing.get("_total_start_counter")
    if total_start_counter is not None:
        total_seconds = time.perf_counter() - float(total_start_counter)
    else:
        total_seconds = score_seconds + model_seconds + database_seconds

    # Simpan hasil pengukuran ke baris analisis agar dapat dilihat kembali
    # melalui halaman Riwayat Analisis maupun Detail Basis Data.
    mask = analisis_df["analysis_id"].astype(str) == str(aid)
    analisis_df.loc[mask, "analysis_completed_at"] = completed_at
    analisis_df.loc[mask, "database_processing_seconds"] = database_seconds
    analisis_df.loc[mask, "total_processing_seconds"] = total_seconds
    _write_excel_database(pemohon_df, analisis_df)

    final_timing = {
        "analysis_started_at": started_at,
        "analysis_completed_at": completed_at,
        "score_processing_seconds": score_seconds,
        "model_processing_seconds": model_seconds,
        "database_processing_seconds": database_seconds,
        "total_processing_seconds": total_seconds,
    }
    return aid, final_timing


def update_pdf_status(aid: str):
    pemohon_df, analisis_df = _read_excel_tables()
    mask = analisis_df["analysis_id"].astype(str) == str(aid)
    analisis_df.loc[mask, "status_pdf"] = "Sudah dicetak"
    _write_excel_database(pemohon_df, analisis_df)


def delete_analysis(aid: str):
    pemohon_df, analisis_df = _read_excel_tables()
    analisis_df = analisis_df[
        analisis_df["analysis_id"].astype(str) != str(aid)
    ].reset_index(drop=True)
    _write_excel_database(pemohon_df, analisis_df)

    # Bersihkan state detail yang sedang terbuka.
    for key in list(st.session_state.keys()):
        if key.endswith("_selected") and st.session_state.get(key) == aid:
            st.session_state[key] = None
    if "last" in st.session_state and st.session_state["last"].get("aid") == aid:
        del st.session_state["last"]


def row_by_id(aid: str) -> Optional[pd.Series]:
    df = read_db()
    hit = df[df["analysis_id"].astype(str) == str(aid)]
    return None if hit.empty else hit.iloc[0]


def parse_records(value) -> pd.DataFrame:
    try:
        return pd.DataFrame(json.loads(value))
    except Exception:
        return pd.DataFrame()


def row_to_objects(row: pd.Series):
    inp = json.loads(row["input_json"])
    X = pd.DataFrame([
        {sf: float(row[sf]) for sf in SCORE_FEATURES}
    ])[SCORE_FEATURES]
    detail = parse_records(row["score_detail_json"])
    shap = parse_records(row["shap_json"])
    prob_l = float(row["prob_layak"])
    th = float(row["threshold"])
    pred_label = row["hasil_prediksi"]
    pred_int = 1 if str(pred_label).lower() == "layak" else 0
    res = {
        "prediction_label": pred_label,
        "prob_layak": prob_l,
        "prob_tidak": float(row["prob_tidak"]),
        "threshold": th,
        "decision_reason": decision_reason(prob_l, th, pred_int),
        "shap_df": shap,
        "model_available": True,
        "analysis_started_at": row.get("analysis_started_at", ""),
        "analysis_completed_at": row.get("analysis_completed_at", ""),
        "score_processing_seconds": safe_float(row.get("score_processing_seconds"), 0.0),
        "model_processing_seconds": safe_float(row.get("model_processing_seconds"), 0.0),
        "database_processing_seconds": safe_float(row.get("database_processing_seconds"), 0.0),
        "total_processing_seconds": safe_float(row.get("total_processing_seconds"), 0.0),
    }
    return inp, X, detail, res

# PDF
# ══════════════════════════════════════════════════════════════════════════════

def create_pdf(inp, X, result) -> bytes:
    if not REPORTLAB_AVAILABLE:
        return b""

    def format_tanggal_indonesia(dt: datetime) -> str:
        bulan = [
            "Januari", "Februari", "Maret", "April", "Mei", "Juni",
            "Juli", "Agustus", "September", "Oktober", "November", "Desember"
        ]
        return f"{dt.day} {bulan[dt.month - 1]} {dt.year}"

    def first_existing_logo() -> Optional[Path]:
        candidates = [
            BASE_DIR / "assets" / "logo_pemko_medan.png",
            BASE_DIR / "assets" / "logo_medan.png",
            BASE_DIR / "assets" / "logo_dinsos.png",
            BASE_DIR / "logo_pemko_medan.png",
            BASE_DIR / "logo_medan.png",
            BASE_DIR / "logo_dinsos.png",
        ]
        for logo_path in candidates:
            try:
                if logo_path.exists():
                    return logo_path
            except Exception:
                pass
        return None

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    style_header_small = ParagraphStyle(
        "HeaderSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=11,
        alignment=TA_CENTER,
    )
    style_header_big = ParagraphStyle(
        "HeaderBig",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=17,
        alignment=TA_CENTER,
    )
    style_title = ParagraphStyle(
        "TitleSKTM",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=14,
        alignment=TA_CENTER,
        spaceAfter=2,
    )
    style_body = ParagraphStyle(
        "BodySKTM",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.2,
        leading=14.2,
        alignment=TA_JUSTIFY,
    )
    style_body_left = ParagraphStyle(
        "BodyLeftSKTM",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.2,
        leading=14.2,
        alignment=0,
    )
    style_small = ParagraphStyle(
        "SmallSKTM",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#475569"),
    )

    story = []

    # Kop surat mengikuti gambaran template asli, tetapi tanpa nomor surat dan tanpa data orang tua.
    logo_path = first_existing_logo()
    if logo_path is not None:
        logo_cell = Image(str(logo_path), width=2.1 * cm, height=2.3 * cm)
    else:
        logo_cell = Paragraph("", style_header_small)

    header_text = [
        Paragraph("PEMERINTAH KOTA MEDAN", style_header_small),
        Paragraph("DINAS SOSIAL", style_header_big),
        Paragraph("Jalan Pinang Baris No. 114, Medan Sunggal, Medan, Sumatera Utara 20127", style_header_small),
        Paragraph("Laman www.dinsos.medan.go.id, Pos-el dinsos@medan.go.id", style_header_small),
    ]
    header_tbl = Table([[logo_cell, header_text]], colWidths=[2.7 * cm, 13.3 * cm])
    header_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(header_tbl)

    line_tbl = Table([[""]], colWidths=[16 * cm])
    line_tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 1.3, colors.black),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(line_tbl)
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("<u>SURAT KETERANGAN</u>", style_title))
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph(
        "Yang bertanda tangan di bawah ini menerangkan bahwa berdasarkan data administrasi "
        "pemohon dan hasil analisis sistem rekomendasi kelayakan Surat Keterangan Tidak "
        "Mampu (SKTM), pemohon dengan identitas sebagai berikut:",
        style_body,
    ))
    story.append(Spacer(1, 0.25 * cm))

    biodata = [
        ["Nama", ":", str(inp.get("nama", "-") or "-")],
        ["Nomor Induk Kependudukan", ":", str(inp.get("nik", "-") or "-")],
        ["Pekerjaan", ":", str(inp.get("pekerjaan", "-") or "-")],
        ["Alamat", ":", str(inp.get("alamat", "-") or "-")],
    ]
    bio_tbl = Table(biodata, colWidths=[5.2 * cm, 0.4 * cm, 10.4 * cm])
    bio_tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10.2),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(bio_tbl)
    story.append(Spacer(1, 0.3 * cm))

    hasil_label = str(result.get("prediction_label", "-") or "-")
    prob_layak = float(result.get("prob_layak", 0)) * 100
    threshold_value = float(result.get("threshold", DEFAULT_THRESHOLD))

    story.append(Paragraph(
        f"Berdasarkan hasil analisis sistem, pemohon tersebut memperoleh rekomendasi "
        f"<b>{hasil_label.upper()}</b> dalam proses kelayakan penerbitan Surat Keterangan "
        f"Tidak Mampu (SKTM), dengan probabilitas kelayakan sebesar <b>{prob_layak:.2f}%</b> "
        f"dan threshold keputusan sebesar <b>{threshold_value:.2f}</b>.",
        style_body,
    ))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(
        "Surat keterangan ini dibuat sebagai draft administrasi untuk membantu proses "
        "verifikasi dan pertimbangan awal. Keputusan akhir tetap berada pada petugas "
        "atau pejabat berwenang setelah dilakukan pemeriksaan lanjutan sesuai ketentuan "
        "yang berlaku.",
        style_body,
    ))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(
        "Demikian surat keterangan ini dibuat untuk dapat dipergunakan seperlunya.",
        style_body_left,
    ))
    story.append(Spacer(1, 1.1 * cm))

    tanggal = format_tanggal_indonesia(datetime.now())
    sign_tbl = Table([
        ["", f"Medan, {tanggal}"],
        ["", "Mengetahui,"],
        ["", "Petugas / Pejabat Berwenang"],
        ["", ""],
        ["", ""],
        ["", ""],
        ["", "(__________________________)"],
    ], colWidths=[8.2 * cm, 7.8 * cm])
    sign_tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10.2),
        ("ALIGN", (1, 0), (1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 3), (-1, 5), 12),
    ]))
    story.append(sign_tbl)

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph(
        "",
        style_small,
    ))

    doc.build(story)
    data = buf.getvalue()
    buf.close()
    return data

# ══════════════════════════════════════════════════════════════════════════════
# METRICS / IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def metrics_load():
    """Metrik utama dashboard mengikuti evaluasi final model, bukan ablation/robustness."""
    fallback = {
        "source": "Fallback Evaluasi Final",
        "accuracy": 0.9368,
        "f1_tidak": 0.8421,
        "roc_auc": 0.9796,
        "kfold_accuracy": 0.9767,
        "kfold_f1_tidak": 0.9339,
        "kfold_roc_auc": 0.9807,
        "multi_accuracy": 0.9740,
        "multi_f1_tidak": 0.9268,
        "multi_roc_auc": 0.9890,
    }

    # Prioritas 1: hasil evaluasi final test set yang sama dengan training/evaluasi model final.
    p = first_existing(EVALUASI_CANDIDATES)
    if p:
        try:
            df = pd.read_csv(p)
            test_rows = df[
                (df.get("split", "").astype(str).str.lower() == "test")
                & (df.get("prediction_mode", "").astype(str).str.contains("tuned", case=False, na=False))
            ]
            if not test_rows.empty:
                r = test_rows.iloc[0]

                k_acc = read_metric_mean_csv(KFOLD_EVALUASI_CANDIDATES, "accuracy")
                k_f1 = read_metric_mean_csv(KFOLD_EVALUASI_CANDIDATES, "f1_tidak")
                k_auc = read_metric_mean_csv(KFOLD_EVALUASI_CANDIDATES, "roc_auc")

                m_acc = read_metric_mean_csv(MULTI_EVALUASI_CANDIDATES, "accuracy")
                m_f1 = read_metric_mean_csv(MULTI_EVALUASI_CANDIDATES, "f1_tidak")
                m_auc = read_metric_mean_csv(MULTI_EVALUASI_CANDIDATES, "roc_auc")

                return {
                    "source": "Evaluasi Final Model",
                    "accuracy": safe_float(r.get("accuracy"), fallback["accuracy"]),
                    "f1_tidak": safe_float(r.get("f1_tidak"), fallback["f1_tidak"]),
                    "roc_auc": safe_float(r.get("roc_auc"), fallback["roc_auc"]),
                    "kfold_accuracy": k_acc if k_acc is not None else fallback["kfold_accuracy"],
                    "kfold_f1_tidak": k_f1 if k_f1 is not None else fallback["kfold_f1_tidak"],
                    "kfold_roc_auc": k_auc if k_auc is not None else fallback["kfold_roc_auc"],
                    "multi_accuracy": m_acc if m_acc is not None else fallback["multi_accuracy"],
                    "multi_f1_tidak": m_f1 if m_f1 is not None else fallback["multi_f1_tidak"],
                    "multi_roc_auc": m_auc if m_auc is not None else fallback["multi_roc_auc"],
                }
        except Exception:
            pass

    # Prioritas 2: ablation full model, hanya sebagai fallback kalau evaluasi belum ada.
    p = first_existing(ABLATION_CANDIDATES)
    if p:
        try:
            df = pd.read_csv(p)
            full = df[df["variant_name"] == "FULL_4_SKOR"]
            if not full.empty:
                r = full.iloc[0]
                return {
                    "source": "Ablation Final / Multi-Random-State",
                    "accuracy": safe_float(r.get("multi_test_accuracy_mean"), fallback["accuracy"]),
                    "f1_tidak": safe_float(r.get("multi_test_f1_tidak_mean"), fallback["f1_tidak"]),
                    "roc_auc": safe_float(r.get("multi_test_roc_auc_mean"), fallback["roc_auc"]),
                    "kfold_accuracy": safe_float(r.get("kfold_test_accuracy_mean"), fallback["kfold_accuracy"]),
                    "kfold_f1_tidak": safe_float(r.get("kfold_test_f1_tidak_mean"), fallback["kfold_f1_tidak"]),
                    "kfold_roc_auc": safe_float(r.get("kfold_test_roc_auc_mean"), fallback["kfold_roc_auc"]),
                    "multi_accuracy": safe_float(r.get("multi_test_accuracy_mean"), fallback["multi_accuracy"]),
                    "multi_f1_tidak": safe_float(r.get("multi_test_f1_tidak_mean"), fallback["multi_f1_tidak"]),
                    "multi_roc_auc": safe_float(r.get("multi_test_roc_auc_mean"), fallback["multi_roc_auc"]),
                }
        except Exception:
            pass

    return fallback

def importance_load():
    # Prioritas 1: SHAP global, karena dashboard menampilkan kontribusi prediksi.
    p = first_existing(SHAP_IMPORTANCE_CANDIDATES)
    if p:
        try:
            df = pd.read_csv(p)
            if "fitur" in df.columns and "importance_pct" in df.columns:
                return df
        except Exception:
            pass

    # Prioritas 2: feature importance training final.
    p = first_existing(TRAINING_IMPORTANCE_CANDIDATES)
    if p:
        try:
            df = pd.read_csv(p)
            rename = {}
            if "feature" in df.columns and "fitur" not in df.columns:
                rename["feature"] = "fitur"
            if "importance_pct" not in df.columns:
                if "importance" in df.columns:
                    total = pd.to_numeric(df["importance"], errors="coerce").fillna(0).sum()
                    df["importance_pct"] = pd.to_numeric(df["importance"], errors="coerce").fillna(0) / total * 100 if total else 0
                elif "PredictionValuesChange" in df.columns:
                    total = pd.to_numeric(df["PredictionValuesChange"], errors="coerce").fillna(0).sum()
                    df["importance_pct"] = pd.to_numeric(df["PredictionValuesChange"], errors="coerce").fillna(0) / total * 100 if total else 0
            df = df.rename(columns=rename)
            if "fitur" in df.columns and "importance_pct" in df.columns:
                return df
        except Exception:
            pass

    # Prioritas 3: stabilitas feature importance dari robustness.
    p = first_existing(ROBUSTNESS_IMPORTANCE_CANDIDATES)
    if p:
        try:
            df = pd.read_csv(p)
            rename = {}
            if "feature" in df.columns and "fitur" not in df.columns:
                rename["feature"] = "fitur"
            if "importance_pct_mean" in df.columns and "importance_pct" not in df.columns:
                df["importance_pct"] = pd.to_numeric(df["importance_pct_mean"], errors="coerce").fillna(0)
            df = df.rename(columns=rename)
            if "fitur" in df.columns and "importance_pct" in df.columns:
                return df
        except Exception:
            pass

    # Fallback netral agar tidak mengarang dominasi fitur saat file hasil belum tersedia.
    return pd.DataFrame({
        "fitur": SCORE_FEATURES,
        "importance_pct": [25.0, 25.0, 25.0, 25.0],
    })


# ══════════════════════════════════════════════════════════════════════════════
# UI — KOMPONEN DASAR
# Hanya lapisan tampilan. Skoring, model, threshold, SHAP, database, PDF, dan
# pengukuran waktu komputasi tetap memakai fungsi di atas tanpa perubahan.
# ══════════════════════════════════════════════════════════════════════════════

PAGES = ["Dashboard", "Pengajuan Baru", "Data Pengajuan", "Tentang Model"]
PAGE_ICONS = {
    "Dashboard": ":material/dashboard:",
    "Pengajuan Baru": ":material/edit_note:",
    "Data Pengajuan": ":material/table_view:",
    "Tentang Model": ":material/info:",
}
NEAR_THRESHOLD_MARGIN = 0.05  # selisih probabilitas yang dianggap "dekat batas"

SCORE_SHORT_NOTES = {
    "skor_kondisi_hunian": "Rumah, atap, dinding, lantai, listrik",
    "skor_kemampuan_dasar": "Pangan, berobat, bahan bakar, sandang",
    "skor_aset_kendaraan": "Mobil, motor, jumlah, kegunaan",
    "skor_pendidikan_pekerjaan": "Pekerjaan, pendidikan, sekolah anak",
}


def esc(v: Any) -> str:
    """Escape teks pengguna sebelum disisipkan ke HTML."""
    return html.escape("" if v is None else str(v))


def go(page: str):
    """Callback navigasi; dipanggil sebelum widget menu dibuat ulang."""
    st.session_state["nav"] = page


def modern_header(title: str, subtitle: str = "", eyebrow: str = "SKTM Cerdas"):
    st.markdown(
        f"<div class='sk-eyebrow'>{esc(eyebrow)}</div>"
        f"<div class='sk-title'>{esc(title)}</div>"
        + (f"<p class='sk-sub'>{esc(subtitle)}</p>" if subtitle else ""),
        unsafe_allow_html=True,
    )


def status_pill(label: str) -> str:
    ok = str(label).strip().lower() == "layak"
    return f"<span class='sk-pill {'sk-ok' if ok else 'sk-no'}'>{'Layak' if ok else 'Tidak Layak'}</span>"


def is_near_threshold(prob_layak: float, th: float) -> bool:
    return abs(float(prob_layak) - float(th)) < NEAR_THRESHOLD_MARGIN


def bar_html(label: str, value_text: str, pct: float, color: str = "var(--sk-accent)", note: str = "") -> str:
    pct = max(0.0, min(100.0, float(pct)))
    return (
        "<div class='sk-bar-row'>"
        f"<div class='sk-bar-head'><span style='font-weight:600'>{esc(label)}</span>"
        f"<span style='font-variant-numeric:tabular-nums'>{esc(value_text)}</span></div>"
        f"<div class='sk-bar-bg'><div class='sk-bar' style='width:{pct:.1f}%;background:{color}'></div></div>"
        + (f"<div class='sk-bar-note'>{esc(note)}</div>" if note else "")
        + "</div>"
    )


def format_processing_duration(seconds: Any) -> str:
    """Menampilkan runtime dalam milidetik atau detik agar mudah dibaca."""
    value = safe_float(seconds, 0.0)
    if value < 1:
        return f"{value * 1000:.2f} ms"
    return f"{value:.4f} detik"


def processing_time_summary(result: Dict[str, Any]):
    """REVISI DOSEN: timestamp dan rincian waktu komputasi satu data baru."""
    total_seconds = safe_float(result.get("total_processing_seconds"), 0.0)
    if total_seconds <= 0:
        st.caption("Data waktu komputasi tidak tersedia untuk pengajuan ini.")
        return
    started_at = result.get("analysis_started_at", "-") or "-"
    completed_at = result.get("analysis_completed_at", "-") or "-"
    st.caption(f"Mulai: {started_at}  •  Selesai: {completed_at}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pembentukan 4 skor", format_processing_duration(result.get("score_processing_seconds", 0.0)))
    c2.metric("Prediksi + SHAP", format_processing_duration(result.get("model_processing_seconds", 0.0)))
    c3.metric("Penyimpanan data", format_processing_duration(result.get("database_processing_seconds", 0.0)))
    c4.metric("Total proses", format_processing_duration(total_seconds))


def pdf_file_name(inp: Dict[str, Any], aid: Optional[str]) -> str:
    name = str(inp.get("nama", "pemohon")).strip().replace(" ", "_").lower() or "pemohon"
    return f"draft_sktm_{name}_{aid or 'baru'}.pdf"


def pdf_download(inp, X, result, aid=None, key_prefix="pdf", primary=True):
    """PDF dibuat hanya saat tombol ini dirender (satu pengajuan), bukan untuk seluruh daftar."""
    if str(result.get("prediction_label", "")).lower() != "layak":
        st.caption("Draft PDF hanya tersedia untuk hasil Layak.")
        return
    if not REPORTLAB_AVAILABLE:
        st.warning("Fitur PDF membutuhkan library reportlab (`pip install reportlab`).")
        return
    st.download_button(
        "Unduh draft PDF",
        data=create_pdf(inp, X, result),
        file_name=pdf_file_name(inp, aid),
        mime="application/pdf",
        on_click=update_pdf_status if aid else "ignore",
        args=(aid,) if aid else None,
        key=f"{key_prefix}_{aid or 'baru'}",
        type="primary" if primary else "secondary",
        icon=":material/download:",
        use_container_width=True,
    )


def confusion_load() -> Optional[Dict[str, int]]:
    """Matriks kebingungan data uji (threshold tuned) dari output evaluasi, bila ada."""
    p = first_existing(EVALUASI_CANDIDATES)
    if not p:
        return None
    try:
        df = pd.read_csv(p)
        r = df[
            (df["split"].astype(str).str.lower() == "test")
            & (df["prediction_mode"].astype(str).str.contains("tuned", case=False, na=False))
        ].iloc[0]
        out = {
            "tn": int(r["benar_tidak_layak"]),
            "fp": int(r["tidak_layak_salah_jadi_layak"]),
            "fn": int(r["layak_salah_jadi_tidak_layak"]),
            "tp": int(r["benar_layak"]),
        }
        out["total"] = sum(out.values())
        return out
    except Exception:
        return None


def importance_rows() -> List[Tuple[str, float]]:
    imp = importance_load().copy()
    if "importance_pct" not in imp.columns:
        nums = imp.select_dtypes(include=[np.number]).columns
        if len(nums):
            vals = pd.to_numeric(imp[nums[0]], errors="coerce").fillna(0)
            imp["importance_pct"] = vals / vals.sum() * 100 if vals.sum() else 0
        else:
            imp["importance_pct"] = 0
    rows = []
    for sf in SCORE_FEATURES:
        hit = imp[imp["fitur"].astype(str) == sf] if "fitur" in imp.columns else pd.DataFrame()
        pct = safe_float(hit.iloc[0]["importance_pct"], 0) if not hit.empty else 0
        rows.append((sf, max(0.0, min(100.0, pct))))
    return sorted(rows, key=lambda x: -x[1])


# ══════════════════════════════════════════════════════════════════════════════
# HASIL ANALISIS (dipakai setelah submit dan saat membuka data tersimpan)
# Tidak ada dialog bertingkat: rincian ditampilkan dalam tab.
# ══════════════════════════════════════════════════════════════════════════════

def result_banner(inp: Dict[str, Any], result: Dict[str, Any]):
    ok = str(result["prediction_label"]).lower() == "layak"
    prob = float(result["prob_layak"])
    th = float(result["threshold"])
    st.markdown(f"""
    <div class="sk-banner {'ok' if ok else 'no'}">
        <div class="who">Rekomendasi sistem untuk {esc(inp.get('nama', '-'))}</div>
        <div class="verdict">{'Layak menerima SKTM' if ok else 'Tidak layak menerima SKTM'}</div>
        <div style="display:flex;justify-content:space-between;font-size:.9rem;margin-bottom:8px;">
            <span>Probabilitas Layak <b style="font-size:1.15rem">{prob:.1%}</b></span>
            <span>batas {th:.0%}</span>
        </div>
        <div class="sk-track">
            <div class="sk-fill" style="width:{prob*100:.1f}%"></div>
            <div class="sk-mark" style="left:{th*100:.1f}%"></div>
        </div>
        <div class="sk-scale"><span>0% · Tidak Layak</span><span>Layak · 100%</span></div>
    </div>
    """, unsafe_allow_html=True)
    if is_near_threshold(prob, th):
        st.warning(
            f"**Dekat batas keputusan** — selisih {abs(prob - th) * 100:.1f} poin dari batas {th:.0%}. "
            "Disarankan verifikasi lapangan sebelum keputusan diambil.",
            icon=":material/warning:",
        )


def shap_explanation(shap: pd.DataFrame):
    if shap is None or shap.empty:
        st.info("Penjelasan SHAP tidak tersedia untuk pengajuan ini.")
        return
    s = shap.copy()
    s["shap_value"] = pd.to_numeric(s["shap_value"], errors="coerce").fillna(0.0)
    s = s.sort_values("shap_value", key=lambda v: v.abs(), ascending=False)
    pos = s[s["shap_value"] > 0]
    neg = s[s["shap_value"] < 0]
    top = s.iloc[0]
    top_dir = "Layak" if top["shap_value"] > 0 else "Tidak Layak"
    if neg.empty:
        lead = "Keempat skor **mendorong ke arah Layak**."
    elif pos.empty:
        lead = "Keempat skor **mendorong ke arah Tidak Layak**."
    else:
        lead = (f"**{len(pos)} skor** mendorong ke Layak dan **{len(neg)} skor** ke Tidak Layak.")
    st.markdown(f"{lead} Pengaruh terbesar berasal dari **{top['score_title']}** (ke arah {top_dir}).")

    max_abs = float(s["shap_value"].abs().max()) or 1.0
    bars = []
    for _, r in s.iterrows():
        v = float(r["shap_value"])
        bars.append(bar_html(
            str(r["score_title"]),
            f"{v:+.3f}".replace(".", ","),
            abs(v) / max_abs * 100,
            color="var(--sk-pos)" if v > 0 else "var(--sk-neg)",
            note="mendorong Layak" if v > 0 else "mendorong Tidak Layak",
        ))
    st.markdown("".join(bars), unsafe_allow_html=True)
    st.caption("Nilai SHAP: positif mendorong ke Layak, negatif ke Tidak Layak.")


def score_breakdown(X: pd.DataFrame, detail: pd.DataFrame, shap: pd.DataFrame):
    shap_map = {}
    if shap is not None and not shap.empty:
        shap_map = shap.set_index("score_feature")["shap_value"].to_dict()
    order = sorted(SCORE_FEATURES, key=lambda sf: -abs(safe_float(shap_map.get(sf), 0)))
    for i, sf in enumerate(order):
        part = detail[detail["score_feature"] == sf] if not detail.empty else pd.DataFrame()
        with st.expander(f"{SCORE_TITLES[sf]} · skor {float(X[sf].iloc[0]):.0f}", expanded=(i == 0)):
            if part.empty:
                st.caption("Rincian komponen tidak tersedia.")
                continue
            view = pd.DataFrame({
                "Pertanyaan": part["component"].map(lambda c: FORM_DISPLAY_NAMES.get(c, c)),
                "Jawaban": part["input_value"].astype(str),
                "Nilai (0 = mampu, 1 = rentan)": pd.to_numeric(part["component_score_0_1"], errors="coerce"),
            })
            st.dataframe(
                view, hide_index=True, use_container_width=True,
                column_config={"Nilai (0 = mampu, 1 = rentan)": st.column_config.NumberColumn(format="%.2f")},
            )


def input_summary(inp: Dict[str, Any]):
    items = [(FORM_DISPLAY_NAMES.get(k, k), v) for k, v in inp.items()]
    cols = st.columns(3)
    for i, (k, v) in enumerate(items):
        cols[i % 3].markdown(
            f"<dl class='sk-dl'><dt>{esc(k)}</dt><dd>{esc(v)}</dd></dl>", unsafe_allow_html=True
        )


def render_result(inp, X, detail, result, aid=None, key_prefix="res"):
    """Tampilan hasil lengkap satu pengajuan."""
    result_banner(inp, result)

    shap = result.get("shap_df", pd.DataFrame())
    shap_map = {}
    if shap is not None and not shap.empty:
        shap_map = shap.set_index("score_feature")["shap_value"].to_dict()

    cols = st.columns(4)
    for col, sf in zip(cols, SCORE_FEATURES):
        sv = shap_map.get(sf)
        with col.container(border=True):
            st.markdown(f"<div class='sk-muted'>{SCORE_TITLES[sf]}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:1.7rem;font-weight:700'>{float(X[sf].iloc[0]):.0f}</div>", unsafe_allow_html=True)
            if sv is not None:
                up = safe_float(sv) > 0
                st.markdown(
                    f"<div class='{'sk-up' if up else 'sk-down'}' style='font-size:.85rem;font-weight:600'>"
                    f"{'▲ mendorong Layak' if up else '▼ mendorong Tidak Layak'}</div>",
                    unsafe_allow_html=True,
                )
    st.caption("Skor 0–100: makin tinggi makin rentan secara sosial-ekonomi.")

    t1, t2, t3, t4 = st.tabs(["Mengapa hasilnya begini", "Rincian skor", "Data yang diinput", "Waktu proses"])
    with t1:
        shap_explanation(shap)
    with t2:
        score_breakdown(X, detail, shap)
    with t3:
        input_summary(inp)
    with t4:
        processing_time_summary(result)

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    with c1:
        pdf_download(inp, X, result, aid, key_prefix=f"{key_prefix}_pdf")


# ══════════════════════════════════════════════════════════════════════════════
# FORM PENGAJUAN
# Dikelompokkan sesuai empat skor model. Pilihan ≤3 opsi memakai tombol
# pilihan (segmented control) agar cukup sekali klik.
# ══════════════════════════════════════════════════════════════════════════════

FORM_SECTIONS = [
    ("identitas", "1. Identitas pemohon", "Tidak dinilai model", [
        ("form_nama", "nama"), ("form_nik", "nik"), ("form_alamat", "alamat"),
    ]),
    ("dasar", "2. Kemampuan dasar", "Skor Kemampuan Dasar", [
        ("form_makan", "frekuensi makan per hari"), ("form_gizi", "mampu beli makan yang bergizi"),
        ("form_berobat", "mampu berobat"), ("form_bahan", "bahan bakar memasak sehari hari"),
        ("form_baju", "mampu beli baju 2x setahun"),
    ]),
    ("pendidikan", "3. Pendidikan & pekerjaan", "Skor Pendidikan & Pekerjaan", [
        ("form_pekerjaan", "pekerjaan"), ("form_pendidikan", "pendidikan tertinggi"),
        ("form_mampu_sekolah", "mampu menyekolahkan anak"),
    ]),
    ("aset", "4. Aset kendaraan", "Skor Aset Kendaraan", [
        ("form_mobil", "punya mobil"), ("form_motor", "punya motor"),
        ("form_jumlah", "jumlah kenderaan"), ("form_kegunaan", "kegunaan kenderaan"),
    ]),
    ("hunian", "5. Kondisi hunian", "Skor Kondisi Hunian", [
        ("form_tempat", "tempat tinggal"), ("form_atap", "atap"), ("form_dinding", "dinding"),
        ("form_dinding_all", "dinding keseluruhan"), ("form_lantai", "lantai"),
        ("form_listrik", "konsumsi listrik"),
    ]),
    ("tambahan", "6. Data tambahan", "Dicatat, tidak dinilai model", [
        ("form_gaji", "gaji"), ("form_gaji_makan", "gaji untuk makan"),
        ("form_beasiswa", "anggota keluarga penerima beasiswa"),
    ]),
]
FORM_TOTAL_FIELDS = sum(len(f) for _, _, _, f in FORM_SECTIONS)


def _filled(key: str) -> bool:
    return not blank(st.session_state.get(key))


def form_progress_sidebar():
    filled = sum(_filled(k) for _, _, _, fields in FORM_SECTIONS for k, _ in fields)
    st.markdown("**Kelengkapan form**")
    st.progress(filled / FORM_TOTAL_FIELDS, text=f"{filled} dari {FORM_TOTAL_FIELDS} terisi")
    lines = []
    for _, title, _, fields in FORM_SECTIONS:
        n_ok = sum(_filled(k) for k, _ in fields)
        mark = "✓" if n_ok == len(fields) else f"{n_ok}/{len(fields)}"
        lines.append(f"- {title} — {mark}")
    st.markdown("\n".join(lines))


def reset_form():
    for k in [k for k in st.session_state.keys() if k.startswith("form_")]:
        del st.session_state[k]


def _choice(label: str, field: str, key: str, options=None, disabled=False):
    opts = options if options is not None else PILIHAN[field]
    if len(opts) <= 3:
        return st.segmented_control(label, opts, key=key, disabled=disabled)
    return st.selectbox(label, opts, index=None, placeholder=f"Pilih {label.lower()}",
                        key=key, disabled=disabled)


def _section_header(title: str, badge: str, fields) -> None:
    n_ok = sum(_filled(k) for k, _ in fields)
    done = n_ok == len(fields)
    status = "Selesai" if done else f"{n_ok} dari {len(fields)}"
    st.markdown(
        f"<div class='sk-sec-head'><span class='sk-sec-title'>{esc(title)}</span>"
        f"<span class='sk-badge {'done' if done else ''}'>{esc(status)} · {esc(badge)}</span></div>",
        unsafe_allow_html=True,
    )


def form_input():
    """Form pengajuan. Nama field dan nilai yang dikirim ke scoring tetap sama."""
    sec = {s[0]: s for s in FORM_SECTIONS}

    # 1. Identitas
    with st.container(border=True):
        _section_header(sec["identitas"][1], sec["identitas"][2], sec["identitas"][3])
        c1, c2 = st.columns(2)
        nama = c1.text_input("Nama lengkap pemohon", key="form_nama", placeholder="Sesuai KTP")
        nik = c2.text_input("NIK", key="form_nik", max_chars=16, placeholder="16 digit angka")
        if nik and not re.fullmatch(r"\d{16}", nik.strip()):
            n_digit = len(re.sub(r"\D", "", nik))
            c2.error(f"NIK harus 16 digit angka — saat ini {n_digit} digit angka.")
        alamat = st.text_area("Alamat domisili", key="form_alamat", placeholder="Alamat lengkap", height=80)

    # 2. Kemampuan dasar
    with st.container(border=True):
        _section_header(sec["dasar"][1], sec["dasar"][2], sec["dasar"][3])
        c1, c2 = st.columns(2)
        with c1:
            frekuensi_makan = _choice("Frekuensi makan per hari", "frekuensi makan per hari", "form_makan")
            mampu_berobat = _choice("Mampu berobat?", "mampu berobat", "form_berobat")
            baju = _choice("Mampu membeli baju 2× setahun?", "mampu beli baju 2x setahun", "form_baju")
        with c2:
            mampu_makan_gizi = _choice("Mampu membeli makanan bergizi?", "mampu beli makan yang bergizi", "form_gizi")
            bahan_bakar = _choice("Bahan bakar memasak sehari-hari", "bahan bakar memasak sehari hari", "form_bahan")

    # 3. Pendidikan & pekerjaan
    with st.container(border=True):
        _section_header(sec["pendidikan"][1], sec["pendidikan"][2], sec["pendidikan"][3])
        c1, c2 = st.columns(2)
        pekerjaan = c1.selectbox("Pekerjaan kepala keluarga", PILIHAN["pekerjaan"], index=None,
                                 placeholder="Pilih pekerjaan", key="form_pekerjaan")
        pendidikan = c2.selectbox("Pendidikan tertinggi", PILIHAN["pendidikan tertinggi"], index=None,
                                  placeholder="Pilih pendidikan", key="form_pendidikan")
        with c1:
            mampu_sekolah = _choice("Mampu menyekolahkan anak?", "mampu menyekolahkan anak", "form_mampu_sekolah")

    # 4. Aset kendaraan
    with st.container(border=True):
        _section_header(sec["aset"][1], sec["aset"][2], sec["aset"][3])
        c1, c2 = st.columns(2)
        with c1:
            punya_mobil = _choice("Memiliki mobil?", "punya mobil", "form_mobil")
        with c2:
            punya_motor = _choice("Memiliki motor?", "punya motor", "form_motor")

        punya_kendaraan = (str(punya_mobil).strip().lower() == "ya"
                           or str(punya_motor).strip().lower() == "ya")
        tidak_punya = (str(punya_mobil).strip().lower() == "tidak"
                       and str(punya_motor).strip().lower() == "tidak")

        if tidak_punya:
            # Tidak memiliki mobil maupun motor: kedua field diisi otomatis.
            st.session_state["form_jumlah"] = "0 kendaraan"
            st.session_state["form_kegunaan"] = "Tidak memiliki kendaraan"
            with c1:
                jumlah_kendaraan = _choice("Jumlah kendaraan", "jumlah kenderaan", "form_jumlah",
                                           options=["0 kendaraan"], disabled=True)
            with c2:
                kegunaan_kendaraan = _choice("Kegunaan kendaraan", "kegunaan kenderaan", "form_kegunaan",
                                             options=["Tidak memiliki kendaraan"], disabled=True)
            st.caption("Terisi otomatis karena pemohon tidak memiliki mobil maupun motor.")
        else:
            valid_jumlah = [j for j in PILIHAN["jumlah kenderaan"] if j != "0 kendaraan"]
            valid_kegunaan = [k for k in PILIHAN["kegunaan kenderaan"] if k != "Tidak memiliki kendaraan"]
            # Buang nilai otomatis sebelumnya agar field terbuka kembali.
            if st.session_state.get("form_jumlah") not in [None] + valid_jumlah:
                st.session_state.pop("form_jumlah", None)
            if st.session_state.get("form_kegunaan") not in [None] + valid_kegunaan:
                st.session_state.pop("form_kegunaan", None)
            with c1:
                jumlah_kendaraan = _choice("Jumlah kendaraan", "jumlah kenderaan", "form_jumlah",
                                           options=valid_jumlah, disabled=not punya_kendaraan)
            with c2:
                kegunaan_kendaraan = _choice("Kegunaan kendaraan", "kegunaan kenderaan", "form_kegunaan",
                                             options=valid_kegunaan, disabled=not punya_kendaraan)
            if not punya_kendaraan:
                st.caption("Jawab kepemilikan mobil dan motor terlebih dahulu.")

    # 5. Kondisi hunian
    with st.container(border=True):
        _section_header(sec["hunian"][1], sec["hunian"][2], sec["hunian"][3])
        c1, c2 = st.columns(2)
        with c1:
            tempat_tinggal = _choice("Status tempat tinggal", "tempat tinggal", "form_tempat")
            dinding = _choice("Dinding", "dinding", "form_dinding")
            lantai = _choice("Lantai", "lantai", "form_lantai")
        with c2:
            atap = _choice("Atap", "atap", "form_atap")
            dinding_keseluruhan = _choice("Dinding keseluruhan", "dinding keseluruhan", "form_dinding_all")
            konsumsi_listrik = _choice("Daya listrik", "konsumsi listrik", "form_listrik")

    # 6. Data tambahan (tidak masuk ke empat skor)
    with st.container(border=True):
        _section_header(sec["tambahan"][1], sec["tambahan"][2], sec["tambahan"][3])
        st.caption("Tetap wajib diisi untuk arsip, tetapi tidak memengaruhi hasil model.")
        c1, c2 = st.columns(2)
        gaji = c1.selectbox("Penghasilan per bulan", PILIHAN["gaji"], index=None,
                            placeholder="Pilih rentang penghasilan", key="form_gaji")
        with c2:
            gaji_makan = _choice("Penghasilan habis untuk makan?", "gaji untuk makan", "form_gaji_makan")
        with c1:
            beasiswa = _choice("Ada anggota keluarga penerima beasiswa?", "anggota keluarga penerima beasiswa", "form_beasiswa")

    # Aksi
    filled = sum(_filled(k) for _, _, _, fields in FORM_SECTIONS for k, _ in fields)
    sisa = FORM_TOTAL_FIELDS - filled
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
    c_info, c_reset, c_submit = st.columns([2.2, 1, 1.4], vertical_alignment="center")
    c_info.markdown(
        "Semua isian sudah lengkap." if sisa == 0 else f"Masih **{sisa} pertanyaan** belum diisi."
    )
    c_reset.button("Kosongkan form", use_container_width=True, on_click=reset_form,
                   help="Menghapus seluruh isian formulir.")
    submit = c_submit.button("Analisis kelayakan", type="primary", use_container_width=True,
                             icon=":material/analytics:", on_click=_submit_analysis)

    inp = {
        "nama": nama,
        "nik": nik,
        "alamat": alamat,
        "pekerjaan": pekerjaan,
        "gaji": gaji,
        "gaji untuk makan": gaji_makan,
        "tempat tinggal": tempat_tinggal,
        "atap": atap,
        "dinding": dinding,
        "dinding keseluruhan": dinding_keseluruhan,
        "lantai": lantai,
        "konsumsi listrik": konsumsi_listrik,
        "mampu berobat": mampu_berobat,
        "pendidikan tertinggi": pendidikan,
        "mampu menyekolahkan anak": mampu_sekolah,
        "anggota keluarga penerima beasiswa": beasiswa,
        "frekuensi makan per hari": frekuensi_makan,
        "mampu beli makan yang bergizi": mampu_makan_gizi,
        "punya mobil": punya_mobil,
        "punya motor": punya_motor,
        "kegunaan kenderaan": kegunaan_kendaraan,
        "jumlah kenderaan": jumlah_kendaraan,
        "mampu beli baju 2x setahun": baju,
        "bahan bakar memasak sehari hari": bahan_bakar,
    }
    return submit, inp

def normalize_form_input(inp: Dict[str, Any]) -> Dict[str, Any]:
    """
    Mengubah hanya nilai dropdown menjadi nilai internal yang kompatibel dengan
    mapping model lama. Data identitas seperti nama dan alamat tidak diubah
    menjadi huruf kecil agar tetap sesuai dengan input pemohon.
    """
    out = dict(inp)

    dropdown_fields = {
        "pekerjaan", "gaji", "gaji untuk makan",
        "tempat tinggal", "atap", "dinding", "dinding keseluruhan", "lantai",
        "konsumsi listrik", "mampu berobat", "pendidikan tertinggi",
        "mampu menyekolahkan anak", "anggota keluarga penerima beasiswa",
        "frekuensi makan per hari", "mampu beli makan yang bergizi",
        "punya mobil", "punya motor", "kegunaan kenderaan",
        "jumlah kenderaan", "mampu beli baju 2x setahun",
        "bahan bakar memasak sehari hari",
    }

    for key in dropdown_fields:
        value = out.get(key)
        if isinstance(value, str):
            cleaned = value.strip().lower()
            out[key] = FORM_VALUE_NORMALIZATION.get(cleaned, cleaned)

    # Identitas hanya dirapikan tanpa mengubah kapitalisasi nama/alamat.
    if isinstance(out.get("nama"), str):
        out["nama"] = out["nama"].strip()
    if isinstance(out.get("nik"), str):
        out["nik"] = out["nik"].strip()
    if isinstance(out.get("alamat"), str):
        out["alamat"] = out["alamat"].strip()

    return out


def validate(inp):
    required_fields = [
        "nama", "nik", "alamat", "pekerjaan", "gaji", "gaji untuk makan",
        "tempat tinggal", "atap", "dinding", "dinding keseluruhan", "lantai",
        "konsumsi listrik", "mampu berobat", "pendidikan tertinggi", "mampu menyekolahkan anak",
        "anggota keluarga penerima beasiswa", "frekuensi makan per hari", "mampu beli makan yang bergizi",
        "punya mobil", "punya motor", "kegunaan kenderaan", "jumlah kenderaan",
        "mampu beli baju 2x setahun", "bahan bakar memasak sehari hari"
    ]

    missing = []
    for x in required_fields:
        if blank(inp.get(x)):
            missing.append(x)

    errors = []

    # NIK harus tepat 16 digit angka.
    nik = str(inp.get("nik", "")).strip()
    if nik and not re.fullmatch(r"\d{16}", nik):
        errors.append("NIK harus terdiri atas tepat 16 digit angka.")

    # Nama harus berisi huruf dan spasi; angka tidak diperbolehkan.
    nama = str(inp.get("nama", "")).strip()
    if nama and (len(nama) < 2 or not re.fullmatch(r"[A-Za-zÀ-ÿ .,'-]+", nama)):
        errors.append("Nama lengkap hanya boleh memuat huruf, spasi, tanda titik, koma, apostrof, atau tanda hubung.")

    # Alamat minimal agar tidak berupa input yang terlalu singkat.
    alamat = str(inp.get("alamat", "")).strip()
    if alamat and len(alamat) < 5:
        errors.append("Alamat harus diisi secara lengkap.")

    # Validasi kondisi kendaraan.
    mobil = str(inp.get("punya mobil", "")).strip().lower()
    motor = str(inp.get("punya motor", "")).strip().lower()
    if mobil == "tidak" and motor == "tidak":
        if inp.get("jumlah kenderaan") != "0 kendaraan":
            errors.append("Jika tidak memiliki mobil maupun motor, jumlah kendaraan harus 0 kendaraan.")
        if inp.get("kegunaan kenderaan") != "tidak punya kenderaan":
            errors.append("Jika tidak memiliki mobil maupun motor, kegunaan kendaraan harus Tidak memiliki kendaraan.")
    elif mobil == "iya" or motor == "iya":
        if inp.get("jumlah kenderaan") in ("", None, "0 kendaraan"):
            errors.append("Jika memiliki mobil atau motor, jumlah kendaraan harus diisi.")
        if inp.get("kegunaan kenderaan") in ("", None, "tidak punya kenderaan"):
            errors.append("Jika memiliki mobil atau motor, kegunaan kendaraan harus diisi.")

    return missing, errors


# ══════════════════════════════════════════════════════════════════════════════
# HALAMAN
# ══════════════════════════════════════════════════════════════════════════════

def page_dashboard():
    head, act = st.columns([3, 1], vertical_alignment="bottom")
    with head:
        modern_header("Dashboard", "Ringkasan pengajuan SKTM dan kinerja model rekomendasi.")
    act.button("Mulai pengajuan baru", type="primary", use_container_width=True,
               on_click=go, args=("Pengajuan Baru",), icon=":material/add:")

    df = read_db()
    total = len(df)
    hasil = df["hasil_prediksi"].astype(str).str.lower() if not df.empty else pd.Series(dtype=str)
    layak = int((hasil == "layak").sum())
    tidak = int((hasil == "tidak layak").sum())

    c = st.columns(4)
    with c[0].container(border=True):
        st.metric("Total pengajuan", f"{total:,}")
    with c[1].container(border=True):
        st.metric("Direkomendasikan Layak", f"{layak:,}", f"{layak / total:.0%} dari total" if total else None, delta_color="off")
    with c[2].container(border=True):
        st.metric("Tidak Layak", f"{tidak:,}", f"{tidak / total:.0%} dari total" if total else None, delta_color="off")
    with c[3].container(border=True):
        st.metric("Batas keputusan", f"{threshold():.2f}", "probabilitas Layak minimum", delta_color="off")

    left, right = st.columns([3, 2], gap="medium")
    with left.container(border=True):
        h1, h2 = st.columns([3, 1], vertical_alignment="center")
        h1.markdown("#### Pengajuan terbaru")
        h2.button("Lihat semua", on_click=go, args=("Data Pengajuan",), use_container_width=True)
        if df.empty:
            st.info("Belum ada pengajuan. Mulai dari menu Pengajuan Baru.")
        else:
            w = df.copy()
            w["dt"] = pd.to_datetime(w["created_at"], errors="coerce")
            w = w.sort_values("dt", ascending=False).head(5)
            st.dataframe(
                pd.DataFrame({
                    "Pemohon": w["nama"].astype(str),
                    "Tanggal": w["dt"].dt.strftime("%d %b %Y"),
                    "Hasil": w["hasil_prediksi"].astype(str),
                    "Prob. Layak": pd.to_numeric(w["prob_layak"], errors="coerce") * 100,
                }),
                hide_index=True, use_container_width=True,
                column_config={"Prob. Layak": st.column_config.NumberColumn(format="%.1f%%")},
            )

    with right.container(border=True):
        st.markdown("#### Faktor paling berpengaruh")
        st.caption("Kontribusi tiap skor terhadap keputusan model.")
        st.markdown("".join(
            bar_html(SCORE_TITLES[sf], f"{pct:.1f}%".replace(".", ","), pct, note=SCORE_SHORT_NOTES[sf])
            for sf, pct in importance_rows()
        ), unsafe_allow_html=True)

    mm = metrics_load()
    cm = confusion_load()
    with st.container(border=True):
        st.markdown("#### Kinerja model pada data uji")
        if cm:
            st.caption(f"{cm['total']} data uji · threshold {threshold():.2f}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Akurasi", f"{mm['accuracy'] * 100:.1f}%")
        m2.metric("F1 kelas Tidak Layak", f"{mm['f1_tidak']:.2f}")
        m3.metric("ROC-AUC", f"{mm['roc_auc']:.2f}")
        if cm:
            m1.caption(f"{cm['tn'] + cm['tp']} dari {cm['total']} pemohon diprediksi dengan benar.")
            m2.caption(f"{cm['tn']} dari {cm['tn'] + cm['fp']} pemohon Tidak Layak berhasil dikenali.")
        m3.caption(metric_explanation("ROC-AUC", mm["roc_auc"]))
        if cm:
            st.warning(
                f"Hasil adalah rekomendasi. Di data uji, {cm['fn']} pemohon Layak ditandai Tidak Layak "
                f"dan {cm['fp']} sebaliknya, jadi keputusan akhir tetap melalui verifikasi petugas.",
                icon=":material/info:",
            )


def metric_explanation(metric: str, value: float) -> str:
    if metric == "ROC-AUC":
        if value >= 0.95:
            return "Model sangat baik membedakan Layak dan Tidak Layak."
        if value >= 0.85:
            return "Model baik membedakan Layak dan Tidak Layak."
        return "Pemisahan antar kelas masih perlu ditingkatkan."
    return "-"


def _back_to_form():
    """Kembali ke form dengan isian terakhir (state widget dibuang Streamlit saat form disembunyikan)."""
    for k, v in st.session_state.get("form_backup", {}).items():
        st.session_state[k] = v
    st.session_state["show_result"] = False


def _next_submission():
    reset_form()
    st.session_state.pop("form_backup", None)
    st.session_state.pop("last", None)
    st.session_state["show_result"] = False


def page_pengajuan():
    last = st.session_state.get("last")
    if last and st.session_state.get("show_result"):
        b1, b2, _ = st.columns([1, 1.3, 3])
        b1.button("← Kembali ke form", use_container_width=True, on_click=_back_to_form)
        b2.button("Pengajuan berikutnya", type="primary", use_container_width=True, on_click=_next_submission)
        modern_header("Hasil analisis", f"Tersimpan dengan ID {last['aid']} · total proses "
                      f"{format_processing_duration(last['res'].get('total_processing_seconds', 0))}.")
        render_result(last["inp"], last["X"], last["detail"], last["res"], last["aid"], key_prefix="last")
        return

    modern_header(
        "Pengajuan baru",
        "Semua pertanyaan wajib diisi. Pertanyaan dikelompokkan sesuai empat skor yang dinilai model.",
    )
    form_input()
    for message in st.session_state.pop("form_errors", []):
        st.error(message, icon=":material/error:")


# Pemetaan key widget → nama field input yang dipakai scoring/model.
FORM_KEY_TO_FIELD = {k: f for _, _, _, fields in FORM_SECTIONS for k, f in fields}


def _submit_analysis():
    """Callback tombol "Analisis kelayakan": validasi, skoring, prediksi, simpan.

    Dijalankan sebelum halaman digambar ulang, sehingga hasil langsung tampil
    tanpa st.rerun() dan isian form bisa dipulihkan dari form_backup.
    """
    raw = {field: st.session_state.get(key) for key, field in FORM_KEY_TO_FIELD.items()}
    inp = normalize_form_input(raw)
    missing, validation_errors = validate(inp)
    if missing:
        names = ", ".join(FORM_DISPLAY_NAMES.get(m, m) for m in missing)
        st.session_state["form_errors"] = [f"Masih ada {len(missing)} isian kosong: **{names}**."]
        return
    if validation_errors:
        st.session_state["form_errors"] = validation_errors
        return

    # REVISI DOSEN: pengukuran waktu komputasi ketika tombol analisis ditekan.
    total_start_counter = time.perf_counter()
    analysis_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    score_start = time.perf_counter()
    X, detail = build_scores(inp)
    score_processing_seconds = time.perf_counter() - score_start

    model_start = time.perf_counter()
    res = predict(X)
    model_processing_seconds = time.perf_counter() - model_start

    aid, timing_result = save_analysis(
        inp, X, detail, res,
        timing={
            "analysis_started_at": analysis_started_at,
            "score_processing_seconds": score_processing_seconds,
            "model_processing_seconds": model_processing_seconds,
            "_total_start_counter": total_start_counter,
        },
    )
    res.update(timing_result)
    st.session_state["last"] = {"aid": aid, "inp": inp, "X": X, "detail": detail, "res": res}
    st.session_state["form_backup"] = {k: st.session_state.get(k) for k in FORM_KEY_TO_FIELD}
    st.session_state["show_result"] = True
    st.toast("Analisis berhasil disimpan.", icon=":material/check_circle:")


def _delete_submission(aid: str):
    delete_analysis(aid)
    st.toast("Pengajuan dihapus.", icon=":material/delete:")


def page_data_pengajuan():
    opened = st.session_state.get("dp_open")
    if opened:
        row = row_by_id(opened)
        st.button("← Kembali ke daftar", on_click=lambda: st.session_state.update(dp_open=None))
        if row is None:
            st.error("Data tidak ditemukan.")
            return
        inp, X, detail, res = row_to_objects(row)
        modern_header(f"Hasil analisis — {row.get('nama', '-')}", f"ID {opened} · {row.get('created_at', '-')}")
        render_result(inp, X, detail, res, opened, key_prefix="dp")
        return

    head, act = st.columns([3, 1], vertical_alignment="bottom")
    with head:
        modern_header("Data pengajuan", "Semua hasil analisis yang tersimpan. Pilih baris untuk melihat ringkasan dan tindakannya.")
    if DATABASE_XLSX.exists():
        act.download_button(
            "Ekspor Excel", data=DATABASE_XLSX.read_bytes(), file_name=DATABASE_XLSX.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True, icon=":material/download:",
        )

    df = read_db()
    if df.empty:
        st.info("Belum ada data pengajuan yang tersimpan.")
        return

    w = df.copy()
    w["dt"] = pd.to_datetime(w["created_at"], errors="coerce")
    w["prob"] = pd.to_numeric(w["prob_layak"], errors="coerce").fillna(0.0)
    w["th"] = pd.to_numeric(w["threshold"], errors="coerce").fillna(threshold())
    w["hasil_l"] = w["hasil_prediksi"].astype(str).str.lower()
    w["dekat"] = (w["prob"] - w["th"]).abs() < NEAR_THRESHOLD_MARGIN
    w = w.sort_values("dt", ascending=False).reset_index(drop=True)

    counts = {
        "Semua": len(w),
        "Layak": int((w["hasil_l"] == "layak").sum()),
        "Tidak Layak": int((w["hasil_l"] == "tidak layak").sum()),
        "Dekat batas": int(w["dekat"].sum()),
    }
    c1, c2 = st.columns([1.3, 2], vertical_alignment="bottom")
    q = c1.text_input("Cari nama atau NIK", key="dp_q", placeholder="Ketik nama atau NIK…",
                      label_visibility="collapsed")
    filt = c2.segmented_control(
        "Filter", list(counts.keys()), key="dp_filter", default="Semua",
        format_func=lambda k: f"{k} · {counts[k]}", label_visibility="collapsed",
    ) or "Semua"

    if q:
        w = w[w["nama"].astype(str).str.contains(q, case=False, na=False, regex=False)
              | w["nik"].astype(str).str.contains(q, case=False, na=False, regex=False)]
    if filt == "Layak":
        w = w[w["hasil_l"] == "layak"]
    elif filt == "Tidak Layak":
        w = w[w["hasil_l"] == "tidak layak"]
    elif filt == "Dekat batas":
        w = w[w["dekat"]]
    w = w.reset_index(drop=True)

    if w.empty:
        st.warning("Tidak ada pengajuan yang cocok dengan pencarian atau filter.")
        return

    table_col, panel_col = st.columns([2.3, 1], gap="medium")
    with table_col:
        view = pd.DataFrame({
            "Pemohon": w["nama"].astype(str),
            "NIK": w["nik"].astype(str),
            "Tanggal": w["dt"].dt.strftime("%d %b %Y %H:%M"),
            "Hasil": w["hasil_prediksi"].astype(str),
            "Prob. Layak": w["prob"] * 100,
            "PDF": w["status_pdf"].replace("", "—").fillna("—").astype(str) if "status_pdf" in w.columns else "—",
        })
        event = st.dataframe(
            view, hide_index=True, use_container_width=True,
            on_select="rerun", selection_mode="single-row", key=f"dp_table_{filt}_{q}",
            column_config={"Prob. Layak": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)},
        )
        st.caption(f"Menampilkan {len(w)} dari {len(df)} pengajuan.")

    rows = event.selection.rows if event is not None else []
    with panel_col.container(border=True):
        if not rows:
            st.markdown("**Belum ada yang dipilih**")
            st.caption("Klik kotak di kiri baris tabel untuk melihat ringkasan, mengunduh PDF, atau menghapus.")
            return
        r = w.iloc[rows[0]]
        aid = str(r["analysis_id"])
        st.caption("Terpilih")
        st.markdown(f"<div style='font-size:1.15rem;font-weight:700'>{esc(r['nama'])}</div>"
                    f"<div class='sk-muted'>{esc(r['created_at'])}</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin:10px 0'>"
            f"{status_pill(r['hasil_prediksi'])}<span>{r['prob']:.1%} "
            f"<span class='sk-muted'>/ batas {r['th']:.0%}</span></span></div>",
            unsafe_allow_html=True,
        )
        if r["dekat"]:
            st.caption("⚠ Dekat batas keputusan — sebaiknya diverifikasi.")
        s1, s2 = st.columns(2)
        for i, sf in enumerate(SCORE_FEATURES):
            (s1 if i % 2 == 0 else s2).metric(SCORE_TITLES[sf], f"{safe_float(r[sf]):.0f}")

        st.button("Buka hasil lengkap", type="primary", use_container_width=True, key=f"dp_open_{aid}",
                  on_click=lambda a=aid: st.session_state.update(dp_open=a))
        inp, X, _, res = row_to_objects(r)
        pdf_download(inp, X, res, aid, key_prefix="dp_panel_pdf", primary=False)

        with st.popover("Hapus pengajuan…", use_container_width=True):
            st.markdown(f"Hapus pengajuan **{esc(r['nama'])}** secara permanen dari database?")
            st.button("Ya, hapus permanen", type="primary", key=f"dp_del_{aid}", use_container_width=True,
                      on_click=_delete_submission, args=(aid,))


def page_model():
    modern_header(
        "Tentang model",
        f"CatBoost menilai empat skor komposit dan memberi rekomendasi Layak bila probabilitasnya "
        f"≥ {threshold():.2f}. Rekomendasi ini pendukung keputusan, bukan pengganti verifikasi petugas.",
    )
    t1, t2, t3, t4 = st.tabs(["Cara kerja", "Aturan skor", "Evaluasi", "Batasan"])

    with t1:
        steps = [
            ("Petugas mengisi form", "Identitas dan 21 pertanyaan sosial-ekonomi."),
            ("Validasi", "Semua isian wajib, NIK 16 digit, dan aturan kendaraan diperiksa."),
            ("Jawaban jadi nilai 0–1", "18 jawaban dipetakan; nilai 1 berarti paling rentan."),
            ("Empat skor komposit", "Rata-rata nilai per kelompok: Hunian, Kemampuan Dasar, Aset Kendaraan, Pendidikan & Pekerjaan."),
            ("Prediksi CatBoost", "Model menghasilkan probabilitas Layak dan Tidak Layak."),
            ("Keputusan & penjelasan", f"Probabilitas dibandingkan dengan batas {threshold():.2f}; SHAP menjelaskan pengaruh tiap skor; hasil disimpan ke Excel."),
        ]
        c1, c2 = st.columns(2, gap="large")
        for i, (t, d) in enumerate(steps, 1):
            (c1 if i <= 3 else c2).markdown(f"**{i}. {t}**  \n{d}")

    with t2:
        rows = []
        for sf, comps in SCORE_COMPONENTS.items():
            for name, _, rule in comps:
                rows.append({
                    "Skor": SCORE_TITLES[sf],
                    "Pertanyaan": FORM_DISPLAY_NAMES.get(name, name),
                    "Nilai (0 = mampu, 1 = rentan)": rule,
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=680)
        st.caption("Skor komposit = rata-rata nilai komponen × 100.")

    with t3:
        mm = metrics_load()
        cm = confusion_load()
        c1, c2 = st.columns(2, gap="large")
        with c1.container(border=True):
            st.markdown("**Metrik data uji**" + (f" ({cm['total']} pemohon)" if cm else ""))
            st.dataframe(pd.DataFrame([
                {"Metrik": "Akurasi", "Nilai": f"{mm['accuracy'] * 100:.2f}%"},
                {"Metrik": "F1 Tidak Layak", "Nilai": f"{mm['f1_tidak']:.4f}"},
                {"Metrik": "ROC-AUC", "Nilai": f"{mm['roc_auc']:.4f}"},
            ]), hide_index=True, use_container_width=True)
            tambahan = []
            for label, key in [
                ("K-Fold Accuracy", "kfold_accuracy"), ("K-Fold F1 Tidak Layak", "kfold_f1_tidak"),
                ("K-Fold ROC-AUC", "kfold_roc_auc"), ("Multi-RS Accuracy", "multi_accuracy"),
                ("Multi-RS F1 Tidak Layak", "multi_f1_tidak"), ("Multi-RS ROC-AUC", "multi_roc_auc"),
            ]:
                val = mm.get(key)
                if val is not None and not pd.isna(val):
                    tambahan.append({"Pengujian": label, "Nilai": f"{float(val):.4f}"})
            if tambahan:
                st.markdown("**Pengujian tambahan**")
                st.dataframe(pd.DataFrame(tambahan), hide_index=True, use_container_width=True)
            st.caption(f"Sumber: {mm.get('source', '-')}")
        with c2.container(border=True):
            st.markdown("**Prediksi vs kenyataan**")
            if cm:
                st.markdown(f"""
                <div class="sk-cm">
                    <span></span><span class="sk-muted" style="text-align:center">Diprediksi Tidak Layak</span><span class="sk-muted" style="text-align:center">Diprediksi Layak</span>
                    <span class="sk-muted" style="align-self:center">Aslinya Tidak Layak</span>
                    <div class="good"><b>{cm['tn']}</b><br>benar</div>
                    <div class="fp"><b>{cm['fp']}</b><br>lolos keliru</div>
                    <span class="sk-muted" style="align-self:center">Aslinya Layak</span>
                    <div class="fn"><b>{cm['fn']}</b><br>tertolak keliru</div>
                    <div class="good"><b>{cm['tp']}</b><br>benar</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.caption("File evaluasi belum tersedia. Jalankan evaluasi_validasi_model.py.")

    with t4:
        st.markdown(
            f"- Hasil di dekat batas {threshold():.2f} paling tidak pasti dan sebaiknya diverifikasi di lapangan.\n"
            "- Penghasilan, penghasilan untuk makan, dan penerima beasiswa dicatat tetapi tidak dinilai model.\n"
            "- Surat yang dihasilkan adalah draft dan baru sah setelah ditandatangani pejabat berwenang.\n"
            "- Model mencerminkan pola data latih; perubahan kondisi di lapangan perlu dievaluasi ulang secara berkala."
        )


def sidebar() -> str:
    st.session_state.setdefault("nav", "Dashboard")
    with st.sidebar:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;padding:4px 4px 14px;">
            <div class="sk-brand-logo">S</div>
            <div><div style="font-weight:700;font-size:1.05rem;">SKTM Cerdas</div>
            <div class="sk-muted" style="font-size:.8rem;">Rekomendasi kelayakan</div></div>
        </div>
        """, unsafe_allow_html=True)
        st.button("Pengajuan baru", type="primary", use_container_width=True,
                  on_click=go, args=("Pengajuan Baru",), icon=":material/add:")
        page = st.radio(
            "Menu", PAGES, key="nav", label_visibility="collapsed",
            format_func=lambda p: f"{PAGE_ICONS[p]} {p}",
        )
        if page == "Pengajuan Baru" and not st.session_state.get("show_result"):
            st.divider()
            form_progress_sidebar()
        st.divider()
        st.toggle("Mode gelap", key="dark_mode", help="Ganti tampilan terang/gelap.")
        st.caption(f"Model CatBoost · 4 skor komposit  \nBatas Layak {threshold():.2f}")
    return page


def main():
    init_db()
    page = sidebar()
    if page == "Dashboard":
        page_dashboard()
    elif page == "Pengajuan Baru":
        page_pengajuan()
    elif page == "Data Pengajuan":
        page_data_pengajuan()
    elif page == "Tentang Model":
        page_model()


if __name__ == "__main__":
    main()
