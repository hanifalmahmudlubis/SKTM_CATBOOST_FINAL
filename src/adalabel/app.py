"""
app.py — Sistem Rekomendasi Kelayakan SKTM
==========================================
Aplikasi Streamlit berbasis CatBoost untuk penentuan kelayakan SKTM.
"""

# ══════════════════════════════════════════════════════════════════════════════
# PANDUAN LABEL KODE
# ══════════════════════════════════════════════════════════════════════════════
# LABEL: File ini sudah diberi label komentar untuk memudahkan pencarian saat
#        tes coding/sidang. Komentar hanya menjelaskan fungsi setiap bagian.
# CATATAN PENTING: Logika program, rumus skor, model CatBoost, SHAP, database,
#                  PDF, dan tampilan aplikasi tidak diubah.
# CARA CARI CEPAT:
# - Cari "HALAMAN DASHBOARD" untuk kode halaman dashboard.
# - Cari "HALAMAN ANALISIS PEMOHON" untuk form dan prediksi.
# - Cari "SKOR KOMPOSIT" untuk rumus pembentukan empat skor.
# - Cari "PREDIKSI CATBOOST" untuk proses prediksi model.
# - Cari "DATABASE CSV" untuk penyimpanan riwayat analisis.
# - Cari "PDF SKTM" untuk pembuatan draft PDF.
# - Cari "SIDEBAR" untuk menu navigasi aplikasi.


# LABEL: Import dasar Python dan library utama aplikasi.
from __future__ import annotations

import json
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# LABEL: Mengecek ketersediaan library CatBoost untuk memuat model final.
try:
    from catboost import CatBoostClassifier, Pool
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False

# LABEL: Mengecek ketersediaan ReportLab untuk fitur cetak/download draft PDF SKTM.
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
# LABEL: Mengatur konfigurasi dasar halaman Streamlit seperti judul, ikon, dan layout.
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Sistem Rekomendasi SKTM",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# THEME STATE
# LABEL: Menyimpan status tema light/dark mode di session_state Streamlit.
# ══════════════════════════════════════════════════════════════════════════════
if "theme" not in st.session_state:
    st.session_state.theme = "light"

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: toggle_theme
# FUNGSI: Mengubah tema aplikasi dari light ke dark atau sebaliknya.
# FUNGSI: Dipakai saat tombol tema di sidebar diklik.
# FUNGSI: Tidak berhubungan dengan model atau hasil prediksi.
# ─────────────────────────────────────────────────────────────────────────────
def toggle_theme():
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — MODERN DESIGN + DARK/LIGHT MODE
# LABEL: Mengatur tampilan visual aplikasi, warna tema, kartu, tombol, tabel, dan sidebar.
# ══════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: inject_css
# FUNGSI: Menyisipkan CSS kustom ke Streamlit.
# FUNGSI: Mengatur warna, kartu, tombol, tabel, expander, tab, dan tampilan light/dark.
# FUNGSI: Fungsi ini hanya mengubah tampilan, bukan logika model.
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    is_dark = st.session_state.theme == "dark"
    bg = "#0f172a" if is_dark else "#f8fafc"
    card = "#1e293b" if is_dark else "#ffffff"
    text = "#f1f5f9" if is_dark else "#0f172a"
    muted = "#94a3b8" if is_dark else "#64748b"
    border = "#334155" if is_dark else "#e2e8f0"
    primary = "#3b82f6" if is_dark else "#1e3a5f"
    success_bg = "#064e3b" if is_dark else "#dcfce7"
    success_text = "#6ee7b7" if is_dark else "#166534"
    error_bg = "#450a0a" if is_dark else "#fee2e2"
    error_text = "#fca5a5" if is_dark else "#991b1b"
    warning_bg = "#451a03" if is_dark else "#fffbeb"
    warning_text = "#fcd34d" if is_dark else "#92400e"
    info_bg = "#172554" if is_dark else "#eff6ff"
    info_text = "#93c5fd" if is_dark else "#1e40af"
    input_bg = "#1e293b" if is_dark else "#ffffff"
    input_border = "#475569" if is_dark else "#d1d5db"
    hover_bg = "#334155" if is_dark else "#f1f5f9"

    st.markdown(f"""
    <style>
        :root {{
            --bg: {bg};
            --card: {card};
            --text: {text};
            --muted: {muted};
            --border: {border};
            --primary: {primary};
            --success-bg: {success_bg};
            --success-text: {success_text};
            --error-bg: {error_bg};
            --error-text: {error_text};
            --warning-bg: {warning_bg};
            --warning-text: {warning_text};
            --info-bg: {info_bg};
            --info-text: {info_text};
            --input-bg: {input_bg};
            --input-border: {input_border};
            --hover-bg: {hover_bg};
        }}

        .stApp {{
            background: var(--bg);
            color: var(--text);
        }}

        section[data-testid="stSidebar"] {{
            background: var(--card);
            border-right: 1px solid var(--border);
        }}

        section[data-testid="stSidebar"] .stRadio label {{
            color: var(--text) !important;
        }}

        .main .block-container {{
            padding-top: 1.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1200px;
        }}

        h1, h2, h3, h4, h5, h6 {{
            color: var(--text) !important;
        }}

        .modern-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            transition: transform 0.2s, box-shadow 0.2s;
        }}

        .modern-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(0,0,0,0.12);
        }}

        .section-header {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 12px 16px;
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            margin-bottom: 16px;
            font-weight: 700;
            font-size: 0.95rem;
            color: var(--text);
        }}

        .section-header .icon {{
            font-size: 1.2rem;
        }}

        .section-header .line {{
            flex: 1;
            height: 1px;
            background: var(--border);
            margin-left: 8px;
        }}

        .result-box {{
            border-radius: 12px;
            padding: 24px;
            margin: 16px 0;
            text-align: center;
        }}

        .result-layak {{
            background: var(--success-bg);
            border: 2px solid var(--success-text);
            color: var(--success-text);
        }}

        .result-tidak {{
            background: var(--error-bg);
            border: 2px solid var(--error-text);
            color: var(--error-text);
        }}

        .score-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 16px;
            text-align: center;
            border-top: 4px solid var(--primary);
        }}

        .score-card .value {{
            font-size: 1.8rem;
            font-weight: 800;
            color: var(--text);
        }}

        .score-card .label {{
            font-size: 0.8rem;
            color: var(--muted);
            margin-top: 4px;
        }}

        .component-line {{
            background: var(--bg);
            border-left: 3px solid var(--primary);
            padding: 10px 14px;
            margin-bottom: 8px;
            border-radius: 0 8px 8px 0;
            font-size: 0.9rem;
            color: var(--text);
        }}

        .component-line .rule {{
            font-size: 0.8rem;
            color: var(--muted);
            margin-top: 4px;
        }}

        .stSelectbox > div > div, .stTextInput > div > div, .stTextArea > div > div {{
            background: var(--input-bg) !important;
            border-color: var(--input-border) !important;
            border-radius: 8px !important;
        }}

        .stSelectbox > div > div > div, .stTextInput > div > div > div {{
            color: var(--text) !important;
        }}

        .stButton > button {{
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.2s !important;
        }}

        .stButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
        }}

        div[data-testid="stDataFrame"] {{
            border: 1px solid var(--border);
            border-radius: 10px;
            overflow: hidden;
        }}

        [data-testid="stExpander"] {{
            background: var(--card);
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            margin-bottom: 10px;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 4px;
            border-bottom: 1px solid var(--border);
        }}

        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0 !important;
            padding: 8px 16px !important;
            font-weight: 500 !important;
            color: var(--muted) !important;
        }}

        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            color: var(--primary) !important;
            border-bottom: 2px solid var(--primary) !important;
        }}

        .stWarning, .stInfo, .stSuccess, .stError {{
            border-radius: 10px !important;
            border: none !important;
        }}

        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header {{visibility: hidden;}}

        ::-webkit-scrollbar {{
            width: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: var(--bg);
        }}
        ::-webkit-scrollbar-thumb {{
            background: var(--border);
            border-radius: 4px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: var(--muted);
        }}
    </style>
    """, unsafe_allow_html=True)

inject_css()

# ══════════════════════════════════════════════════════════════════════════════
# PATHS & CONSTANTS
# LABEL: Menentukan lokasi folder, file model, file metadata, output evaluasi, dan konstanta aplikasi.
# ══════════════════════════════════════════════════════════════════════════════
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
APP_DATA_DIR = BASE_DIR / "app_data"
APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
RIWAYAT_DB = APP_DATA_DIR / "riwayat_analisis.csv"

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
DEFAULT_THRESHOLD = 0.50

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

PILIHAN = {
    "pekerjaan": ["buruh", "karyawan", "keamanan", "mandor", "pedagang", "pekerja jasa", "pekerja lepas", "pemulung", "pengemudi", "sektor agro", "tukang"],
    "gaji": ["0-500000", "500001-1000000", "1000001-1500000", "1500001-2000000", ">2000000"],
    "gaji untuk makan": ["iya", "tidak"],
    "tempat tinggal": ["menumpang", "menyewa", "milik sendiri"],
    "atap": ["seng kualitas rendah", "seng kualitas baik"],
    "dinding": ["kayu", "tembok kualitas rendah", "tembok kualitas baik"],
    "dinding keseluruhan": ["plester", "beton"],
    "lantai": ["semen", "keramik"],
    "konsumsi listrik": ["0-450", "451-900", ">900"],
    "mampu berobat": ["tidak", "iya"],
    "pendidikan tertinggi": ["sd", "smp", "sma", "smk", "d3", "s1"],
    "mampu menyekolahkan anak": ["tidak", "iya"],
    "anggota keluarga penerima beasiswa": ["tidak", "iya"],
    "frekuensi makan per hari": ["≤2 kali", "3 kali atau lebih"],
    "mampu beli makan yang bergizi": ["tidak", "iya"],
    "punya mobil": ["tidak", "iya"],
    "punya motor": ["tidak", "iya"],
    "kegunaan kenderaan": ["tidak punya kenderaan", "untuk bekerja", "untuk mobilitas"],
    "jumlah kenderaan": ["0 kendaraan", "1 kendaraan", "2 kendaraan atau lebih"],
    "mampu beli baju 2x setahun": ["tidak", "iya"],
    "bahan bakar memasak sehari hari": ["kayu bakar", "gas 3 kg"],
}

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# LABEL: Kumpulan fungsi bantu untuk membersihkan input, konversi angka, membaca metrik, dan menjelaskan keputusan.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: blank
# FUNGSI: Mengecek apakah suatu input kosong.
# FUNGSI: Dipakai untuk validasi form pemohon.
# ─────────────────────────────────────────────────────────────────────────────
def blank(v: Any) -> bool:
    return v is None or str(v).strip() == ""

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: n
# FUNGSI: Menormalkan input menjadi teks kecil dan tanpa spasi berlebih.
# FUNGSI: Dipakai sebelum mapping kategori.
# ─────────────────────────────────────────────────────────────────────────────
def n(v: Any) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip().lower()

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: cs
# FUNGSI: Fungsi umum untuk mengambil skor kategori dari dictionary mapping.
# FUNGSI: Dipakai oleh seluruh fungsi scoring seperti pekerjaan, pendidikan, hunian, dan kendaraan.
# ─────────────────────────────────────────────────────────────────────────────
def cs(v: Any, mp: Dict[str, float], default: float = 0.0) -> float:
    return float(mp.get(n(v), default))


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: angka_dari_label
# FUNGSI: Mengubah label dropdown tertentu menjadi angka.
# FUNGSI: Contoh: 0-450 menjadi 450, ≤2 kali menjadi 2, 0 kendaraan menjadi 0.
# ─────────────────────────────────────────────────────────────────────────────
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



# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: safe_float
# FUNGSI: Mengubah nilai menjadi float dengan fallback aman jika gagal.
# FUNGSI: Dipakai saat membaca metrik dari CSV.
# ─────────────────────────────────────────────────────────────────────────────
def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: read_metric_mean_csv
# FUNGSI: Membaca nilai rata-rata metrik dari file CSV agregat evaluasi.
# FUNGSI: Dipakai untuk K-Fold dan Multi-Random-State.
# ─────────────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: decision_reason
# FUNGSI: Membuat teks alasan keputusan berdasarkan P(Layak) dan threshold.
# FUNGSI: Menjelaskan kenapa hasil menjadi Layak atau Tidak Layak.
# ─────────────────────────────────────────────────────────────────────────────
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
# LABEL: Bagian ini berisi mapping kategori input menjadi skor numerik 0-1 untuk membentuk skor komposit.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_tempat
# FUNGSI: Mapping tempat tinggal menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def score_tempat(v):    return cs(v, {"milik sendiri": 0, "menyewa": 0.5, "menumpang": 1})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_atap
# FUNGSI: Mapping kondisi atap menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def score_atap(v):      return cs(v, {"seng kualitas baik": 0, "seng kualitas rendah": 1})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_dinding
# FUNGSI: Mapping jenis/kualitas dinding menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def score_dinding(v):   return cs(v, {"tembok kualitas baik": 0, "tembok kualitas rendah": 0.5, "kayu": 1})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_dinding_all
# FUNGSI: Mapping kondisi keseluruhan dinding menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def score_dinding_all(v): return cs(v, {"beton": 0, "plester": 1})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_lantai
# FUNGSI: Mapping jenis lantai menjadi skor kerentanan hunian.
# ─────────────────────────────────────────────────────────────────────────────
def score_lantai(v):    return cs(v, {"keramik": 0, "semen": 1})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_bahan
# FUNGSI: Mapping bahan bakar memasak menjadi skor kemampuan dasar.
# ─────────────────────────────────────────────────────────────────────────────
def score_bahan(v):     return cs(v, {"gas 3 kg": 0.5, "kayu bakar": 1}, 0.5)
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_tidak
# FUNGSI: Mapping jawaban iya/tidak untuk indikator kemampuan.
# FUNGSI: iya=0 berarti tidak menambah kerentanan, tidak=1 berarti menambah kerentanan.
# ─────────────────────────────────────────────────────────────────────────────
def score_tidak(v):     return cs(v, {"iya": 0, "tidak": 1})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_makan
# FUNGSI: Mapping frekuensi makan per hari menjadi skor kemampuan dasar.
# ─────────────────────────────────────────────────────────────────────────────
def score_makan(v):
    x = angka_dari_label(v, default=None)
    if x is None:
        return 0.0
    if x >= 3:
        return 0.0
    if x <= 2:
        return 1.0
    return 0.0
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_listrik
# FUNGSI: Mapping konsumsi listrik menjadi skor kondisi hunian.
# ─────────────────────────────────────────────────────────────────────────────
def score_listrik(v):
    x = angka_dari_label(v, default=None)
    if x is None:
        return 0.0
    if x <= 450:
        return 1.0
    if x <= 900:
        return 0.5
    return 0.0
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_jumlah
# FUNGSI: Mapping jumlah kendaraan menjadi skor aset kendaraan.
# ─────────────────────────────────────────────────────────────────────────────
def score_jumlah(v):
    x = angka_dari_label(v, default=None)
    if x is None:
        return 0.0
    if x <= 0:
        return 1.0
    if x == 1:
        return 0.5
    return 0.0
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_kegunaan
# FUNGSI: Mapping kegunaan kendaraan menjadi skor aset kendaraan.
# ─────────────────────────────────────────────────────────────────────────────
def score_kegunaan(v):  return cs(v, {"tidak punya kenderaan": 1, "untuk bekerja": 0.5, "untuk mobilitas": 0})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_pendidikan
# FUNGSI: Mapping pendidikan tertinggi menjadi skor pendidikan-pekerjaan.
# ─────────────────────────────────────────────────────────────────────────────
def score_pendidikan(v): return cs(v, {"sd": 1, "smp": 0.667, "sma": 0.333, "smk": 0.333, "d3": 0, "s1": 0})
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_pekerjaan
# FUNGSI: Mapping kategori pekerjaan menjadi skor pendidikan-pekerjaan.
# FUNGSI: Skor lebih tinggi berarti pekerjaan dianggap lebih rentan secara ekonomi.
# ─────────────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: component_text
# FUNGSI: Mengubah skor komponen menjadi deskripsi kerentanan rendah/sedang/tinggi.
# FUNGSI: Dipakai dalam drill-down skor.
# ─────────────────────────────────────────────────────────────────────────────
def component_text(score: float) -> str:
    if score >= 0.75: return "kerentanan tinggi"
    if score >= 0.50: return "kerentanan sedang"
    if score > 0:     return "kerentanan rendah"
    return "tidak menambah kerentanan"

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: build_scores
# FUNGSI: Membangun empat skor komposit dari seluruh input form.
# FUNGSI: Output utama: dataframe 4 skor untuk CatBoost dan dataframe detail komponen untuk drill-down.
# ─────────────────────────────────────────────────────────────────────────────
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
# LABEL: Bagian ini memuat model CatBoost, metadata training, dan threshold keputusan final.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: first_existing
# FUNGSI: Mencari file pertama yang benar-benar ada dari daftar kandidat path.
# FUNGSI: Dipakai untuk mencari model, metadata, evaluasi, SHAP, dan output training.
# ─────────────────────────────────────────────────────────────────────────────
def first_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None

@st.cache_resource(show_spinner=False)
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: load_model
# FUNGSI: Memuat model CatBoost final dari file .cbm.
# FUNGSI: Fungsi ini divalidasi agar model memakai empat skor komposit sesuai urutan SCORE_FEATURES.
# ─────────────────────────────────────────────────────────────────────────────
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
# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: load_meta
# FUNGSI: Memuat metadata model seperti selected_threshold dari file .pkl.
# FUNGSI: Dipakai untuk mengambil threshold final hasil tuning.
# ─────────────────────────────────────────────────────────────────────────────
def load_meta() -> Dict[str, Any]:
    p = first_existing(META_CANDIDATES)
    if p is None:
        return {}
    try:
        x = joblib.load(p)
        return x if isinstance(x, dict) else {}
    except Exception:
        return {}

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: threshold
# FUNGSI: Mengambil threshold keputusan final.
# FUNGSI: Jika metadata tidak ada, memakai DEFAULT_THRESHOLD.
# ─────────────────────────────────────────────────────────────────────────────
def threshold() -> float:
    try:
        return float(load_meta().get("selected_threshold", DEFAULT_THRESHOLD))
    except Exception:
        return DEFAULT_THRESHOLD

# ══════════════════════════════════════════════════════════════════════════════
# SHAP
# LABEL: Bagian ini menghitung kontribusi SHAP lokal untuk menjelaskan hasil prediksi per pemohon.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: fallback_shap
# FUNGSI: Membuat SHAP sederhana sebagai fallback jika SHAP CatBoost tidak tersedia.
# FUNGSI: Dipakai agar aplikasi tetap bisa berjalan saat model/file SHAP bermasalah.
# ─────────────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: local_shap
# FUNGSI: Menghitung SHAP lokal dari model CatBoost untuk satu data pemohon.
# FUNGSI: Menjelaskan skor mana yang mendorong Layak atau Tidak Layak.
# ─────────────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: predict
# FUNGSI: PREDIKSI CATBOOST: Menghasilkan probabilitas Layak, probabilitas Tidak Layak, label prediksi, alasan keputusan, dan SHAP lokal.
# FUNGSI: Jika model tidak tersedia, aplikasi memakai fallback berbasis rata-rata skor agar demo tetap berjalan.
# ─────────────────────────────────────────────────────────────────────────────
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
# DATABASE (CSV)
# LABEL: Bagian ini menyimpan, membaca, menghapus, dan mengambil riwayat analisis dalam file CSV.
# ══════════════════════════════════════════════════════════════════════════════

COLS = [
    "analysis_id", "created_at", "nama", "nik", "alamat",
    "hasil_prediksi", "prob_layak", "prob_tidak", "threshold", "status_pdf",
    *SCORE_FEATURES,
    "input_json", "score_detail_json", "shap_json",
]

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: init_db
# FUNGSI: Membuat file database riwayat CSV jika belum ada.
# ─────────────────────────────────────────────────────────────────────────────
def init_db():
    if not RIWAYAT_DB.exists():
        pd.DataFrame(columns=COLS).to_csv(RIWAYAT_DB, index=False)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: read_db
# FUNGSI: Membaca database riwayat analisis dari CSV.
# FUNGSI: Juga melakukan migrasi ringan agar data versi lama tetap terbaca.
# ─────────────────────────────────────────────────────────────────────────────
def read_db() -> pd.DataFrame:
    init_db()
    try:
        df = pd.read_csv(RIWAYAT_DB)
    except Exception:
        df = pd.DataFrame(columns=COLS)

    # Migrasi ringan dari versi lama agar data lama tidak hilang cuma karena nama kolom berubah.
    if "nama" not in df.columns and "nama pemohon" in df.columns:
        df["nama"] = df["nama pemohon"]
    if "created_at" not in df.columns and "tanggal_analisis" in df.columns:
        df["created_at"] = df["tanggal_analisis"]

    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    return df[COLS]

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: write_db
# FUNGSI: Menyimpan dataframe riwayat analisis ke CSV.
# ─────────────────────────────────────────────────────────────────────────────
def write_db(df: pd.DataFrame):
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    df[COLS].to_csv(RIWAYAT_DB, index=False)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: save_analysis
# FUNGSI: Menyimpan hasil analisis baru ke database CSV.
# FUNGSI: Data yang disimpan: input, skor komposit, hasil prediksi, probabilitas, detail skor, dan SHAP.
# ─────────────────────────────────────────────────────────────────────────────
def save_analysis(inp, X, detail, result) -> str:
    df  = read_db()
    aid = str(uuid.uuid4())[:8]
    row = {
        "analysis_id":      aid,
        "created_at":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nama":             inp.get("nama", ""),
        "nik":              inp.get("nik", ""),
        "alamat":           inp.get("alamat", ""),
        "hasil_prediksi":   result["prediction_label"],
        "prob_layak":       result["prob_layak"],
        "prob_tidak":       result["prob_tidak"],
        "threshold":        result["threshold"],
        "status_pdf":       "Belum dicetak",
        "input_json":       json.dumps(inp, ensure_ascii=False),
        "score_detail_json": detail.to_json(orient="records", force_ascii=False),
        "shap_json":        result["shap_df"].to_json(orient="records", force_ascii=False),
    }
    for sf in SCORE_FEATURES:
        row[sf] = float(X[sf].iloc[0])
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    write_db(df)
    return aid

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: update_pdf_status
# FUNGSI: Mengubah status PDF menjadi Sudah dicetak setelah tombol download PDF digunakan.
# ─────────────────────────────────────────────────────────────────────────────
def update_pdf_status(aid: str):
    df = read_db()
    df.loc[df["analysis_id"].astype(str) == str(aid), "status_pdf"] = "Sudah dicetak"
    write_db(df)


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: delete_analysis
# FUNGSI: Menghapus satu riwayat analisis berdasarkan analysis_id.
# FUNGSI: Juga membersihkan session_state terkait detail yang sedang terbuka.
# ─────────────────────────────────────────────────────────────────────────────
def delete_analysis(aid: str):
    df = read_db()
    df = df[df["analysis_id"].astype(str) != str(aid)].reset_index(drop=True)
    write_db(df)

    # Bersihkan state detail yang sedang terbuka.
    for key in list(st.session_state.keys()):
        if key.endswith("_selected") and st.session_state.get(key) == aid:
            st.session_state[key] = None
    if "last" in st.session_state and st.session_state["last"].get("aid") == aid:
        del st.session_state["last"]

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: row_by_id
# FUNGSI: Mengambil satu baris riwayat analisis berdasarkan analysis_id.
# ─────────────────────────────────────────────────────────────────────────────
def row_by_id(aid: str) -> Optional[pd.Series]:
    df  = read_db()
    hit = df[df["analysis_id"].astype(str) == str(aid)]
    return None if hit.empty else hit.iloc[0]

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: parse_records
# FUNGSI: Mengubah JSON records menjadi DataFrame.
# FUNGSI: Dipakai untuk membaca kembali detail skor dan SHAP dari database CSV.
# ─────────────────────────────────────────────────────────────────────────────
def parse_records(value) -> pd.DataFrame:
    try:
        return pd.DataFrame(json.loads(value))
    except Exception:
        return pd.DataFrame()

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: row_to_objects
# FUNGSI: Mengubah satu baris database menjadi objek input, skor, detail, dan hasil prediksi.
# FUNGSI: Dipakai saat membuka detail riwayat atau mencetak PDF.
# ─────────────────────────────────────────────────────────────────────────────
def row_to_objects(row: pd.Series):
    inp    = json.loads(row["input_json"])
    X      = pd.DataFrame([{sf: float(row[sf]) for sf in SCORE_FEATURES}])[SCORE_FEATURES]
    detail = parse_records(row["score_detail_json"])
    shap   = parse_records(row["shap_json"])
    prob_l = float(row["prob_layak"])
    th = float(row["threshold"])
    pred_label = row["hasil_prediksi"]
    pred_int = 1 if str(pred_label).lower() == "layak" else 0
    res    = {
        "prediction_label": pred_label,
        "prob_layak":       prob_l,
        "prob_tidak":       float(row["prob_tidak"]),
        "threshold":        th,
        "decision_reason":  decision_reason(prob_l, th, pred_int),
        "shap_df":          shap,
        "model_available":  True,
    }
    return inp, X, detail, res

# ══════════════════════════════════════════════════════════════════════════════
# PDF
# LABEL: Bagian ini membuat draft PDF SKTM menggunakan ReportLab untuk pemohon yang diprediksi Layak.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: create_pdf
# FUNGSI: PDF SKTM: Membuat draft surat keterangan dalam format PDF menggunakan ReportLab.
# FUNGSI: Berisi kop surat, identitas pemohon, hasil rekomendasi, probabilitas, threshold, dan tanda tangan.
# ─────────────────────────────────────────────────────────────────────────────
def create_pdf(inp, X, result) -> bytes:
    if not REPORTLAB_AVAILABLE:
        return b""

    # LABEL: Helper lokal untuk format tanggal Indonesia pada PDF.
    def format_tanggal_indonesia(dt: datetime) -> str:
        bulan = [
            "Januari", "Februari", "Maret", "April", "Mei", "Juni",
            "Juli", "Agustus", "September", "Oktober", "November", "Desember"
        ]
        return f"{dt.day} {bulan[dt.month - 1]} {dt.year}"

    # LABEL: Helper lokal untuk mencari logo pemerintah/dinas jika file logo tersedia.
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

    # LABEL: Variabel story berisi urutan elemen PDF dari kop surat sampai tanda tangan.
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
# LABEL: Bagian ini membaca metrik evaluasi model dan feature importance/SHAP untuk dashboard dan ringkasan model.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: metrics_load
# FUNGSI: Membaca metrik evaluasi model untuk dashboard/ringkasan model.
# FUNGSI: Prioritas: evaluasi final test set, lalu ablation full model, lalu fallback.
# ─────────────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: importance_load
# FUNGSI: Membaca kontribusi fitur/SHAP global untuk dashboard.
# FUNGSI: Prioritas: SHAP global, feature importance training, robustness importance, lalu fallback netral.
# ─────────────────────────────────────────────────────────────────────────────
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
# UI COMPONENTS
# LABEL: Kumpulan komponen tampilan yang dipakai ulang di beberapa halaman aplikasi.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: modern_header
# FUNGSI: Komponen UI untuk menampilkan judul dan subtitle halaman.
# ─────────────────────────────────────────────────────────────────────────────
def modern_header(title: str, subtitle: str = ""):
    is_dark = st.session_state.theme == "dark"
    text_color = "#f1f5f9" if is_dark else "#0f172a"
    sub_color = "#94a3b8" if is_dark else "#64748b"
    st.markdown(f"""
    <div style="margin-bottom: 4px;">
        <h1 style="color: {text_color}; font-size: 1.6rem; font-weight: 700; margin: 0;">
            {title}
        </h1>
    </div>
    """, unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"""
        <div style="color: {sub_color}; font-size: 0.9rem; margin-bottom: 16px;">
            {subtitle}
        </div>
        """, unsafe_allow_html=True)
    st.markdown("<hr style='margin: 8px 0 20px 0; border-color: var(--border);'>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: result_card
# FUNGSI: Komponen UI untuk menampilkan hasil prediksi Layak/Tidak Layak, probabilitas, threshold, dan alasan keputusan.
# ─────────────────────────────────────────────────────────────────────────────
def result_card(result: Dict[str, Any]):
    lbl = result["prediction_label"]
    prob_layak = result["prob_layak"]
    prob_tidak = result["prob_tidak"]
    note = result.get("decision_reason", "")

    if lbl == "Layak":
        css_class = "result-layak"
        icon = "✅"
        status = "LAYAK"
    else:
        css_class = "result-tidak"
        icon = "❌"
        status = "TIDAK LAYAK"

    st.markdown(f"""
    <div class="result-box {css_class}">
        <div style="font-size: 1.1rem; margin-bottom: 8px;">{icon} <strong>HASIL PREDIKSI: {status}</strong></div>
        <div style="display: flex; justify-content: center; gap: 32px; flex-wrap: wrap;">
            <div>
                <div style="font-size: 0.75rem; opacity: 0.8; margin-bottom: 2px;">Probabilitas Layak</div>
                <div style="font-size: 1.2rem; font-weight: 700;">{prob_layak:.2%}</div>
            </div>
            <div>
                <div style="font-size: 0.75rem; opacity: 0.8; margin-bottom: 2px;">Probabilitas Tidak Layak</div>
                <div style="font-size: 1.2rem; font-weight: 700;">{prob_tidak:.2%}</div>
            </div>
            <div>
                <div style="font-size: 0.75rem; opacity: 0.8; margin-bottom: 2px;">Threshold</div>
                <div style="font-size: 1.2rem; font-weight: 700;">{result['threshold']:.2f}</div>
            </div>
        </div>
        <div style="margin-top: 12px; font-size: 0.82rem; opacity: 0.92;">
            {note}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_cards_modern
# FUNGSI: Komponen UI untuk menampilkan empat skor komposit dalam bentuk kartu.
# ─────────────────────────────────────────────────────────────────────────────
def score_cards_modern(X: pd.DataFrame):
    is_dark = st.session_state.theme == "dark"
    colors = ["#3b82f6", "#f59e0b", "#10b981", "#8b5cf6"]
    icons = ["🏠", "🍽️", "🚗", "🎓"]

    st.markdown("<div style='margin-bottom: 12px; font-weight: 700; font-size: 1rem;'>📊 Ringkasan Skor Komposit</div>", unsafe_allow_html=True)
    cols = st.columns(4)
    for i, sf in enumerate(SCORE_FEATURES):
        val = float(X[sf].iloc[0])
        with cols[i]:
            st.markdown(f"""
            <div class="score-card" style="border-top-color: {colors[i]};">
                <div style="font-size: 1.4rem; margin-bottom: 4px;">{icons[i]}</div>
                <div class="value">{val:.2f}</div>
                <div class="label">{SCORE_TITLES[sf]}</div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: score_drilldown
# FUNGSI: Komponen UI untuk menampilkan rincian komponen pembentuk setiap skor komposit.
# FUNGSI: Juga menampilkan nilai SHAP lokal per skor jika tersedia.
# ─────────────────────────────────────────────────────────────────────────────
def score_drilldown(X: pd.DataFrame, detail: pd.DataFrame, shap):
    shap_map, arah_map = {}, {}
    if shap is not None and not shap.empty:
        shap_map = shap.set_index("score_feature")["shap_value"].to_dict()
        arah_map = shap.set_index("score_feature")["arah"].to_dict()

    for sf in SCORE_FEATURES:
        sv = shap_map.get(sf)
        shap_txt = f" | SHAP: {sv:+.4f} ({arah_map.get(sf, '-')})" if sv is not None else ""
        with st.expander(f"📋 {SCORE_TITLES[sf]} — Skor: {float(X[sf].iloc[0]):.2f} {shap_txt}"):
            part = detail[detail["score_feature"] == sf]
            for _, r in part.iterrows():
                st.markdown(f"**{r['component']}** = `{r['input_value']}` → Nilai Komponen: **{r['component_score_0_1']:.2f}**")
                st.caption(f"_{r['component_sentence']} (Bobot: {r['component_weight']:.2f})_")

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: shap_table
# FUNGSI: Komponen UI untuk menampilkan tabel SHAP lokal.
# ─────────────────────────────────────────────────────────────────────────────
def shap_table(shap: pd.DataFrame):
    if shap is None or shap.empty:
        st.info("SHAP tidak tersedia.")
        return
    show = shap[["score_title", "score_value_0_100", "shap_value", "arah"]].copy()
    show.columns = ["Skor", "Nilai Skor", "SHAP", "Arah"]
    st.dataframe(show, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: pdf_button
# FUNGSI: Komponen UI tombol download draft PDF SKTM.
# FUNGSI: Tombol hanya aktif untuk hasil prediksi Layak.
# ─────────────────────────────────────────────────────────────────────────────
def pdf_button(inp, X, result, aid=None):
    if result.get("prediction_label") != "Layak":
        st.info("📄 PDF hanya dapat dicetak untuk hasil prediksi **Layak**.")
        return
    if not REPORTLAB_AVAILABLE:
        st.warning("Fitur PDF membutuhkan library reportlab. Jalankan: `pip install reportlab`")
        return

    data = create_pdf(inp, X, result)
    name = str(inp.get("nama", "pemohon")).strip().replace(" ", "_").lower() or "pemohon"
    st.download_button(
        label="⬇ Download Draft PDF SKTM",
        data=data,
        file_name=f"draft_sktm_{name}_{aid or 'baru'}.pdf",
        mime="application/pdf",
        on_click=update_pdf_status if aid else None,
        args=(aid,) if aid else None,
        key=f"pdf_{aid or uuid.uuid4()}",
        type="primary"
    )

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: full_detail
# FUNGSI: Komponen gabungan detail analisis.
# FUNGSI: Menampilkan result card, skor komposit, drill-down, SHAP lokal, data input, dan PDF.
# ─────────────────────────────────────────────────────────────────────────────
def full_detail(inp, X, detail, result, aid=None):
    st.markdown("<br>", unsafe_allow_html=True)
    result_card(result)
    score_cards_modern(X)
    st.write("")

    t1, t2, t3, t4 = st.tabs(["📊 Drill-down Skor", "🔍 SHAP Lokal", "📋 Data Input", "📄 PDF"])
    with t1:
        score_drilldown(X, detail, result.get("shap_df"))
    with t2:
        shap_table(result.get("shap_df", pd.DataFrame()))
    with t3:
        df_inp = pd.DataFrame([inp]).T.reset_index()
        df_inp.columns = ["Field", "Nilai"]
        st.dataframe(df_inp, use_container_width=True, hide_index=True)
    with t4:
        pdf_button(inp, X, result, aid)

# ══════════════════════════════════════════════════════════════════════════════
# STRUCTURE SKOR DISPLAY
# LABEL: Menampilkan struktur empat skor komposit dan aturan mapping setiap komponennya.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: render_struktur_skor
# FUNGSI: Menampilkan struktur empat skor komposit beserta aturan mapping setiap komponennya.
# ─────────────────────────────────────────────────────────────────────────────
def render_struktur_skor():
    st.markdown("""
    <div class="section-header">
        <span class="icon">📐</span>
        <span>Struktur Skor Komposit</span>
        <span class="line"></span>
    </div>
    """, unsafe_allow_html=True)

    struktur_data = {
        "🏠 Kondisi Hunian": [
            ("tempat tinggal", "milik sendiri=0, menyewa=0.5, menumpang=1"),
            ("atap", "seng kualitas baik=0, seng kualitas rendah=1"),
            ("dinding", "tembok baik=0, tembok rendah=0.5, kayu=1"),
            ("dinding keseluruhan", "beton=0, plester=1"),
            ("lantai", "keramik=0, semen=1"),
            ("konsumsi listrik", "0-450=1, 451-900=0.5, >900=0"),
        ],
        "🍽️ Kemampuan Dasar": [
            ("frekuensi makan per hari", "≤2 kali=1, 3 kali atau lebih=0"),
            ("mampu beli makan yang bergizi", "iya=0, tidak=1"),
            ("mampu berobat", "iya=0, tidak=1"),
            ("bahan bakar memasak sehari hari", "gas 3 kg=0.5, kayu bakar=1"),
            ("mampu beli baju 2x setahun", "iya=0, tidak=1"),
        ],
        "🚗 Aset Kendaraan": [
            ("punya mobil", "iya=0, tidak=1"),
            ("punya motor", "iya=0, tidak=1"),
            ("jumlah kenderaan", "0=1, 1=0.5, ≥2=0"),
            ("kegunaan kenderaan", "tidak punya=1, untuk bekerja=0.5, mobilitas=0"),
        ],
        "🎓 Pendidikan & Pekerjaan": [
            ("pekerjaan", "rentan tinggi=1, sedang=0.667/0.333, stabil=0"),
            ("pendidikan tertinggi", "sd=1, smp=0.667, sma/smk=0.333, d3/s1=0"),
            ("mampu menyekolahkan anak", "iya=0, tidak=1"),
        ],
    }

    for title, items in struktur_data.items():
        with st.expander(title):
            for var, rule in items:
                st.markdown(f"""
                <div class="component-line">
                    <strong>{var}</strong>
                    <div class="rule">{rule}</div>
                </div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED FORM — NOT CATEGORIZED BY SCORE (Single continuous form)
# LABEL: Bagian ini membangun form input pemohon dan validasi sebelum dianalisis model.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: reset_form
# FUNGSI: Mengosongkan seluruh field form input dengan menghapus session_state form_.
# ─────────────────────────────────────────────────────────────────────────────
def reset_form():
    keys_to_clear = [k for k in st.session_state.keys() if k.startswith("form_")]
    for k in keys_to_clear:
        del st.session_state[k]

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: form_input
# FUNGSI: HALAMAN ANALISIS PEMOHON: Membangun formulir input data pemohon.
# FUNGSI: Berisi identitas, pekerjaan, hunian, kemampuan dasar, pendidikan, kendaraan, dan tombol analisis.
# ─────────────────────────────────────────────────────────────────────────────
def form_input():
    st.markdown("""
    <div class="section-header">
        <span class="icon">📝</span>
        <span>Formulir Data Pemohon</span>
    </div>
    """, unsafe_allow_html=True)

    st.caption("Semua dropdown default kosong tanpa pilihan kosong di dalam daftar. Yang diketik manual hanya nama, NIK, dan alamat.")

    def select_clean(container, label: str, field: str, key: str, options_override=None, forced_value=None, disabled=False):
        options = options_override if options_override is not None else PILIHAN[field]
        if forced_value is not None:
            st.session_state[key] = forced_value
            return container.selectbox(label, [forced_value], index=0, key=key, disabled=True)
        return container.selectbox(
            label,
            options,
            index=None,
            placeholder=f"Pilih {label.lower()}",
            key=key,
            disabled=disabled,
        )

    with st.container(border=True):
        # LABEL FORM: Identitas pemohon, yaitu nama, NIK, dan alamat.
        c1, c2, c3 = st.columns([2, 2, 3])
        nama = c1.text_input("Nama Lengkap Pemohon", key="form_nama", placeholder="Masukkan nama lengkap")
        nik = c2.text_input("NIK", key="form_nik", max_chars=16, placeholder="16 digit NIK")
        alamat = c3.text_input("Alamat Lengkap", key="form_alamat", placeholder="Alamat domisili lengkap")

        st.markdown("<hr style='margin: 8px 0; border-color: var(--border);'>", unsafe_allow_html=True)

        # LABEL FORM: Data pekerjaan dan informasi administrasi tambahan.
        c4, c5, c6 = st.columns(3)
        pekerjaan = select_clean(c4, "Pekerjaan", "pekerjaan", "form_pekerjaan")
        gaji = select_clean(c5, "Gaji", "gaji", "form_gaji")
        gaji_makan = select_clean(c6, "Gaji untuk Makan", "gaji untuk makan", "form_gaji_makan")

        st.markdown("<hr style='margin: 8px 0; border-color: var(--border);'>", unsafe_allow_html=True)

        # LABEL FORM: Komponen kondisi hunian bagian pertama.
        c7, c8, c9 = st.columns(3)
        tempat_tinggal = select_clean(c7, "Tempat Tinggal", "tempat tinggal", "form_tempat")
        atap = select_clean(c8, "Atap", "atap", "form_atap")
        dinding = select_clean(c9, "Dinding", "dinding", "form_dinding")

        # LABEL FORM: Komponen kondisi hunian bagian kedua.
        c10, c11, c12 = st.columns(3)
        dinding_keseluruhan = select_clean(c10, "Dinding Keseluruhan", "dinding keseluruhan", "form_dinding_all")
        lantai = select_clean(c11, "Lantai", "lantai", "form_lantai")
        konsumsi_listrik = select_clean(c12, "Konsumsi Listrik", "konsumsi listrik", "form_listrik")

        st.markdown("<hr style='margin: 8px 0; border-color: var(--border);'>", unsafe_allow_html=True)

        # LABEL FORM: Komponen kemampuan dasar dan pendidikan keluarga.
        c13, c14, c15 = st.columns(3)
        mampu_berobat = select_clean(c13, "Mampu Berobat", "mampu berobat", "form_berobat")
        pendidikan = select_clean(c14, "Pendidikan Tertinggi", "pendidikan tertinggi", "form_pendidikan")
        mampu_sekolah = select_clean(c15, "Mampu Menyekolahkan Anak", "mampu menyekolahkan anak", "form_mampu_sekolah")

        # LABEL FORM: Komponen beasiswa, frekuensi makan, dan kemampuan membeli makanan bergizi.
        c16, c17, c18 = st.columns(3)
        beasiswa = select_clean(c16, "Anggota Keluarga Penerima Beasiswa", "anggota keluarga penerima beasiswa", "form_beasiswa")
        frekuensi_makan = select_clean(c17, "Frekuensi Makan per Hari", "frekuensi makan per hari", "form_makan")
        mampu_makan_gizi = select_clean(c18, "Mampu Beli Makan yang Bergizi", "mampu beli makan yang bergizi", "form_gizi")

        st.markdown("<hr style='margin: 8px 0; border-color: var(--border);'>", unsafe_allow_html=True)

        # LABEL FORM: Kepemilikan kendaraan mobil dan motor.
        c19, c20 = st.columns(2)
        punya_mobil = select_clean(c19, "Punya Mobil", "punya mobil", "form_mobil")
        punya_motor = select_clean(c20, "Punya Motor", "punya motor", "form_motor")

        punya_kendaraan = (punya_mobil == "iya") or (punya_motor == "iya")

        # LABEL FORM: Kegunaan kendaraan dan jumlah kendaraan, otomatis disesuaikan jika tidak punya kendaraan.
        c21, c22 = st.columns(2)
        if punya_kendaraan:
            if st.session_state.get("form_kegunaan") == "tidak punya kenderaan":
                del st.session_state["form_kegunaan"]
            if st.session_state.get("form_jumlah") == "0 kendaraan":
                del st.session_state["form_jumlah"]

            valid_kegunaan = [k for k in PILIHAN["kegunaan kenderaan"] if k != "tidak punya kenderaan"]
            valid_jumlah = [j for j in PILIHAN["jumlah kenderaan"] if j != "0 kendaraan"]
            kegunaan_kendaraan = select_clean(c21, "Kegunaan Kenderaan", "kegunaan kenderaan", "form_kegunaan", options_override=valid_kegunaan)
            jumlah_kendaraan = select_clean(c22, "Jumlah Kenderaan", "jumlah kenderaan", "form_jumlah", options_override=valid_jumlah)
        else:
            kegunaan_kendaraan = select_clean(c21, "Kegunaan Kenderaan", "kegunaan kenderaan", "form_kegunaan", forced_value="tidak punya kenderaan")
            jumlah_kendaraan = select_clean(c22, "Jumlah Kenderaan", "jumlah kenderaan", "form_jumlah", forced_value="0 kendaraan")
            st.caption("Jika mobil/motor belum dipilih atau keduanya tidak, kegunaan dan jumlah kendaraan otomatis dianggap tidak punya kenderaan.")

        st.markdown("<hr style='margin: 8px 0; border-color: var(--border);'>", unsafe_allow_html=True)

        # LABEL FORM: Komponen kemampuan sandang dan bahan bakar memasak.
        c23, c24 = st.columns(2)
        baju = select_clean(c23, "Mampu Beli Baju 2x Setahun", "mampu beli baju 2x setahun", "form_baju")
        bahan_bakar = select_clean(c24, "Bahan Bakar Memasak Sehari Hari", "bahan bakar memasak sehari hari", "form_bahan")

    st.write("")

    # LABEL FORM: Tombol untuk mengosongkan form dan menjalankan analisis kelayakan.
    btn_col1, btn_col2, btn_col3 = st.columns([1, 1.2, 3])
    with btn_col1:
        if st.button("🗑️ Kosongkan", use_container_width=True, help="Reset semua field form"):
            reset_form()
            st.rerun()
    with btn_col2:
        submit = st.button("🔍 Analisis Kelayakan", type="primary", use_container_width=True)

    # LABEL FORM: Semua nilai input dikumpulkan ke dictionary inp sebelum divalidasi dan dihitung skornya.
    inp = {
        "nama": nama, "nik": nik, "alamat": alamat,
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

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: validate
# FUNGSI: Memvalidasi field wajib pada form input.
# FUNGSI: Mengembalikan daftar field yang belum diisi.
# ─────────────────────────────────────────────────────────────────────────────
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
    return missing

# ══════════════════════════════════════════════════════════════════════════════
# POPUP DETAIL (Modal-like expander)
# LABEL: Menampilkan detail hasil analisis dalam popup/dialog atau fallback container.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: render_detail_content
# FUNGSI: Menampilkan isi detail analisis berdasarkan analysis_id.
# FUNGSI: Dipakai di dialog/detail popup.
# ─────────────────────────────────────────────────────────────────────────────
def render_detail_content(aid: str, prefix: str):
    row = row_by_id(aid)
    if row is None:
        st.error("Data tidak ditemukan.")
        return

    st.markdown(f"### 📋 Detail Analisis — {row.get('nama', '-')}")
    st.caption(f"ID: `{aid}` • Dibuat: {row.get('created_at', '-')}")
    st.markdown("---")
    inp, X, detail, res = row_to_objects(row)
    full_detail(inp, X, detail, res, aid)

if hasattr(st, "dialog"):
    @st.dialog("Detail Analisis", width="large")
    def detail_dialog(aid: str, prefix: str):
        render_detail_content(aid, prefix)
        if st.button("Tutup", key=f"{prefix}_dialog_close_{aid}", use_container_width=True):
            st.session_state[f"{prefix}_selected"] = None
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: show_detail_popup
# FUNGSI: Menampilkan detail analisis sebagai popup jika Streamlit mendukung dialog.
# FUNGSI: Jika tidak, tampil inline dalam container.
# ─────────────────────────────────────────────────────────────────────────────
def show_detail_popup(aid: str, prefix: str):
    """Menampilkan detail sebagai popup/dialog. Fallback inline jika Streamlit lama."""
    if hasattr(st, "dialog"):
        detail_dialog(aid, prefix)
        return

    # Fallback untuk Streamlit lama.
    with st.container(border=True):
        col1, col2 = st.columns([6, 1])
        with col1:
            row = row_by_id(aid)
            st.markdown(f"### 📋 Detail Analisis — {row.get('nama', '-') if row is not None else aid}")
        with col2:
            if st.button("✕ Tutup", key=f"{prefix}_close_{aid}", use_container_width=True):
                st.session_state[f"{prefix}_selected"] = None
                st.rerun()
        render_detail_content(aid, prefix)

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS LIST WITH POPUP
# LABEL: Menampilkan daftar riwayat/detail analisis, termasuk tombol Detail, PDF, dan Hapus.
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: analysis_list
# FUNGSI: Menampilkan daftar riwayat analisis dalam bentuk kartu.
# FUNGSI: Mendukung pencarian, filter status, tombol Detail, PDF, dan Hapus.
# ─────────────────────────────────────────────────────────────────────────────
def analysis_list(df: pd.DataFrame, prefix: str, filters: bool = True):
    if df.empty:
        st.info("📭 Belum ada data riwayat analisis.")
        return

    w = df.copy()
    w["dt"] = pd.to_datetime(w["created_at"], errors="coerce")
    w = w.sort_values("dt", ascending=False)

    if filters:
        c1, c2 = st.columns([3, 1])
        q = c1.text_input("🔎 Cari nama atau NIK pemohon", key=f"{prefix}_q", placeholder="Ketik nama atau NIK...")
        status = c2.selectbox("Filter Hasil", ["Semua", "Layak", "Tidak Layak"], key=f"{prefix}_status")

        if q:
            w = w[
                w["nama"].astype(str).str.contains(q, case=False, na=False)
                | w["nik"].astype(str).str.contains(q, case=False, na=False)
            ]
        if status != "Semua":
            w = w[w["hasil_prediksi"].astype(str).str.lower() == status.lower()]

    if w.empty:
        st.warning("🔍 Data pemohon tidak ditemukan.")
        return

    st.markdown(f"<div style='margin-bottom: 12px; color: var(--muted); font-size: 0.9rem;'>Menampilkan {len(w)} hasil</div>", unsafe_allow_html=True)

    for _, row in w.iterrows():
        aid = str(row["analysis_id"])
        label = str(row["hasil_prediksi"])
        prob = float(row["prob_layak"]) if not pd.isna(row["prob_layak"]) else 0

        with st.container(border=True):
            col_info, col_status, col_action = st.columns([4, 2, 3])
            with col_info:
                st.markdown(f"**{row.get('nama', '-')}**")
                st.caption(f"NIK: {row.get('nik', '-')}  •  {row.get('created_at', '-')}  •  ID: `{aid}`")
            with col_status:
                if label == "Layak":
                    st.markdown("<span class='badge-layak'>✅ LAYAK</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span class='badge-tidak'>❌ TIDAK LAYAK</span>", unsafe_allow_html=True)
                st.caption(f"Prob. Layak: {prob:.2%}")
            with col_action:
                a, b, c = st.columns(3)
                with a:
                    if st.button("Detail", key=f"{prefix}_detail_{aid}", use_container_width=True):
                        st.session_state[f"{prefix}_selected"] = aid
                with b:
                    if label == "Layak":
                        inp, X, _, result = row_to_objects(row)
                        if REPORTLAB_AVAILABLE:
                            data = create_pdf(inp, X, result)
                            name = str(inp.get("nama", "pemohon")).strip().replace(" ", "_").lower() or "pemohon"
                            st.download_button(
                                "PDF",
                                data=data,
                                file_name=f"draft_sktm_{name}_{aid}.pdf",
                                mime="application/pdf",
                                key=f"{prefix}_pdf_{aid}",
                                on_click=update_pdf_status,
                                args=(aid,),
                                use_container_width=True,
                            )
                        else:
                            st.caption("Install reportlab")
                    else:
                        st.caption("PDF -")
                with c:
                    if st.button("Hapus", key=f"{prefix}_delete_{aid}", use_container_width=True):
                        delete_analysis(aid)
                        st.success("Data berhasil dihapus.")
                        st.rerun()

    selected = st.session_state.get(f"{prefix}_selected")
    if selected:
        show_detail_popup(selected, prefix)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: dashboard_importance_cards
# FUNGSI: HALAMAN DASHBOARD: Menampilkan kontribusi empat skor dalam kartu lingkaran persentase.
# FUNGSI: Sumber data berasal dari SHAP global atau feature importance fallback.
# ─────────────────────────────────────────────────────────────────────────────
def dashboard_importance_cards():
    """Dashboard visual: 4 skor ditampilkan sebagai kartu/gambar lingkaran persentase, bukan bar chart."""
    imp = importance_load().copy()
    if "importance_pct" not in imp.columns:
        nums = imp.select_dtypes(include=[np.number]).columns
        if len(nums):
            vals = pd.to_numeric(imp[nums[0]], errors="coerce").fillna(0)
            imp["importance_pct"] = vals / vals.sum() * 100 if vals.sum() else 0
        else:
            imp["importance_pct"] = 0

    # Pastikan semua skor muncul walaupun file SHAP belum ada.
    rows = []
    for sf in SCORE_FEATURES:
        hit = imp[imp["fitur"].astype(str) == sf] if "fitur" in imp.columns else pd.DataFrame()
        pct = safe_float(hit.iloc[0]["importance_pct"], 0) if not hit.empty else 0
        rows.append((sf, max(0, min(100, pct))))

    st.markdown("""
    <div class="section-header">
        <span class="icon">🎯</span>
        <span>Kontribusi 4 Skor terhadap Prediksi</span>
        <span class="line"></span>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)
    colors = {
        "skor_kondisi_hunian": "#3b82f6",
        "skor_kemampuan_dasar": "#f59e0b",
        "skor_aset_kendaraan": "#10b981",
        "skor_pendidikan_pekerjaan": "#8b5cf6",
    }
    icons = {
        "skor_kondisi_hunian": "🏠",
        "skor_kemampuan_dasar": "🍽️",
        "skor_aset_kendaraan": "🚗",
        "skor_pendidikan_pekerjaan": "🎓",
    }
    for col, (sf, pct) in zip(cols, rows):
        deg = pct * 3.6
        with col:
            st.markdown(f"""
            <div class="modern-card" style="text-align:center; min-height:260px;">
                <div style="width:132px;height:132px;border-radius:50%;margin:0 auto 12px auto;display:grid;place-items:center;
                    background:conic-gradient({colors[sf]} {deg:.1f}deg, rgba(148,163,184,.22) {deg:.1f}deg);">
                    <div style="width:94px;height:94px;border-radius:50%;display:grid;place-items:center;background:var(--card);border:1px solid var(--border);">
                        <div>
                            <div style="font-size:1.35rem;">{icons[sf]}</div>
                            <div style="font-size:1.25rem;font-weight:900;color:var(--text);">{pct:.1f}%</div>
                            <div style="font-size:.70rem;color:var(--muted);">kontribusi</div>
                        </div>
                    </div>
                </div>
                <div style="font-weight:900;font-size:.95rem;">{SCORE_TITLES[sf]}</div>
                <div style="color:var(--muted);font-size:.78rem;margin-top:6px;">{SCORE_DESCRIPTIONS[sf]}</div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: metric_explanation
# FUNGSI: Memberikan penjelasan singkat untuk metrik Accuracy, F1 Tidak Layak, dan ROC-AUC.
# ─────────────────────────────────────────────────────────────────────────────
def metric_explanation(metric: str, value: float) -> str:
    if metric == "Accuracy":
        if value >= 0.90:
            return "Sangat baik, karena lebih dari 90% prediksi benar secara keseluruhan."
        if value >= 0.85:
            return "Baik, karena melewati batas umum 85% untuk model klasifikasi penelitian."
        return "Cukup, tetapi masih perlu peningkatan."
    if metric == "F1 Tidak Layak":
        if value >= 0.85:
            return "Baik untuk kelas Tidak Layak karena keseimbangan precision dan recall sudah kuat."
        if value >= 0.80:
            return "Cukup baik, tetapi masih perlu catatan karena kelas Tidak Layak biasanya lebih sulit dikenali."
        return "Perlu ditingkatkan, terutama untuk menjaga deteksi kelas Tidak Layak."
    if metric == "ROC-AUC":
        if value >= 0.85:
            return "Baik, karena model mampu membedakan kelas Layak dan Tidak Layak dengan kuat."
        if value >= 0.80:
            return "Cukup baik, tetapi kemampuan pemisahan kelas masih bisa ditingkatkan."
        return "Perlu ditingkatkan karena pemisahan antar kelas belum kuat."
    return "-"

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: page_dashboard
# FUNGSI: HALAMAN DASHBOARD: Menampilkan ringkasan total analisis, jumlah Layak/Tidak Layak, threshold, kontribusi skor, dan metrik utama model.
# ─────────────────────────────────────────────────────────────────────────────
def page_dashboard():
    modern_header("Dashboard", "Ringkasan sistem rekomendasi kelayakan SKTM berbasis 4 skor komposit.")
    df = read_db()
    total = len(df)
    layak = int((df["hasil_prediksi"].astype(str).str.lower() == "layak").sum()) if not df.empty else 0
    tidak = int((df["hasil_prediksi"].astype(str).str.lower() == "tidak layak").sum()) if not df.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📊 Total Analisis", f"{total:,}")
    c2.metric("✅ Layak", f"{layak:,}")
    c3.metric("❌ Tidak Layak", f"{tidak:,}")
    c4.metric("⚖️ Threshold", f"{threshold():.2f}")

    st.markdown("<br>", unsafe_allow_html=True)
    dashboard_importance_cards()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div style='font-weight: 700; font-size: 1rem; margin-bottom: 12px;'>📈 Hasil Utama Model</div>", unsafe_allow_html=True)
    mm = metrics_load()
    c1, c2, c3 = st.columns(3)
    c1.metric("🎯 Accuracy", f"{mm['accuracy'] * 100:.1f}%")
    c2.metric("📈 F1 Tidak Layak", f"{mm['f1_tidak']:.2f}")
    c3.metric("📉 ROC-AUC", f"{mm['roc_auc']:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: page_analisis
# FUNGSI: HALAMAN ANALISIS PEMOHON: Menampilkan struktur skor, form input, proses scoring, prediksi CatBoost, penyimpanan hasil, dan detail hasil analisis.
# ─────────────────────────────────────────────────────────────────────────────
def page_analisis():
    modern_header("Analisis Pemohon", "Input data pemohon untuk mendapatkan rekomendasi kelayakan SKTM.")

    # Struktur Skor
    render_struktur_skor()
    st.markdown("<br>", unsafe_allow_html=True)

    submit, inp = form_input()

    # LABEL PROSES: Saat tombol Analisis diklik, data divalidasi, dihitung skornya, diprediksi, lalu disimpan.
    if submit:
        missing = validate(inp)
        if missing:
            st.warning(f"⚠️ Harap lengkapi field berikut: **{', '.join(missing)}**")
            return
        with st.spinner("🤖 Memproses analisis menggunakan CatBoost..."):
            # LABEL PROSES: Membentuk empat skor komposit dari input pemohon.
            X, detail = build_scores(inp)
            # LABEL PROSES: Mengirim empat skor komposit ke model CatBoost untuk menghasilkan prediksi.
            res = predict(X)
            # LABEL PROSES: Menyimpan hasil analisis ke database CSV.
            aid = save_analysis(inp, X, detail, res)
        st.session_state["last"] = {"aid": aid, "inp": inp, "X": X, "detail": detail, "res": res}
        st.success("✅ Analisis berhasil disimpan!")

    if "last" in st.session_state:
        x = st.session_state["last"]
        full_detail(x["inp"], x["X"], x["detail"], x["res"], x["aid"])

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: page_riwayat
# FUNGSI: HALAMAN RIWAYAT ANALISIS: Menampilkan riwayat analisis dengan pencarian dan filter.
# ─────────────────────────────────────────────────────────────────────────────
def page_riwayat():
    modern_header("Riwayat Analisis", "Cari dan tinjau hasil analisis pemohon sebelumnya.")
    analysis_list(read_db(), "riwayat", filters=True)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: page_detail
# FUNGSI: HALAMAN DETAIL DATABASE: Menampilkan seluruh data analisis yang tersimpan tanpa filter utama.
# ─────────────────────────────────────────────────────────────────────────────
def page_detail():
    modern_header("Detail Database", "Seluruh data analisis yang tersimpan dalam sistem.")
    analysis_list(read_db(), "detail", filters=False)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: page_ringkasan
# FUNGSI: HALAMAN RINGKASAN MODEL: Menampilkan struktur skor, metrik training/pengujian, dan penjelasan performa model.
# ─────────────────────────────────────────────────────────────────────────────
def page_ringkasan():
    modern_header("Ringkasan Model", "Struktur skor, hasil training/pengujian, dan penjelasan singkat performa model.")

    with st.container(border=True):
        st.markdown("""
        ### 🧠 Sistem Rekomendasi Kelayakan SKTM

        **Algoritma Utama:** CatBoostClassifier  
        **Input Model:** 4 skor komposit  
        **Target Klasifikasi:** Layak / Tidak Layak  
        **Sifat:** Pendukung keputusan (*Decision Support*). Hasil akhir tetap berada pada keputusan verifikator lapangan.
        """)

    st.markdown("<br>", unsafe_allow_html=True)
    render_struktur_skor()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="section-header">
        <span class="icon">📊</span>
        <span>Hasil Training dan Pengujian Model</span>
        <span class="line"></span>
    </div>
    """, unsafe_allow_html=True)

    mm = metrics_load()
    c1, c2, c3 = st.columns(3)
    c1.metric("🎯 Accuracy", f"{mm['accuracy'] * 100:.1f}%")
    c2.metric("📈 F1 Tidak Layak", f"{mm['f1_tidak']:.2f}")
    c3.metric("📉 ROC-AUC", f"{mm['roc_auc']:.2f}")

    metric_rows = [
        {"Metrik": "Accuracy", "Nilai": f"{mm['accuracy'] * 100:.2f}%", "Penjelasan": metric_explanation("Accuracy", mm["accuracy"])},
        {"Metrik": "F1 Tidak Layak", "Nilai": f"{mm['f1_tidak']:.4f}", "Penjelasan": metric_explanation("F1 Tidak Layak", mm["f1_tidak"])},
        {"Metrik": "ROC-AUC", "Nilai": f"{mm['roc_auc']:.4f}", "Penjelasan": metric_explanation("ROC-AUC", mm["roc_auc"])},
    ]
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    tambahan = []
    for label, key in [
        ("K-Fold Accuracy", "kfold_accuracy"),
        ("K-Fold F1 Tidak Layak", "kfold_f1_tidak"),
        ("K-Fold ROC-AUC", "kfold_roc_auc"),
        ("Multi-RS Accuracy", "multi_accuracy"),
        ("Multi-RS F1 Tidak Layak", "multi_f1_tidak"),
        ("Multi-RS ROC-AUC", "multi_roc_auc"),
    ]:
        val = mm.get(key)
        if val is not None and not pd.isna(val):
            tambahan.append({"Pengujian": label, "Nilai": f"{float(val):.4f}"})

    if tambahan:
        st.markdown("#### Ringkasan Tambahan Pengujian")
        st.dataframe(pd.DataFrame(tambahan), use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="section-header">
        <span class="icon">✅</span>
        <span>Kenapa Hasil Ini Bagus?</span>
        <span class="line"></span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="modern-card">
        <b>Accuracy</b> sebesar <b>{mm['accuracy'] * 100:.2f}%</b> menunjukkan bahwa mayoritas prediksi model sudah benar secara keseluruhan.<br><br>
        <b>ROC-AUC</b> sebesar <b>{mm['roc_auc']:.4f}</b> menunjukkan kemampuan model membedakan pemohon Layak dan Tidak Layak tergolong baik.<br><br>
        <b>F1 Tidak Layak</b> sebesar <b>{mm['f1_tidak']:.4f}</b> dipakai untuk melihat performa pada kelas Tidak Layak. Nilai ini penting karena kelas Tidak Layak biasanya lebih sulit dikenali.<br><br>
        Kesimpulannya, model cukup kuat digunakan sebagai <b>sistem rekomendasi pendukung keputusan</b>, tetapi keputusan akhir tetap perlu verifikasi petugas.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: sidebar
# FUNGSI: SIDEBAR: Membuat menu navigasi halaman dan tombol pengubah tema.
# FUNGSI: Mengembalikan nama halaman yang dipilih user.
# ─────────────────────────────────────────────────────────────────────────────
def sidebar() -> str:
    with st.sidebar:
        is_dark = st.session_state.theme == "dark"
        icon = "🌙" if is_dark else "☀️"
        label = "Dark Mode" if is_dark else "Light Mode"

        st.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <div style="font-size: 2.5rem; margin-bottom: 8px;">📋</div>
            <div style="font-size: 1.3rem; font-weight: 700; color: var(--text);">SKTM Cerdas</div>
            <div style="font-size: 0.8rem; color: var(--muted); margin-top: 4px;">CatBoost · 4 Skor Komposit</div>
        </div>
        """, unsafe_allow_html=True)

        # Theme toggle
        if st.button(f"{icon} {label}", use_container_width=True):
            toggle_theme()
            st.rerun()

        st.divider()

        # LABEL SIDEBAR: Daftar menu yang tampil pada sidebar dan dipakai untuk routing halaman.
        pages = {
            "📊 Dashboard": "Dashboard",
            "📝 Analisis Pemohon": "Analisis Pemohon", 
            "📚 Riwayat Analisis": "Riwayat Analisis",
            "🗄️ Detail Database": "Detail Database",
            "🧠 Ringkasan Model": "Ringkasan Model"
        }

        sel = st.radio("Navigasi Menu", list(pages.keys()), label_visibility="collapsed")
        return pages[sel]

# ─────────────────────────────────────────────────────────────────────────────
# LABEL FUNGSI: main
# FUNGSI: FUNGSI UTAMA APLIKASI: Inisialisasi database, membaca pilihan sidebar, lalu menjalankan halaman sesuai menu.
# FUNGSI: Inilah pusat routing aplikasi Streamlit.
# ─────────────────────────────────────────────────────────────────────────────
def main():
    init_db()
    page = sidebar()

    # LABEL ROUTING: Menentukan fungsi halaman yang dijalankan sesuai menu sidebar.
    if page == "Dashboard": page_dashboard()
    elif page == "Analisis Pemohon": page_analisis()
    elif page == "Riwayat Analisis": page_riwayat()
    elif page == "Detail Database": page_detail()
    elif page == "Ringkasan Model": page_ringkasan()

if __name__ == "__main__":
    main()
