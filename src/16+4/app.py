"""
app.py — Sistem Rekomendasi Kelayakan SKTM
==========================================

Revisi UI clean:
- Dashboard hanya card ringkas dan alur sistem.
- Sidebar hanya menu.
- Form input 21 variabel administrasi dengan pilihan awal kosong.
- Tidak menampilkan istilah teknis seperti skor komposit / SHAP importance ke user.
- Model tetap menerima fitur final sesuai training.
- Database SQLite menyimpan data pemohon dan riwayat analisis.
- Hasil LAYAK bisa dicetak menjadi PDF.
"""

import io
import json
import sqlite3
import datetime as dt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from html import escape

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier, Pool

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# PATH PROJECT
# ══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"
EXPORT_DIR = BASE_DIR / "exports"

for folder in [DATA_DIR, MODEL_DIR, DATABASE_DIR, EXPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DATA_PATHS = [
    DATA_DIR / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
    BASE_DIR / "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx",
]

MODEL_PATHS = [
    MODEL_DIR / "catboost_final.cbm",
    BASE_DIR / "catboost_final.cbm",
]

META_PATHS = [
    MODEL_DIR / "model_metadata.pkl",
    BASE_DIR / "model_metadata.pkl",
    BASE_DIR / "outputs" / "training" / "pipeline_meta.pkl",
]

DB_PATH = DATABASE_DIR / "sktm.db"


# ══════════════════════════════════════════════════════════════════════════════
# KONFIGURASI FITUR
# ══════════════════════════════════════════════════════════════════════════════

ADMIN_FEATURES_21 = [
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

MODEL_ORIGINAL_FEATURES_16 = [
    "pekerjaan",
    "tempat tinggal",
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
    "bahan bakar memasak sehari hari",
]

INTERNAL_SCORE_FEATURES = [
    "skor_kondisi_hunian",
    "skor_kemampuan_dasar",
    "skor_aset_kendaraan",
    "skor_pendidikan_pekerjaan",
]

MODEL_FEATURES_FALLBACK = MODEL_ORIGINAL_FEATURES_16 + INTERNAL_SCORE_FEATURES

CAT_FEATURES_FALLBACK = [
    "pekerjaan",
    "tempat tinggal",
    "dinding",
    "dinding keseluruhan",
    "lantai",
    "mampu berobat",
    "pendidikan tertinggi",
    "mampu menyekolahkan anak",
    "mampu beli makan yang bergizi",
    "punya mobil",
    "punya motor",
    "kegunaan kenderaan",
    "bahan bakar memasak sehari hari",
]

DB_COL_MAP = {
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

DB_TO_FEATURE_MAP = {v: k for k, v in DB_COL_MAP.items()}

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
}

NUMERIC_FIELDS = [
    "gaji",
    "konsumsi listrik",
    "frekuensi makan per hari",
    "jumlah kenderaan",
]

MODEL_PERFORMANCE = {
    "Accuracy": "95.00%",
    "F1-score Tidak Layak": "85.71%",
    "ROC-AUC": "87.56%",
}

DISPLAY_NAME_MAP = {
    "skor_kondisi_hunian": "Indikator Kondisi Hunian",
    "skor_kemampuan_dasar": "Indikator Kemampuan Dasar",
    "skor_aset_kendaraan": "Indikator Aset Kendaraan",
    "skor_pendidikan_pekerjaan": "Indikator Pendidikan dan Pekerjaan",
}

KONSUMSI_LISTRIK_OPTIONS = [450, 900, 1300, 2200]
FREKUENSI_MAKAN_OPTIONS = [2, 3]


# ══════════════════════════════════════════════════════════════════════════════
# UI SETUP
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Sistem Rekomendasi Kelayakan SKTM",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
html, body, [class*="css"], .stApp {
    font-family: "Segoe UI", sans-serif;
}
.stApp {
    background: #f5f7fb;
}
.block-container {
    padding-top: 1.5rem;
}
.metric-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 18px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 1px 8px rgba(15,23,42,0.05);
    min-height: 105px;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 850;
    color: #111827;
}
.metric-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    color: #6b7280;
    font-weight: 750;
    letter-spacing: 0.5px;
}
.status-layak {
    background: linear-gradient(135deg, #16a34a, #22c55e);
    color: white;
    padding: 26px;
    border-radius: 18px;
    text-align: center;
    font-size: 2.2rem;
    font-weight: 900;
}
.status-tidak {
    background: linear-gradient(135deg, #dc2626, #ef4444);
    color: white;
    padding: 26px;
    border-radius: 18px;
    text-align: center;
    font-size: 2.2rem;
    font-weight: 900;
}
.info-box {
    background: #eff6ff;
    border-left: 5px solid #2563eb;
    padding: 14px 16px;
    border-radius: 10px;
    color: #1e3a8a;
    font-size: 0.95rem;
}
.clean-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 1px 8px rgba(15,23,42,0.04);
}
</style>
""",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER
# ══════════════════════════════════════════════════════════════════════════════

def normalisasi_teks(x: Any):
    if pd.isna(x):
        return x
    return str(x).strip().lower()


def cari_file(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def blank_options(values: List[Any]) -> List[str]:
    clean = []
    for value in values:
        value = normalisasi_teks(value)
        if value and value not in ["nan", "none"] and value not in clean:
            clean.append(value)
    return clean


def get_select_index(options: List[Any], value: Any):
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    value_str = str(value)
    for i, opt in enumerate(options):
        if str(opt) == value_str:
            return i
    return None


def selectbox_empty(label: str, options: List[Any], default_value: Any = "", key: str = None):
    """
    Selectbox yang tampil kosong pada awal form, bukan menampilkan item kosong
    di dalam daftar pilihan.
    """
    index = get_select_index(options, default_value)
    return st.selectbox(
        label,
        options=options,
        index=index,
        placeholder=f"Pilih {label.lower()}",
        key=key,
    )


def parse_int_field(value: str, field_name: str) -> int:
    value = str(value).strip()
    if value == "":
        raise ValueError(f"{field_name} wajib diisi.")
    try:
        return int(float(value))
    except Exception as exc:
        raise ValueError(f"{field_name} harus berupa angka.") from exc


def format_rupiah(value: Any) -> str:
    try:
        return f"Rp {int(value):,}".replace(",", ".")
    except Exception:
        return "Rp 0"


def skor_nilai(value, mapping: Dict, default: float = 0.0) -> float:
    if pd.isna(value):
        return default
    if value in mapping:
        return mapping[value]
    return mapping.get(str(value).strip().lower(), default)


def normalisasi_skor(nilai: float, maksimum: float) -> float:
    return round((nilai / maksimum) * 100, 4) if maksimum > 0 else 0.0


def skor_listrik(value) -> float:
    try:
        v = float(value)
    except Exception:
        return 0.0
    if v <= 450:
        return 2.0
    if v <= 900:
        return 1.0
    return 0.0


def skor_jumlah_kenderaan(value) -> float:
    try:
        v = int(value)
    except Exception:
        return 0.0
    if v <= 0:
        return 2.0
    if v == 1:
        return 1.0
    return 0.0


def hitung_internal_scores(admin_input: Dict) -> Dict[str, float]:
    map_tempat_tinggal = {"menumpang": 3.0, "menyewa": 2.0, "milik sendiri": 0.0}
    map_dinding = {"kayu": 3.0, "tembok kualitas rendah": 2.0, "tembok kualitas baik": 0.0}
    map_dinding_keseluruhan = {"plester": 1.0, "beton": 0.0}
    map_lantai = {"semen": 2.0, "keramik": 0.0}
    map_bahan_bakar = {"kayu bakar": 2.0, "gas 3 kg": 1.0}
    map_tidak_iya = {"tidak": 2.0, "iya": 0.0}
    map_frekuensi_makan = {2: 2.0, 3: 0.0, "2": 2.0, "3": 0.0}
    map_punya_mobil = {"tidak": 2.0, "iya": 0.0}
    map_punya_motor = {"tidak": 1.0, "iya": 0.0}
    map_kegunaan_kenderaan = {"tidak punya kenderaan": 2.0, "untuk bekerja": 1.0, "untuk mobilitas": 0.0}
    map_pendidikan = {"sd": 3.0, "smp": 2.0, "sma": 1.0, "smk": 1.0, "d3": 0.0, "s1": 0.0}
    map_pekerjaan = {
        "pemulung": 3.0, "pekerja lepas": 3.0, "buruh": 2.0, "tukang": 2.0,
        "pengemudi": 2.0, "sektor agro": 2.0, "pekerja jasa": 1.0,
        "pedagang": 1.0, "keamanan": 1.0, "karyawan": 0.0, "mandor": 0.0,
    }

    raw_hunian = 0.0
    raw_hunian += skor_nilai(admin_input.get("tempat tinggal"), map_tempat_tinggal)
    raw_hunian += skor_nilai(admin_input.get("dinding"), map_dinding)
    raw_hunian += skor_nilai(admin_input.get("dinding keseluruhan"), map_dinding_keseluruhan)
    raw_hunian += skor_nilai(admin_input.get("lantai"), map_lantai)
    raw_hunian += skor_nilai(admin_input.get("bahan bakar memasak sehari hari"), map_bahan_bakar)

    raw_dasar = 0.0
    raw_dasar += skor_nilai(admin_input.get("mampu berobat"), map_tidak_iya)
    raw_dasar += skor_nilai(admin_input.get("mampu menyekolahkan anak"), map_tidak_iya)
    raw_dasar += skor_nilai(admin_input.get("mampu beli makan yang bergizi"), map_tidak_iya)
    raw_dasar += skor_nilai(admin_input.get("frekuensi makan per hari"), map_frekuensi_makan)
    raw_dasar += skor_listrik(admin_input.get("konsumsi listrik"))

    raw_kendaraan = 0.0
    raw_kendaraan += skor_nilai(admin_input.get("punya mobil"), map_punya_mobil)
    raw_kendaraan += skor_nilai(admin_input.get("punya motor"), map_punya_motor)
    raw_kendaraan += skor_jumlah_kenderaan(admin_input.get("jumlah kenderaan"))
    raw_kendaraan += skor_nilai(admin_input.get("kegunaan kenderaan"), map_kegunaan_kenderaan)

    raw_pendidikan = 0.0
    raw_pendidikan += skor_nilai(admin_input.get("pendidikan tertinggi"), map_pendidikan)
    raw_pendidikan += skor_nilai(admin_input.get("pekerjaan"), map_pekerjaan)

    return {
        "skor_kondisi_hunian": normalisasi_skor(raw_hunian, 11.0),
        "skor_kemampuan_dasar": normalisasi_skor(raw_dasar, 10.0),
        "skor_aset_kendaraan": normalisasi_skor(raw_kendaraan, 7.0),
        "skor_pendidikan_pekerjaan": normalisasi_skor(raw_pendidikan, 6.0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════════════════

def get_db_connection():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def table_columns(conn, table_name: str) -> List[str]:
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table_name})")
    return [row[1] for row in cur.fetchall()]


def ensure_column(conn, table_name: str, col_name: str, col_type: str):
    if col_name not in table_columns(conn, table_name):
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")


def init_database():
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS pemohon (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nama TEXT NOT NULL,
            nik TEXT,
            alamat TEXT,
            pekerjaan TEXT,
            gaji INTEGER,
            gaji_untuk_makan TEXT,
            tempat_tinggal TEXT,
            atap TEXT,
            dinding TEXT,
            dinding_keseluruhan TEXT,
            lantai TEXT,
            konsumsi_listrik INTEGER,
            mampu_berobat TEXT,
            pendidikan_tertinggi TEXT,
            mampu_menyekolahkan_anak TEXT,
            anggota_keluarga_penerima_beasiswa TEXT,
            frekuensi_makan_per_hari INTEGER,
            mampu_beli_makan_yang_bergizi TEXT,
            punya_mobil TEXT,
            punya_motor TEXT,
            kegunaan_kenderaan TEXT,
            jumlah_kenderaan INTEGER,
            mampu_beli_baju_2x_setahun TEXT,
            bahan_bakar_memasak_sehari_hari TEXT,
            created_at TEXT,
            updated_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS analisis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pemohon_id INTEGER NOT NULL,
            tanggal_analisis TEXT,
            input_lengkap_json TEXT,
            input_model_json TEXT,
            faktor_json TEXT,
            skor_kondisi_hunian REAL,
            skor_kemampuan_dasar REAL,
            skor_aset_kendaraan REAL,
            skor_pendidikan_pekerjaan REAL,
            hasil_prediksi TEXT,
            prob_layak REAL,
            prob_tidak_layak REAL,
            pdf_path TEXT,
            created_at TEXT,
            updated_at TEXT,
            FOREIGN KEY (pemohon_id) REFERENCES pemohon(id)
        )
    """)

    for col, typ in {
        "anggota_keluarga_penerima_beasiswa": "TEXT",
    }.items():
        ensure_column(conn, "pemohon", col, typ)

    for col, typ in {
        "faktor_json": "TEXT",
        "skor_kondisi_hunian": "REAL",
        "skor_kemampuan_dasar": "REAL",
        "skor_aset_kendaraan": "REAL",
        "skor_pendidikan_pekerjaan": "REAL",
        "pdf_path": "TEXT",
    }.items():
        ensure_column(conn, "analisis", col, typ)

    conn.commit()
    conn.close()


def insert_pemohon(identitas: Dict, admin_input: Dict) -> int:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = {
        "nama": identitas.get("nama", "").strip(),
        "nik": identitas.get("nik", "").strip(),
        "alamat": identitas.get("alamat", "").strip(),
        "created_at": now,
        "updated_at": now,
    }
    for fitur, db_col in DB_COL_MAP.items():
        row[db_col] = admin_input.get(fitur)

    cols = list(row.keys())
    sql = f"INSERT INTO pemohon ({', '.join(cols)}) VALUES ({', '.join(['?'] * len(cols))})"

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(sql, [row[c] for c in cols])
    conn.commit()
    pemohon_id = int(cur.lastrowid)
    conn.close()
    return pemohon_id


def update_pemohon(pemohon_id: int, identitas: Dict, admin_input: Dict):
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = {
        "nama": identitas.get("nama", "").strip(),
        "nik": identitas.get("nik", "").strip(),
        "alamat": identitas.get("alamat", "").strip(),
        "updated_at": now,
    }
    for fitur, db_col in DB_COL_MAP.items():
        row[db_col] = admin_input.get(fitur)

    set_sql = ", ".join([f"{c}=?" for c in row.keys()])
    values = list(row.values()) + [pemohon_id]

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(f"UPDATE pemohon SET {set_sql} WHERE id=?", values)
    conn.commit()
    conn.close()


def insert_analisis(
    pemohon_id: int,
    admin_input: Dict,
    model_input: Dict,
    scores: Dict,
    faktor_rows: List[Dict],
    hasil_prediksi: str,
    prob_layak: float,
    prob_tidak_layak: float,
) -> int:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO analisis (
            pemohon_id, tanggal_analisis, input_lengkap_json, input_model_json,
            faktor_json, skor_kondisi_hunian, skor_kemampuan_dasar,
            skor_aset_kendaraan, skor_pendidikan_pekerjaan,
            hasil_prediksi, prob_layak, prob_tidak_layak, pdf_path, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pemohon_id,
            now,
            json.dumps(admin_input, ensure_ascii=False),
            json.dumps(model_input, ensure_ascii=False),
            json.dumps(faktor_rows, ensure_ascii=False),
            float(scores["skor_kondisi_hunian"]),
            float(scores["skor_kemampuan_dasar"]),
            float(scores["skor_aset_kendaraan"]),
            float(scores["skor_pendidikan_pekerjaan"]),
            hasil_prediksi,
            float(prob_layak),
            float(prob_tidak_layak),
            None,
            now,
            now,
        ),
    )
    conn.commit()
    analisis_id = int(cur.lastrowid)
    conn.close()
    return analisis_id


def update_analisis_pdf_path(analisis_id: int, pdf_path: str):
    conn = get_db_connection()
    conn.execute(
        "UPDATE analisis SET pdf_path=?, updated_at=? WHERE id=?",
        (pdf_path, dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), analisis_id),
    )
    conn.commit()
    conn.close()


def get_pemohon_df() -> pd.DataFrame:
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT * FROM pemohon ORDER BY id DESC", conn)
    conn.close()
    return df


def get_pemohon_by_id(pemohon_id: int) -> Optional[Dict]:
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM pemohon WHERE id=?", (pemohon_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_riwayat_df() -> pd.DataFrame:
    conn = get_db_connection()
    df = pd.read_sql_query(
        """
        SELECT
            a.id AS analisis_id,
            p.id AS pemohon_id,
            p.nama,
            p.nik,
            p.alamat,
            p.pekerjaan,
            a.tanggal_analisis,
            a.hasil_prediksi,
            a.prob_layak,
            a.prob_tidak_layak,
            a.input_lengkap_json,
            a.input_model_json,
            a.faktor_json,
            a.pdf_path
        FROM analisis a
        JOIN pemohon p ON p.id = a.pemohon_id
        ORDER BY a.id DESC
        """,
        conn,
    )
    conn.close()
    return df


def delete_pemohon(pemohon_id: int):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM analisis WHERE pemohon_id=?", (pemohon_id,))
    cur.execute("DELETE FROM pemohon WHERE id=?", (pemohon_id,))
    conn.commit()
    conn.close()


def delete_analisis(analisis_id: int):
    conn = get_db_connection()
    conn.execute("DELETE FROM analisis WHERE id=?", (analisis_id,))
    conn.commit()
    conn.close()


init_database()


# ══════════════════════════════════════════════════════════════════════════════
# MODEL / DATA LOAD
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    path = cari_file(MODEL_PATHS)
    if path is None:
        return None, "File model catboost_final.cbm tidak ditemukan."

    try:
        model = CatBoostClassifier()
        model.load_model(str(path))
        return model, None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner="Memuat metadata...")
def load_metadata():
    path = cari_file(META_PATHS)
    if path is None:
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_data(show_spinner="Memuat pilihan form...")
def load_dataset():
    path = cari_file(DATA_PATHS)
    if path is None:
        return None
    try:
        df = pd.read_excel(path)
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].apply(normalisasi_teks)
        return df
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_dynamic_choices() -> Dict[str, List[str]]:
    df = load_dataset()
    choices = {k: blank_options(v) for k, v in PILIHAN_DEFAULT.items()}

    if df is not None:
        for col in ADMIN_FEATURES_21:
            if col in df.columns and df[col].dtype == "object":
                vals = sorted([normalisasi_teks(x) for x in df[col].dropna().unique().tolist()])
                vals = [v for v in vals if v not in ["", "nan", "none"]]
                if vals:
                    choices[col] = blank_options(vals)

    # Paksa pilihan ini lengkap tanpa item kosong di dropdown.
    choices["gaji untuk makan"] = ["iya", "tidak"]
    choices["anggota keluarga penerima beasiswa"] = ["iya", "tidak"]

    return choices


def get_model_feature_names(model) -> Optional[List[str]]:
    try:
        names = list(model.feature_names_)
        if names:
            return names
    except Exception:
        pass
    try:
        names = list(model.get_feature_names())
        if names:
            return names
    except Exception:
        pass
    return None


def get_model_features_and_cats(model=None) -> Tuple[List[str], List[str]]:
    feature_cols = None
    cat_features = None

    if model is not None:
        feature_cols = get_model_feature_names(model)

    meta = load_metadata()
    if feature_cols is None and isinstance(meta, dict):
        feature_cols = meta.get("feature_cols") or meta.get("feature_columns")
    if isinstance(meta, dict):
        cat_features = meta.get("cat_features")

    if not feature_cols:
        feature_cols = MODEL_FEATURES_FALLBACK

    feature_cols = list(feature_cols)

    if cat_features:
        cat_features = [c for c in list(cat_features) if c in feature_cols]
    else:
        cat_features = [c for c in CAT_FEATURES_FALLBACK if c in feature_cols]

    return feature_cols, cat_features


def build_model_input(admin_input: Dict, model=None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    feature_cols, _ = get_model_features_and_cats(model)
    scores = hitung_internal_scores(admin_input)

    all_features = dict(admin_input)
    all_features.update(scores)

    missing = [c for c in feature_cols if c not in all_features]
    if missing:
        raise RuntimeError(f"Input model kurang kolom: {missing}")

    df_model = pd.DataFrame([{c: all_features[c] for c in feature_cols}])[feature_cols]
    return df_model, scores


def calculate_top_factors(model, df_model: pd.DataFrame, hasil: str, top_n: int = 10) -> List[Dict]:
    """
    Menampilkan Top 10 faktor berdasarkan nilai pengaruh lokal model.
    Fitur internal tetap dihitung, tetapi namanya diganti menjadi bahasa user.
    """
    try:
        _, cat_features = get_model_features_and_cats(model)
        pool = Pool(df_model, cat_features=[c for c in cat_features if c in df_model.columns])
        shap_raw = np.asarray(model.get_feature_importance(pool, type="ShapValues"))

        if shap_raw.ndim == 2:
            values = shap_raw[0, :-1]
        elif shap_raw.ndim == 3:
            if shap_raw.shape[0] == 1:
                values = shap_raw[0, 1, :-1] if shap_raw.shape[1] > 1 else shap_raw[0, 0, :-1]
            else:
                values = shap_raw[1, 0, :-1] if shap_raw.shape[0] > 1 else shap_raw[0, 0, :-1]
        else:
            return []

        rows = []
        for feature, val in zip(df_model.columns, values):
            val = float(val)
            nilai_asli = df_model.iloc[0][feature]

            nama_tampil = DISPLAY_NAME_MAP.get(feature, feature)

            if feature in INTERNAL_SCORE_FEATURES:
                try:
                    nilai_tampil = f"{float(nilai_asli):.2f}"
                except Exception:
                    nilai_tampil = str(nilai_asli)
            else:
                nilai_tampil = str(nilai_asli)

            arah = "Mendorong LAYAK" if val > 0 else "Mendorong TIDAK LAYAK"

            if hasil == "LAYAK":
                peran = "Sejalan dengan hasil" if val > 0 else "Berlawanan dengan hasil"
            else:
                peran = "Sejalan dengan hasil" if val < 0 else "Berlawanan dengan hasil"

            rows.append({
                "Variabel": nama_tampil,
                "Nilai": nilai_tampil,
                "Arah Pengaruh": arah,
                "Peran": peran,
                "_abs": abs(val),
            })

        # Ambil top 10 berdasarkan besar pengaruh.
        # Nilai sangat kecil tetap bisa masuk jika termasuk 10 terbesar.
        rows = sorted(rows, key=lambda x: x["_abs"], reverse=True)[:top_n]
        for r in rows:
            r.pop("_abs", None)

        return rows
    except Exception:
        return []


def predict_model(model, admin_input: Dict):
    df_model, scores = build_model_input(admin_input, model=model)
    _, cat_features = get_model_features_and_cats(model)
    pool = Pool(df_model, cat_features=[c for c in cat_features if c in df_model.columns])

    pred_class = int(np.asarray(model.predict(pool)).reshape(-1)[0])
    prob = model.predict_proba(pool)[0]

    hasil = "LAYAK" if pred_class == 1 else "TIDAK LAYAK"
    prob_tidak = float(prob[0])
    prob_layak = float(prob[1])

    factors = calculate_top_factors(model, df_model, hasil, top_n=10)
    return hasil, prob_layak, prob_tidak, df_model, scores, factors


# ══════════════════════════════════════════════════════════════════════════════
# PDF
# ══════════════════════════════════════════════════════════════════════════════

def generate_pdf_sktm(result: Dict) -> bytes:
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("Library reportlab belum terpasang. Jalankan: pip install reportlab")

    identitas = result["identitas"]
    admin = result["admin_input"]
    tanggal = dt.datetime.now().strftime("%d-%m-%Y")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CenterBold", parent=styles["Normal"], alignment=TA_CENTER, fontSize=12, leading=14, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="TitleSKTM", parent=styles["Normal"], alignment=TA_CENTER, fontSize=14, leading=18, fontName="Helvetica-Bold", underline=True))
    styles.add(ParagraphStyle(name="BodyTextCustom", parent=styles["Normal"], alignment=TA_LEFT, fontSize=10.5, leading=16))

    elements = []
    elements.append(Paragraph("PEMERINTAH SETEMPAT", styles["CenterBold"]))
    elements.append(Paragraph("Kantor Kelurahan / Desa", styles["CenterBold"]))
    elements.append(Paragraph("Alamat Kantor", styles["CenterBold"]))
    elements.append(Spacer(1, 8))

    line = Table([[""]], colWidths=[17 * cm], rowHeights=[2])
    line.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.black)]))
    elements.append(line)
    elements.append(Spacer(1, 18))

    elements.append(Paragraph("SURAT KETERANGAN TIDAK MAMPU", styles["TitleSKTM"]))
    elements.append(Paragraph(f"Nomor: ........../SKTM/........../{dt.datetime.now().year}", styles["CenterBold"]))
    elements.append(Spacer(1, 18))

    elements.append(Paragraph("Yang bertanda tangan di bawah ini menerangkan bahwa:", styles["BodyTextCustom"]))
    elements.append(Spacer(1, 8))

    data_identitas = [
        ["Nama", ":", escape(identitas.get("nama", "-"))],
        ["NIK", ":", escape(identitas.get("nik", "-"))],
        ["Alamat", ":", escape(identitas.get("alamat", "-"))],
        ["Pekerjaan", ":", escape(str(admin.get("pekerjaan", "-")))],
        ["Tempat Tinggal", ":", escape(str(admin.get("tempat tinggal", "-")))],
    ]
    tbl = Table(data_identitas, colWidths=[5.2 * cm, 0.3 * cm, 10.5 * cm])
    tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(tbl)
    elements.append(Spacer(1, 14))

    elements.append(Paragraph(
        "Berdasarkan data administrasi dan hasil analisis sistem, pemohon tersebut "
        "direkomendasikan berstatus <b>LAYAK</b> untuk memperoleh Surat Keterangan Tidak Mampu.",
        styles["BodyTextCustom"],
    ))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(
        "Demikian surat keterangan ini dibuat agar dapat dipergunakan sebagaimana mestinya.",
        styles["BodyTextCustom"],
    ))

    elements.append(Spacer(1, 40))

    ttd = Table([
        ["", f"Medan, {tanggal}"],
        ["", "Pejabat Berwenang"],
        ["", ""],
        ["", ""],
        ["", "(................................)"],
    ], colWidths=[9 * cm, 7 * cm], rowHeights=[18, 18, 24, 24, 18])
    ttd.setStyle(TableStyle([
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("FONTNAME", (1, 4), (1, 4), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10.5),
    ]))
    elements.append(ttd)

    doc.build(elements)
    pdf = buffer.getvalue()
    buffer.close()
    return pdf


def save_pdf_to_exports(result: Dict) -> Optional[str]:
    if result.get("hasil") != "LAYAK" or not REPORTLAB_AVAILABLE:
        return None

    safe_name = str(result["identitas"].get("nama", "pemohon")).strip().replace(" ", "_")
    safe_name = "".join([c for c in safe_name if c.isalnum() or c in ["_", "-"]]) or "pemohon"
    pdf_path = EXPORT_DIR / f"SKTM_{result['analisis_id']}_{safe_name}.pdf"
    pdf_path.write_bytes(generate_pdf_sktm(result))
    return str(pdf_path)


# ══════════════════════════════════════════════════════════════════════════════
# FORM
# ══════════════════════════════════════════════════════════════════════════════

def build_admin_input_from_db_row(row: Dict) -> Dict:
    admin = {}
    for db_col, feature in DB_TO_FEATURE_MAP.items():
        admin[feature] = row.get(db_col, "")
    return admin


def render_form_input(
    prefix: str,
    default_identitas: Optional[Dict] = None,
    default_admin: Optional[Dict] = None,
    submit_label: str = "Analisis Kelayakan",
):
    choices = get_dynamic_choices()
    default_identitas = default_identitas or {}
    default_admin = default_admin or {}

    def text_default(field: str) -> str:
        value = default_admin.get(field, "")
        if value is None or pd.isna(value):
            return ""
        return str(value)

    def select_default(field: str) -> int:
        opts = choices[field]
        value = default_admin.get(field, "")
        return get_select_index(opts, value)

    with st.form(f"form_{prefix}", clear_on_submit=False):
        st.subheader("Formulir Data Pemohon")

        st.markdown("#### Identitas Pemohon")
        col_id1, col_id2 = st.columns(2)
        with col_id1:
            nama = st.text_input("Nama Pemohon", value=default_identitas.get("nama", ""), placeholder="Masukkan nama pemohon", key=f"{prefix}_nama")
            nik = st.text_input("NIK", value=default_identitas.get("nik", ""), placeholder="Masukkan NIK", key=f"{prefix}_nik")
        with col_id2:
            alamat = st.text_area("Alamat", value=default_identitas.get("alamat", ""), placeholder="Masukkan alamat lengkap", height=100, key=f"{prefix}_alamat")

        st.markdown("#### Data Pemohon")
        col1, col2 = st.columns(2)

        with col1:
            pekerjaan = selectbox_empty("Pekerjaan", choices["pekerjaan"], default_admin.get("pekerjaan", ""), key=f"{prefix}_pekerjaan")
            gaji = st.text_input("Gaji", value=text_default("gaji"), placeholder="Contoh: 1000000", key=f"{prefix}_gaji")
            gaji_untuk_makan = selectbox_empty("Gaji untuk makan", choices["gaji untuk makan"], default_admin.get("gaji untuk makan", ""), key=f"{prefix}_gaji_makan")
            tempat_tinggal = selectbox_empty("Tempat tinggal", choices["tempat tinggal"], default_admin.get("tempat tinggal", ""), key=f"{prefix}_tempat_tinggal")
            atap = selectbox_empty("Atap", choices["atap"], default_admin.get("atap", ""), key=f"{prefix}_atap")
            dinding = selectbox_empty("Dinding", choices["dinding"], default_admin.get("dinding", ""), key=f"{prefix}_dinding")
            dinding_keseluruhan = selectbox_empty("Dinding keseluruhan", choices["dinding keseluruhan"], default_admin.get("dinding keseluruhan", ""), key=f"{prefix}_dinding_keseluruhan")
            lantai = selectbox_empty("Lantai", choices["lantai"], default_admin.get("lantai", ""), key=f"{prefix}_lantai")
            konsumsi_listrik = selectbox_empty("Konsumsi listrik", KONSUMSI_LISTRIK_OPTIONS, default_admin.get("konsumsi listrik", ""), key=f"{prefix}_listrik")
            mampu_berobat = selectbox_empty("Mampu berobat", choices["mampu berobat"], default_admin.get("mampu berobat", ""), key=f"{prefix}_berobat")
            pendidikan_tertinggi = selectbox_empty("Pendidikan tertinggi", choices["pendidikan tertinggi"], default_admin.get("pendidikan tertinggi", ""), key=f"{prefix}_pendidikan")

        with col2:
            mampu_menyekolahkan_anak = selectbox_empty("Mampu menyekolahkan anak", choices["mampu menyekolahkan anak"], default_admin.get("mampu menyekolahkan anak", ""), key=f"{prefix}_sekolah")
            anggota_beasiswa = selectbox_empty("Anggota keluarga penerima beasiswa", choices["anggota keluarga penerima beasiswa"], default_admin.get("anggota keluarga penerima beasiswa", ""), key=f"{prefix}_beasiswa")
            frekuensi_makan = selectbox_empty("Frekuensi makan per hari", FREKUENSI_MAKAN_OPTIONS, default_admin.get("frekuensi makan per hari", ""), key=f"{prefix}_frekuensi_makan")
            mampu_beli_makan_bergizi = selectbox_empty("Mampu beli makan yang bergizi", choices["mampu beli makan yang bergizi"], default_admin.get("mampu beli makan yang bergizi", ""), key=f"{prefix}_makan_bergizi")
            punya_mobil = selectbox_empty("Punya mobil", choices["punya mobil"], default_admin.get("punya mobil", ""), key=f"{prefix}_mobil")
            punya_motor = selectbox_empty("Punya motor", choices["punya motor"], default_admin.get("punya motor", ""), key=f"{prefix}_motor")
            kegunaan_kenderaan = selectbox_empty("Kegunaan kenderaan", choices["kegunaan kenderaan"], default_admin.get("kegunaan kenderaan", ""), key=f"{prefix}_kegunaan")
            jumlah_kenderaan = st.text_input("Jumlah kenderaan", value=text_default("jumlah kenderaan"), placeholder="Contoh: 0", key=f"{prefix}_jumlah_kendaraan")
            mampu_beli_baju = selectbox_empty("Mampu beli baju 2x setahun", choices["mampu beli baju 2x setahun"], default_admin.get("mampu beli baju 2x setahun", ""), key=f"{prefix}_baju")
            bahan_bakar = selectbox_empty("Bahan bakar memasak sehari hari", choices["bahan bakar memasak sehari hari"], default_admin.get("bahan bakar memasak sehari hari", ""), key=f"{prefix}_bahan_bakar")

        submitted = st.form_submit_button(submit_label, type="primary", use_container_width=True)

    identitas = {
        "nama": str(nama).strip(),
        "nik": str(nik).strip(),
        "alamat": str(alamat).strip(),
    }

    raw_input = {
        "pekerjaan": pekerjaan,
        "gaji": gaji,
        "gaji untuk makan": gaji_untuk_makan,
        "tempat tinggal": tempat_tinggal,
        "atap": atap,
        "dinding": dinding,
        "dinding keseluruhan": dinding_keseluruhan,
        "lantai": lantai,
        "konsumsi listrik": konsumsi_listrik,
        "mampu berobat": mampu_berobat,
        "pendidikan tertinggi": pendidikan_tertinggi,
        "mampu menyekolahkan anak": mampu_menyekolahkan_anak,
        "anggota keluarga penerima beasiswa": anggota_beasiswa,
        "frekuensi makan per hari": frekuensi_makan,
        "mampu beli makan yang bergizi": mampu_beli_makan_bergizi,
        "punya mobil": punya_mobil,
        "punya motor": punya_motor,
        "kegunaan kenderaan": kegunaan_kenderaan,
        "jumlah kenderaan": jumlah_kenderaan,
        "mampu beli baju 2x setahun": mampu_beli_baju,
        "bahan bakar memasak sehari hari": bahan_bakar,
    }

    return submitted, identitas, raw_input


def validate_and_cast_admin_input(raw_input: Dict) -> Tuple[Optional[Dict], List[str]]:
    errors = []

    for field in ADMIN_FEATURES_21:
        value = raw_input.get(field, "")
        if value is None or str(value).strip() == "":
            errors.append(f"{field} wajib diisi.")

    if errors:
        return None, errors

    admin = dict(raw_input)

    for field in NUMERIC_FIELDS:
        try:
            admin[field] = parse_int_field(raw_input[field], field)
        except ValueError as e:
            errors.append(str(e))

    if admin.get("nik") and len(str(admin.get("nik"))) != 16:
        pass

    if errors:
        return None, errors

    for field, value in admin.items():
        if field not in NUMERIC_FIELDS:
            admin[field] = normalisasi_teks(value)

    return admin, []


# ══════════════════════════════════════════════════════════════════════════════
# PAGES
# ══════════════════════════════════════════════════════════════════════════════

def render_metric_card(col, value, label):
    with col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_dashboard():
    st.title("📋 Sistem Rekomendasi Kelayakan SKTM")
    st.caption("Dashboard ringkas sistem rekomendasi kelayakan SKTM.")

    df_pemohon = get_pemohon_df()
    df_riwayat = get_riwayat_df()

    total_pemohon = len(df_pemohon)
    total_analisis = len(df_riwayat)
    jumlah_layak = int((df_riwayat["hasil_prediksi"] == "LAYAK").sum()) if not df_riwayat.empty else 0
    jumlah_tidak = int((df_riwayat["hasil_prediksi"] == "TIDAK LAYAK").sum()) if not df_riwayat.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    render_metric_card(c1, total_pemohon, "Total Pemohon")
    render_metric_card(c2, total_analisis, "Total Analisis")
    render_metric_card(c3, jumlah_layak, "Layak")
    render_metric_card(c4, jumlah_tidak, "Tidak Layak")

    st.markdown("### Alur Sistem")
    st.markdown(
        """
        <div class="info-box">
        <b>1. Input Data Pemohon</b><br>
        Petugas mengisi identitas dan data administrasi pemohon.<br><br>
        <b>2. Analisis Kelayakan</b><br>
        Sistem memproses data dan menghasilkan rekomendasi LAYAK atau TIDAK LAYAK.<br><br>
        <b>3. Simpan Riwayat dan Cetak</b><br>
        Hasil analisis tersimpan pada database dan surat dapat dicetak jika pemohon dinyatakan layak.
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_analisis():
    st.title("🔍 Analisis Pemohon")

    submitted, identitas, raw_input = render_form_input(
        prefix="analisis",
        submit_label="Analisis Kelayakan",
    )

    if submitted:
        if not identitas["nama"]:
            st.error("Nama pemohon wajib diisi.")
            return

        admin_input, errors = validate_and_cast_admin_input(raw_input)
        if errors:
            for err in errors:
                st.error(err)
            return

        model, err = load_model()
        if model is None:
            st.error(err)
            return

        try:
            hasil, prob_layak, prob_tidak, df_model, internal_scores, factors = predict_model(model, admin_input)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
            return

        pemohon_id = insert_pemohon(identitas, admin_input)
        model_input_dict = df_model.iloc[0].to_dict()

        analisis_id = insert_analisis(
            pemohon_id=pemohon_id,
            admin_input=admin_input,
            model_input=model_input_dict,
            scores=internal_scores,
            faktor_rows=factors,
            hasil_prediksi=hasil,
            prob_layak=prob_layak,
            prob_tidak_layak=prob_tidak,
        )

        result = {
            "analisis_id": analisis_id,
            "pemohon_id": pemohon_id,
            "identitas": identitas,
            "admin_input": admin_input,
            "hasil": hasil,
            "prob_layak": prob_layak,
            "prob_tidak": prob_tidak,
            "factors": factors,
        }

        pdf_path = save_pdf_to_exports(result)
        if pdf_path:
            update_analisis_pdf_path(analisis_id, pdf_path)
            result["pdf_path"] = pdf_path

        st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        hasil = result["hasil"]

        st.markdown("---")
        st.subheader("Hasil Analisis Kelayakan")

        if hasil == "LAYAK":
            st.markdown('<div class="status-layak">✅ LAYAK</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-tidak">❌ TIDAK LAYAK</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Probabilitas Layak", f"{result['prob_layak'] * 100:.2f}%")
        with c2:
            st.metric("Probabilitas Tidak Layak", f"{result['prob_tidak'] * 100:.2f}%")

        st.markdown("### Top 10 Faktor yang Mempengaruhi Hasil Pendukung Hasil")
        if result.get("factors"):
            st.dataframe(
                pd.DataFrame(result["factors"])[["Variabel", "Nilai", "Arah Pengaruh", "Peran"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Faktor pendukung belum dapat ditampilkan.")

        st.success(f"Hasil analisis tersimpan. ID analisis: {result['analisis_id']}")

        if hasil == "LAYAK":
            try:
                pdf_bytes = generate_pdf_sktm(result)
                st.download_button(
                    label="📄 Cetak PDF",
                    data=pdf_bytes,
                    file_name=f"SKTM_{result['analisis_id']}_{result['identitas']['nama'].replace(' ', '_')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(str(e))


def page_data_pemohon():
    st.title("👥 Data Pemohon")

    df = get_pemohon_df()

    if df.empty:
        st.info("Belum ada data pemohon tersimpan.")
        return

    search = st.text_input("Cari nama / NIK / alamat")
    df_view = df.copy()

    if search:
        s = search.lower()
        df_view = df_view[
            df_view["nama"].astype(str).str.lower().str.contains(s)
            | df_view["nik"].astype(str).str.lower().str.contains(s)
            | df_view["alamat"].astype(str).str.lower().str.contains(s)
        ]

    st.dataframe(df_view, use_container_width=True, hide_index=True)

    if df_view.empty:
        return

    st.markdown("---")
    st.subheader("Edit / Hapus Data Pemohon")

    selected_id = st.selectbox("Pilih ID pemohon", df_view["id"].tolist())
    row = get_pemohon_by_id(int(selected_id))

    if not row:
        st.error("Data tidak ditemukan.")
        return

    tab_edit, tab_delete = st.tabs(["Edit Data", "Hapus Data"])

    with tab_edit:
        default_identitas = {
            "nama": row.get("nama", ""),
            "nik": row.get("nik", ""),
            "alamat": row.get("alamat", ""),
        }
        default_admin = build_admin_input_from_db_row(row)

        submitted, identitas, raw_input = render_form_input(
            prefix=f"edit_{selected_id}",
            default_identitas=default_identitas,
            default_admin=default_admin,
            submit_label="Simpan Perubahan",
        )

        if submitted:
            if not identitas["nama"]:
                st.error("Nama pemohon wajib diisi.")
                return

            admin_input, errors = validate_and_cast_admin_input(raw_input)
            if errors:
                for err in errors:
                    st.error(err)
                return

            update_pemohon(int(selected_id), identitas, admin_input)
            st.success("Data pemohon berhasil diperbarui.")
            st.rerun()

    with tab_delete:
        if st.button("🗑️ Hapus Pemohon dan Riwayatnya"):
            delete_pemohon(int(selected_id))
            st.success("Data pemohon berhasil dihapus.")
            st.rerun()


def page_riwayat():
    st.title("📜 Riwayat Analisis")

    df = get_riwayat_df()

    if df.empty:
        st.info("Belum ada riwayat analisis.")
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        search = st.text_input("Cari nama / NIK")
    with col2:
        status = st.selectbox("Filter status", ["Semua", "LAYAK", "TIDAK LAYAK"])

    df_view = df.copy()
    if search:
        s = search.lower()
        df_view = df_view[
            df_view["nama"].astype(str).str.lower().str.contains(s)
            | df_view["nik"].astype(str).str.lower().str.contains(s)
        ]

    if status != "Semua":
        df_view = df_view[df_view["hasil_prediksi"] == status]

    if df_view.empty:
        st.info("Tidak ada riwayat sesuai filter.")
        return

    show_cols = ["analisis_id", "tanggal_analisis", "nama", "nik", "hasil_prediksi", "prob_layak", "prob_tidak_layak"]
    st.dataframe(df_view[show_cols], use_container_width=True, hide_index=True)

    st.markdown("### Detail Analisis")
    selected_id = st.selectbox("Pilih ID analisis", df_view["analisis_id"].tolist())
    selected = df_view[df_view["analisis_id"] == selected_id].iloc[0].to_dict()

    c1, c2 = st.columns(2)
    with c1:
        st.write(f"**Nama:** {selected.get('nama')}")
        st.write(f"**NIK:** {selected.get('nik')}")
        st.write(f"**Alamat:** {selected.get('alamat')}")
    with c2:
        st.write(f"**Hasil:** {selected.get('hasil_prediksi')}")
        st.write(f"**Probabilitas Layak:** {float(selected.get('prob_layak', 0)) * 100:.2f}%")
        st.write(f"**Probabilitas Tidak Layak:** {float(selected.get('prob_tidak_layak', 0)) * 100:.2f}%")

    try:
        factors = json.loads(selected.get("faktor_json") or "[]")
    except Exception:
        factors = []

    if factors:
        st.markdown("### Top 10 Faktor yang Mempengaruhi Hasil")
        faktor_df = pd.DataFrame(factors)
        preferred_cols = [c for c in ["Variabel", "Nilai", "Arah Pengaruh", "Peran", "Keterangan"] if c in faktor_df.columns]
        st.dataframe(faktor_df[preferred_cols] if preferred_cols else faktor_df, use_container_width=True, hide_index=True)

    col_pdf, col_delete = st.columns([2, 1])
    with col_pdf:
        if selected.get("hasil_prediksi") == "LAYAK":
            try:
                admin_input = json.loads(selected.get("input_lengkap_json") or "{}")
                result = {
                    "analisis_id": selected.get("analisis_id"),
                    "identitas": {
                        "nama": selected.get("nama", ""),
                        "nik": selected.get("nik", ""),
                        "alamat": selected.get("alamat", ""),
                    },
                    "admin_input": admin_input,
                    "hasil": "LAYAK",
                }
                pdf_bytes = generate_pdf_sktm(result)
                st.download_button(
                    "📄 Cetak PDF",
                    data=pdf_bytes,
                    file_name=f"SKTM_{selected.get('analisis_id')}_{str(selected.get('nama')).replace(' ', '_')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(str(e))

    with col_delete:
        if st.button("🗑️ Hapus Analisis"):
            delete_analisis(int(selected_id))
            st.success("Riwayat berhasil dihapus.")
            st.rerun()


def page_ringkasan_model():
    st.title("🤖 Ringkasan Model")

    model, err = load_model()
    feature_cols, _ = get_model_features_and_cats(model)

    c1, c2, c3 = st.columns(3)
    render_metric_card(c1, "CatBoost", "Model")
    render_metric_card(c2, len(ADMIN_FEATURES_21), "Variabel")
    render_metric_card(c3, len(feature_cols), "Fitur Sistem")

    st.markdown("### Performa Model")
    perf_df = pd.DataFrame([MODEL_PERFORMANCE])
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.markdown("### Variabel Administrasi")
    admin_df = pd.DataFrame({
        "No": range(1, len(ADMIN_FEATURES_21) + 1),
        "Variabel": ADMIN_FEATURES_21,
    })
    st.dataframe(admin_df, use_container_width=True, hide_index=True)

    if model is None:
        st.error(err)
    else:
        st.success("Model berhasil dimuat.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.sidebar.title("📋 SKTM System")

    page = st.sidebar.radio(
        "Menu",
        [
            "Dashboard",
            "Analisis Pemohon",
            "Data Pemohon",
            "Riwayat Analisis",
            "Ringkasan Model",
        ],
    )

    if page == "Dashboard":
        page_dashboard()
    elif page == "Analisis Pemohon":
        page_analisis()
    elif page == "Data Pemohon":
        page_data_pemohon()
    elif page == "Riwayat Analisis":
        page_riwayat()
    elif page == "Ringkasan Model":
        page_ringkasan_model()


if __name__ == "__main__":
    main()
