"""
app.py — Sistem Rekomendasi Kelayakan SKTM
==========================================

Versi revisi:
- Form Streamlit tetap menampilkan 20 variabel administrasi.
- Model CatBoost tetap hanya menerima 16 fitur bersih sesuai training.
- 4 variabel non-model tetap disimpan ke database, tetapi tidak dipakai prediksi.
- Database SQLite dibuat otomatis di folder database/sktm.db.
- Riwayat analisis disimpan permanen, bukan hanya session_state.

Jalankan dari root project:
    streamlit run src/app.py

Struktur folder yang disarankan:
SKTM_CATBOOST_FINAL/
├── data/
│   └── DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx
├── database/
│   └── sktm.db
├── models/
│   ├── catboost_final.cbm
│   └── model_metadata.pkl
├── outputs/
└── src/
    └── app.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import sqlite3
import datetime
import warnings
from typing import Dict, List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — PATH PROJECT
# ══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Jika app.py diletakkan di src/, maka BASE_DIR adalah parent dari src.
# Jika app.py diletakkan di root, maka BASE_DIR adalah folder file ini.
if os.path.basename(SCRIPT_DIR).lower() == "src":
    BASE_DIR = os.path.dirname(SCRIPT_DIR)
else:
    BASE_DIR = SCRIPT_DIR

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATABASE_DIR = os.path.join(BASE_DIR, "database")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_PATH = os.path.join(DATA_DIR, "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx")
DATA_PATH_FALLBACK = os.path.join(BASE_DIR, "DATA_PEMOHON_SKTM_BENERAN_RILL_CLEANING.xlsx")

MODEL_PATH = os.path.join(MODEL_DIR, "catboost_final.cbm")
MODEL_PATH_FALLBACK = os.path.join(BASE_DIR, "catboost_final.cbm")

META_PATH = os.path.join(MODEL_DIR, "model_metadata.pkl")
META_PATH_FALLBACK = os.path.join(BASE_DIR, "model_metadata.pkl")

DB_PATH = os.path.join(DATABASE_DIR, "sktm.db")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — KONFIGURASI FITUR
# ══════════════════════════════════════════════════════════════════════════════

TARGET_COL = "status kelayakan"

# 16 fitur yang benar-benar digunakan oleh model CatBoost final.
# Urutan ini WAJIB sama dengan urutan saat training.
MODEL_FEATURES_16 = [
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

# 4 variabel administrasi yang tetap ditampilkan dan disimpan,
# tetapi TIDAK digunakan untuk prediksi model.
# Alasannya:
# - gaji, atap, mampu beli baju 2x setahun: dihapus karena leakage
# - gaji untuk makan: dihapus karena konstan / tidak informatif
NON_MODEL_FEATURES_4 = [
    "gaji",
    "gaji untuk makan",
    "atap",
    "mampu beli baju 2x setahun",
]

# Total 20 variabel administrasi yang diinput dan disimpan.
# 20 variabel ini TIDAK termasuk target status kelayakan.
ADMIN_FEATURES_20 = [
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
    "frekuensi makan per hari",
    "mampu beli makan yang bergizi",
    "punya mobil",
    "punya motor",
    "kegunaan kenderaan",
    "jumlah kenderaan",
    "mampu beli baju 2x setahun",
    "bahan bakar memasak sehari hari",
]

# Fitur kategorikal yang digunakan model.
CAT_FEATURES_16 = [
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

NUM_FEATURES_16 = [
    "konsumsi listrik",
    "frekuensi makan per hari",
    "jumlah kenderaan",
]

LABEL_MAP = {
    1: "LAYAK",
    0: "TIDAK LAYAK",
}

LABEL_COLOR = {
    "LAYAK": "#27ae60",
    "TIDAK LAYAK": "#e74c3c",
}

# Mapping nama fitur dataset dengan nama kolom database.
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
    "frekuensi makan per hari": "frekuensi_makan_per_hari",
    "mampu beli makan yang bergizi": "mampu_beli_makan_yang_bergizi",
    "punya mobil": "punya_mobil",
    "punya motor": "punya_motor",
    "kegunaan kenderaan": "kegunaan_kenderaan",
    "jumlah kenderaan": "jumlah_kenderaan",
    "mampu beli baju 2x setahun": "mampu_beli_baju_2x_setahun",
    "bahan bakar memasak sehari hari": "bahan_bakar_memasak_sehari_hari",
}

# Pilihan input. Sesuaikan dengan nilai yang ada di dataset training.
PILIHAN = {
    "pekerjaan": [
        "buruh", "karyawan", "keamanan", "mandor", "pedagang",
        "pekerja jasa", "pekerja lepas", "pemulung", "pengemudi",
        "sektor agro", "tukang",
    ],
    "gaji untuk makan": ["iya"],
    "tempat tinggal": ["menumpang", "menyewa", "milik sendiri"],
    "atap": ["seng kualitas rendah", "seng kualitas baik"],
    "dinding": ["kayu", "tembok kualitas rendah", "tembok kualitas baik"],
    "dinding keseluruhan": ["plester", "beton"],
    "lantai": ["semen", "keramik"],
    "mampu berobat": ["tidak", "iya"],
    "pendidikan tertinggi": ["sd", "smp", "sma", "smk", "d3", "s1"],
    "mampu menyekolahkan anak": ["tidak", "iya"],
    "mampu beli makan yang bergizi": ["tidak", "iya"],
    "punya mobil": ["tidak", "iya"],
    "punya motor": ["tidak", "iya"],
    "kegunaan kenderaan": ["tidak punya kenderaan", "untuk bekerja", "untuk mobilitas"],
    "mampu beli baju 2x setahun": ["tidak", "iya"],
    "bahan bakar memasak sehari hari": ["kayu bakar", "gas 3 kg"],
}


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — SETUP STREAMLIT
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
    background: #f4f7fb;
}
.main-card {
    background: white;
    border-radius: 14px;
    padding: 20px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 1px 8px rgba(0,0,0,0.04);
}
.metric-card {
    background: white;
    border-radius: 14px;
    padding: 18px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 1px 8px rgba(0,0,0,0.04);
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #111827;
}
.metric-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    color: #6b7280;
    font-weight: 700;
    letter-spacing: 0.5px;
}
.status-layak {
    background: linear-gradient(135deg, #27ae60, #2ecc71);
    color: white;
    padding: 26px;
    border-radius: 18px;
    text-align: center;
    font-size: 2.3rem;
    font-weight: 900;
}
.status-tidak {
    background: linear-gradient(135deg, #c0392b, #e74c3c);
    color: white;
    padding: 26px;
    border-radius: 18px;
    text-align: center;
    font-size: 2.3rem;
    font-weight: 900;
}
.small-muted {
    color: #6b7280;
    font-size: 0.86rem;
}
.warning-box {
    background: #fff7ed;
    border-left: 5px solid #f97316;
    padding: 14px 16px;
    border-radius: 10px;
    color: #7c2d12;
    font-size: 0.9rem;
}
.info-box {
    background: #eff6ff;
    border-left: 5px solid #2563eb;
    padding: 14px 16px;
    border-radius: 10px;
    color: #1e3a8a;
    font-size: 0.9rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — DATABASE SQLITE
# ══════════════════════════════════════════════════════════════════════════════

def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    conn = get_db_connection()
    cur = conn.cursor()

    # Tabel pemohon menyimpan identitas + 20 variabel administrasi.
    cur.execute(
        """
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
        """
    )

    # Tabel analisis menyimpan hasil prediksi dan SHAP.
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS analisis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pemohon_id INTEGER NOT NULL,
            tanggal_analisis TEXT,

            input_lengkap_json TEXT,
            input_model_json TEXT,

            hasil_prediksi TEXT,
            prob_layak REAL,
            prob_tidak_layak REAL,
            shap_json TEXT,

            created_at TEXT,
            updated_at TEXT,

            FOREIGN KEY (pemohon_id) REFERENCES pemohon(id)
        )
        """
    )

    conn.commit()
    conn.close()


def insert_pemohon(identitas: Dict, admin_input: Dict) -> int:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    row = {
        "nama": identitas.get("nama"),
        "nik": identitas.get("nik"),
        "alamat": identitas.get("alamat"),
        "created_at": now,
        "updated_at": now,
    }

    for fitur, db_col in DB_COL_MAP.items():
        row[db_col] = admin_input.get(fitur)

    cols = list(row.keys())
    placeholders = ", ".join(["?"] * len(cols))
    sql = f"INSERT INTO pemohon ({', '.join(cols)}) VALUES ({placeholders})"

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(sql, [row[c] for c in cols])
    conn.commit()
    pemohon_id = cur.lastrowid
    conn.close()

    return pemohon_id


def insert_analisis(
    pemohon_id: int,
    admin_input: Dict,
    model_input: Dict,
    hasil_prediksi: str,
    prob_layak: float,
    prob_tidak_layak: float,
    shap_json: Optional[List[Dict]] = None,
) -> int:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO analisis (
            pemohon_id,
            tanggal_analisis,
            input_lengkap_json,
            input_model_json,
            hasil_prediksi,
            prob_layak,
            prob_tidak_layak,
            shap_json,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pemohon_id,
            now,
            json.dumps(admin_input, ensure_ascii=False),
            json.dumps(model_input, ensure_ascii=False),
            hasil_prediksi,
            float(prob_layak),
            float(prob_tidak_layak),
            json.dumps(shap_json or [], ensure_ascii=False),
            now,
            now,
        ),
    )

    conn.commit()
    analisis_id = cur.lastrowid
    conn.close()

    return analisis_id


def get_pemohon_df() -> pd.DataFrame:
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT * FROM pemohon ORDER BY id DESC", conn)
    conn.close()
    return df


def get_riwayat_df() -> pd.DataFrame:
    conn = get_db_connection()
    query = """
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
        a.shap_json
    FROM analisis a
    JOIN pemohon p ON p.id = a.pemohon_id
    ORDER BY a.id DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def delete_pemohon(pemohon_id: int):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM analisis WHERE pemohon_id = ?", (pemohon_id,))
    cur.execute("DELETE FROM pemohon WHERE id = ?", (pemohon_id,))
    conn.commit()
    conn.close()


def delete_analisis(analisis_id: int):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM analisis WHERE id = ?", (analisis_id,))
    conn.commit()
    conn.close()


init_database()


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — LOAD MODEL, METADATA, DATASET
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Memuat model CatBoost...")
def load_model():
    path = MODEL_PATH if os.path.exists(MODEL_PATH) else MODEL_PATH_FALLBACK
    if not os.path.exists(path):
        return None, f"Model tidak ditemukan. Dicari di: {MODEL_PATH} atau {MODEL_PATH_FALLBACK}"

    try:
        model = CatBoostClassifier()
        model.load_model(path)
        return model, None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner="Memuat metadata model...")
def load_metadata():
    path = META_PATH if os.path.exists(META_PATH) else META_PATH_FALLBACK
    if not os.path.exists(path):
        return None

    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_data(show_spinner="Memuat dataset...")
def load_dataset():
    path = DATA_PATH if os.path.exists(DATA_PATH) else DATA_PATH_FALLBACK
    if not os.path.exists(path):
        return None

    try:
        return pd.read_excel(path)
    except Exception:
        return None


def get_model_features_and_cats() -> Tuple[List[str], List[str]]:
    """
    Ambil feature_cols dan cat_features dari metadata jika tersedia.
    Jika metadata gagal dibaca, gunakan fallback constant.
    """
    meta = load_metadata()
    if isinstance(meta, dict):
        feature_cols = meta.get("feature_cols") or meta.get("feature_columns") or MODEL_FEATURES_16
        cat_features = meta.get("cat_features") or CAT_FEATURES_16

        # Pastikan hanya 16 fitur model yang relevan.
        feature_cols = [c for c in feature_cols if c in MODEL_FEATURES_16]
        cat_features = [c for c in cat_features if c in feature_cols]

        if len(feature_cols) == 16:
            return feature_cols, cat_features

    return MODEL_FEATURES_16, CAT_FEATURES_16


@st.cache_data(show_spinner="Menghitung pilihan input dari dataset...")
def get_dynamic_choices():
    """
    Ambil pilihan unik dari dataset jika tersedia.
    Jika dataset tidak ada, gunakan PILIHAN default.
    """
    df = load_dataset()
    choices = {k: list(v) for k, v in PILIHAN.items()}

    if df is not None:
        for col in ADMIN_FEATURES_20:
            if col in df.columns and df[col].dtype == "object":
                vals = sorted([str(x) for x in df[col].dropna().unique().tolist()])
                if vals:
                    choices[col] = vals

    return choices


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — PREDIKSI DAN SHAP
# ══════════════════════════════════════════════════════════════════════════════

def build_model_input(admin_input: Dict) -> pd.DataFrame:
    feature_cols, _ = get_model_features_and_cats()
    data_model = {col: admin_input[col] for col in feature_cols}
    return pd.DataFrame([data_model])[feature_cols]


def predict_model(model, admin_input: Dict):
    feature_cols, cat_features = get_model_features_and_cats()
    df_model = build_model_input(admin_input)
    pool = Pool(df_model, cat_features=[c for c in cat_features if c in df_model.columns])

    pred_class = int(model.predict(pool)[0])
    prob = model.predict_proba(pool)[0]

    # Label: 1 = layak, 0 = tidak layak
    hasil = LABEL_MAP[pred_class]
    prob_tidak = float(prob[0])
    prob_layak = float(prob[1])

    return hasil, prob_layak, prob_tidak, df_model


def calculate_local_shap(model, df_model: pd.DataFrame, top_n: int = 5) -> List[Dict]:
    try:
        import shap

        _, cat_features = get_model_features_and_cats()
        pool = Pool(df_model, cat_features=[c for c in cat_features if c in df_model.columns])

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(pool)

        if isinstance(shap_values, list):
            values = shap_values[1][0]
        else:
            values = shap_values[0]

        rows = []
        for fitur, nilai_shap in zip(df_model.columns, values):
            rows.append({
                "fitur": fitur,
                "nilai_input": str(df_model.iloc[0][fitur]),
                "shap_value": float(nilai_shap),
                "arah": "mendorong LAYAK" if nilai_shap > 0 else "mendorong TIDAK LAYAK",
                "abs_shap": abs(float(nilai_shap)),
            })

        rows = sorted(rows, key=lambda x: x["abs_shap"], reverse=True)
        return rows[:top_n]

    except Exception:
        return []


def render_shap_bar(shap_rows: List[Dict]):
    if not shap_rows:
        st.info("SHAP belum dapat dihitung. Pastikan library `shap` sudah terinstal.")
        return

    df_shap = pd.DataFrame(shap_rows)
    df_plot = df_shap.sort_values("shap_value")

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#27ae60" if v > 0 else "#e74c3c" for v in df_plot["shap_value"]]
    ax.barh(df_plot["fitur"], df_plot["shap_value"], color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Nilai SHAP")
    ax.set_title("Top Kontribusi Fitur pada Prediksi Ini", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.dataframe(
        df_shap[["fitur", "nilai_input", "shap_value", "arah"]],
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — FORM INPUT 20 VARIABEL
# ══════════════════════════════════════════════════════════════════════════════

def render_form_input():
    choices = get_dynamic_choices()

    with st.form("form_analisis_pemohon", clear_on_submit=False):
        st.subheader("Formulir Data Pemohon")
        st.caption(
            "Form ini menyimpan 20 variabel administrasi. "
            "Saat prediksi, model hanya menggunakan 16 fitur bersih sesuai pipeline training."
        )

        st.markdown("#### Identitas Pemohon")
        c_id1, c_id2 = st.columns(2)
        with c_id1:
            nama = st.text_input("Nama Pemohon", placeholder="Masukkan nama pemohon")
            nik = st.text_input("NIK", placeholder="Masukkan NIK")
        with c_id2:
            alamat = st.text_area("Alamat", placeholder="Masukkan alamat lengkap", height=100)

        st.markdown("#### 20 Variabel Administrasi")
        col1, col2 = st.columns(2)

        with col1:
            pekerjaan = st.selectbox("Pekerjaan", choices["pekerjaan"])
            gaji = st.number_input("Gaji", min_value=0, value=1000000, step=100000)
            gaji_untuk_makan = st.selectbox("Gaji untuk makan", choices["gaji untuk makan"])
            tempat_tinggal = st.selectbox("Tempat tinggal", choices["tempat tinggal"])
            atap = st.selectbox("Atap", choices["atap"])
            dinding = st.selectbox("Dinding", choices["dinding"])
            dinding_keseluruhan = st.selectbox("Dinding keseluruhan", choices["dinding keseluruhan"])
            lantai = st.selectbox("Lantai", choices["lantai"])
            konsumsi_listrik = st.selectbox("Konsumsi listrik", [450, 900, 1300])
            mampu_berobat = st.selectbox("Mampu berobat", choices["mampu berobat"])

        with col2:
            pendidikan_tertinggi = st.selectbox("Pendidikan tertinggi", choices["pendidikan tertinggi"])
            mampu_menyekolahkan_anak = st.selectbox(
                "Mampu menyekolahkan anak",
                choices["mampu menyekolahkan anak"],
            )
            frekuensi_makan = st.selectbox("Frekuensi makan per hari", [2, 3])
            mampu_beli_makan_bergizi = st.selectbox(
                "Mampu beli makan yang bergizi",
                choices["mampu beli makan yang bergizi"],
            )
            punya_mobil = st.selectbox("Punya mobil", choices["punya mobil"])
            punya_motor = st.selectbox("Punya motor", choices["punya motor"])
            kegunaan_kenderaan = st.selectbox("Kegunaan kenderaan", choices["kegunaan kenderaan"])
            jumlah_kenderaan = st.selectbox("Jumlah kenderaan", [0, 1, 2])
            mampu_beli_baju = st.selectbox(
                "Mampu beli baju 2x setahun",
                choices["mampu beli baju 2x setahun"],
            )
            bahan_bakar = st.selectbox(
                "Bahan bakar memasak sehari hari",
                choices["bahan bakar memasak sehari hari"],
            )

        st.markdown(
            """
            <div class="warning-box">
            <b>Catatan:</b> Variabel <code>gaji</code>, <code>gaji untuk makan</code>,
            <code>atap</code>, dan <code>mampu beli baju 2x setahun</code>
            tetap disimpan ke database, tetapi tidak digunakan oleh model prediksi.
            </div>
            """,
            unsafe_allow_html=True,
        )

        submitted = st.form_submit_button("🔍 Analisis Kelayakan", type="primary", use_container_width=True)

    identitas = {
        "nama": nama.strip(),
        "nik": nik.strip(),
        "alamat": alamat.strip(),
    }

    admin_input = {
        "pekerjaan": pekerjaan,
        "gaji": int(gaji),
        "gaji untuk makan": gaji_untuk_makan,
        "tempat tinggal": tempat_tinggal,
        "atap": atap,
        "dinding": dinding,
        "dinding keseluruhan": dinding_keseluruhan,
        "lantai": lantai,
        "konsumsi listrik": int(konsumsi_listrik),
        "mampu berobat": mampu_berobat,
        "pendidikan tertinggi": pendidikan_tertinggi,
        "mampu menyekolahkan anak": mampu_menyekolahkan_anak,
        "frekuensi makan per hari": int(frekuensi_makan),
        "mampu beli makan yang bergizi": mampu_beli_makan_bergizi,
        "punya mobil": punya_mobil,
        "punya motor": punya_motor,
        "kegunaan kenderaan": kegunaan_kenderaan,
        "jumlah kenderaan": int(jumlah_kenderaan),
        "mampu beli baju 2x setahun": mampu_beli_baju,
        "bahan bakar memasak sehari hari": bahan_bakar,
    }

    return submitted, identitas, admin_input


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — HALAMAN STREAMLIT
# ══════════════════════════════════════════════════════════════════════════════

def page_dashboard():
    st.title("📋 Sistem Rekomendasi Kelayakan SKTM")
    st.caption("Dashboard ringkasan sistem, data pemohon, dan hasil analisis.")

    df_pemohon = get_pemohon_df()
    df_riwayat = get_riwayat_df()

    total_pemohon = len(df_pemohon)
    total_analisis = len(df_riwayat)
    jumlah_layak = int((df_riwayat["hasil_prediksi"] == "LAYAK").sum()) if not df_riwayat.empty else 0
    jumlah_tidak = int((df_riwayat["hasil_prediksi"] == "TIDAK LAYAK").sum()) if not df_riwayat.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, total_pemohon, "Total Pemohon"),
        (c2, total_analisis, "Total Analisis"),
        (c3, jumlah_layak, "Jumlah Layak"),
        (c4, jumlah_tidak, "Jumlah Tidak Layak"),
    ]

    for col, val, label in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Ringkasan Pipeline")
    c_left, c_right = st.columns([1, 1])

    with c_left:
        st.markdown(
            """
            <div class="info-box">
            <b>Data input aplikasi:</b> 20 variabel administrasi.<br>
            <b>Input model:</b> 16 fitur bersih.<br>
            <b>Variabel non-model:</b> gaji, gaji untuk makan, atap, mampu beli baju 2x setahun.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Fitur yang digunakan model")
        st.dataframe(
            pd.DataFrame({
                "No": range(1, len(MODEL_FEATURES_16) + 1),
                "Fitur Model": MODEL_FEATURES_16,
            }),
            use_container_width=True,
            hide_index=True,
        )

    with c_right:
        model, err = load_model()
        if model is None:
            st.error(err)
        else:
            st.success("Model CatBoost final berhasil dimuat.")
            try:
                fi = model.get_feature_importance()
                fn = model.feature_names_
                fi_df = pd.DataFrame({"fitur": fn, "importance": fi}).sort_values(
                    "importance", ascending=False
                ).head(10)

                fig, ax = plt.subplots(figsize=(6, 4))
                ax.barh(fi_df["fitur"][::-1], fi_df["importance"][::-1], edgecolor="white")
                ax.set_title("Top 10 Feature Importance")
                ax.set_xlabel("Importance")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            except Exception:
                st.info("Feature importance tidak dapat ditampilkan.")


def page_analisis():
    st.title("🔍 Analisis Pemohon")
    st.caption("Input 20 variabel administrasi, lalu sistem akan memprediksi menggunakan 16 fitur model.")

    submitted, identitas, admin_input = render_form_input()

    if submitted:
        if not identitas["nama"]:
            st.error("Nama pemohon wajib diisi.")
            return

        model, err = load_model()
        if model is None:
            st.error(err)
            return

        hasil, prob_layak, prob_tidak, df_model = predict_model(model, admin_input)
        shap_rows = calculate_local_shap(model, df_model, top_n=5)

        pemohon_id = insert_pemohon(identitas, admin_input)

        model_input_dict = df_model.iloc[0].to_dict()
        analisis_id = insert_analisis(
            pemohon_id=pemohon_id,
            admin_input=admin_input,
            model_input=model_input_dict,
            hasil_prediksi=hasil,
            prob_layak=prob_layak,
            prob_tidak_layak=prob_tidak,
            shap_json=shap_rows,
        )

        st.session_state["last_result"] = {
            "analisis_id": analisis_id,
            "pemohon_id": pemohon_id,
            "identitas": identitas,
            "admin_input": admin_input,
            "model_input": model_input_dict,
            "hasil": hasil,
            "prob_layak": prob_layak,
            "prob_tidak": prob_tidak,
            "shap_rows": shap_rows,
        }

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

        st.markdown("### Input yang masuk ke model")
        st.dataframe(
            pd.DataFrame([result["model_input"]]),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Lihat 4 variabel yang disimpan tetapi tidak digunakan model"):
            non_model_data = {
                k: result["admin_input"][k]
                for k in NON_MODEL_FEATURES_4
                if k in result["admin_input"]
            }
            st.dataframe(
                pd.DataFrame([non_model_data]),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### Interpretasi SHAP Lokal")
        render_shap_bar(result["shap_rows"])

        st.success(f"Hasil analisis tersimpan ke database. ID analisis: {result['analisis_id']}")


def page_data_pemohon():
    st.title("👥 Data Pemohon")
    st.caption("Data pemohon yang tersimpan di database SQLite.")

    df = get_pemohon_df()

    if df.empty:
        st.info("Belum ada data pemohon tersimpan.")
        return

    search = st.text_input("Cari nama / NIK")
    if search:
        search_lower = search.lower()
        df = df[
            df["nama"].astype(str).str.lower().str.contains(search_lower)
            | df["nik"].astype(str).str.lower().str.contains(search_lower)
        ]

    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Hapus Data Pemohon")
    selected_id = st.selectbox(
        "Pilih ID pemohon yang ingin dihapus",
        options=df["id"].tolist(),
    )

    if st.button("🗑️ Hapus Pemohon dan Riwayat Analisisnya", type="secondary"):
        delete_pemohon(int(selected_id))
        st.success("Data pemohon berhasil dihapus.")
        st.rerun()


def page_riwayat():
    st.title("📜 Riwayat Analisis")
    st.caption("Riwayat hasil analisis kelayakan yang sudah tersimpan permanen di database.")

    df = get_riwayat_df()

    if df.empty:
        st.info("Belum ada riwayat analisis.")
        return

    col_filter1, col_filter2 = st.columns([2, 1])
    with col_filter1:
        search = st.text_input("Cari nama / NIK")
    with col_filter2:
        filter_status = st.selectbox("Filter status", ["Semua", "LAYAK", "TIDAK LAYAK"])

    if search:
        search_lower = search.lower()
        df = df[
            df["nama"].astype(str).str.lower().str.contains(search_lower)
            | df["nik"].astype(str).str.lower().str.contains(search_lower)
        ]

    if filter_status != "Semua":
        df = df[df["hasil_prediksi"] == filter_status]

    show_cols = [
        "analisis_id",
        "tanggal_analisis",
        "nama",
        "nik",
        "hasil_prediksi",
        "prob_layak",
        "prob_tidak_layak",
    ]

    st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

    st.markdown("### Detail Analisis")
    selected_id = st.selectbox(
        "Pilih ID analisis",
        options=df["analisis_id"].tolist(),
    )

    selected = df[df["analisis_id"] == selected_id].iloc[0]
    st.write(f"**Nama:** {selected['nama']}")
    st.write(f"**NIK:** {selected['nik']}")
    st.write(f"**Hasil Prediksi:** {selected['hasil_prediksi']}")
    st.write(f"**Probabilitas Layak:** {selected['prob_layak'] * 100:.2f}%")
    st.write(f"**Probabilitas Tidak Layak:** {selected['prob_tidak_layak'] * 100:.2f}%")

    try:
        shap_rows = json.loads(selected["shap_json"] or "[]")
        if shap_rows:
            st.markdown("#### SHAP Lokal")
            st.dataframe(pd.DataFrame(shap_rows), use_container_width=True, hide_index=True)
    except Exception:
        pass

    cdel, cinfo = st.columns([1, 3])
    with cdel:
        if st.button("🗑️ Hapus Analisis Ini"):
            delete_analisis(int(selected_id))
            st.success("Riwayat analisis berhasil dihapus.")
            st.rerun()

    with cinfo:
        if selected["hasil_prediksi"] == "LAYAK":
            st.info("Pemohon berstatus LAYAK. Fitur cetak PDF dapat ditambahkan pada tahap berikutnya.")
        else:
            st.warning("Pemohon TIDAK LAYAK, sehingga draf SKTM tidak ditampilkan.")


def page_ringkasan_model():
    st.title("🤖 Ringkasan Model")
    st.caption("Informasi model, fitur yang digunakan, dan variabel administrasi yang tidak dipakai model.")

    model, err = load_model()
    feature_cols, cat_features = get_model_features_and_cats()

    c1, c2, c3, c4 = st.columns(4)
    metric_items = [
        (c1, "CatBoost", "Model"),
        (c2, len(ADMIN_FEATURES_20), "Variabel Administrasi"),
        (c3, len(feature_cols), "Fitur Model"),
        (c4, len(NON_MODEL_FEATURES_4), "Variabel Non-Model"),
    ]

    for col, val, label in metric_items:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### 20 Variabel yang Diinput dan Disimpan")
    admin_df = pd.DataFrame({
        "No": range(1, len(ADMIN_FEATURES_20) + 1),
        "Variabel": ADMIN_FEATURES_20,
        "Dipakai Model?": ["Ya" if f in feature_cols else "Tidak" for f in ADMIN_FEATURES_20],
        "Keterangan": [
            "Fitur model" if f in feature_cols else "Disimpan saja, tidak masuk prediksi"
            for f in ADMIN_FEATURES_20
        ],
    })
    st.dataframe(admin_df, use_container_width=True, hide_index=True)

    st.markdown("### 16 Fitur Input Model")
    model_df = pd.DataFrame({
        "No": range(1, len(feature_cols) + 1),
        "Fitur": feature_cols,
        "Tipe": ["Kategorikal" if f in cat_features else "Numerik" for f in feature_cols],
    })
    st.dataframe(model_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="warning-box">
        <b>Kesimpulan:</b> 4 variabel non-model tetap disimpan sebagai data administrasi,
        tetapi kontribusinya terhadap prediksi model adalah nol karena tidak digunakan
        pada file model final <code>catboost_final.cbm</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None:
        st.error(err)
    else:
        try:
            fi = model.get_feature_importance()
            fn = model.feature_names_
            fi_df = pd.DataFrame({"fitur": fn, "importance": fi}).sort_values(
                "importance", ascending=False
            )

            st.markdown("### Feature Importance")
            st.dataframe(fi_df, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(8, 5))
            top = fi_df.head(10).sort_values("importance")
            ax.barh(top["fitur"], top["importance"], edgecolor="white")
            ax.set_xlabel("Importance")
            ax.set_title("Top 10 Fitur Terpenting")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception:
            st.info("Feature importance tidak tersedia.")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.sidebar.title("📋 SKTM System")
    st.sidebar.caption("Rekomendasi Kelayakan SKTM")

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

    st.sidebar.markdown("---")
    st.sidebar.info(
        "Form menyimpan 20 variabel administrasi. "
        "Prediksi hanya memakai 16 fitur bersih yang sesuai model."
    )
    st.sidebar.caption(f"Database: `{DB_PATH}`")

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
