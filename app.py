from __future__ import annotations

import io
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & PATH PORTABEL (AMAN UNTUK LOKAL & STREAMLIT CLOUD)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_pipeline.joblib"
DATA_PATH = BASE_DIR / "data" / "data.csv"
ENROLLED_RANKING_PATH = BASE_DIR / "outputs" / "enrolled_risk_ranking.csv"
DASHBOARD_DATA_PATH = BASE_DIR / "data" / "dashboard_students.csv"

# 36 fitur kanonik dari notebook.ipynb (wajib sama jumlah, nama, & urutan)
EXPECTED_MODEL_FEATURES = [
    "Marital_status",
    "Application_mode",
    "Application_order",
    "Course",
    "Daytime_evening_attendance",
    "Previous_qualification",
    "Previous_qualification_grade",
    "Nacionality",
    "Mothers_qualification",
    "Fathers_qualification",
    "Mothers_occupation",
    "Fathers_occupation",
    "Admission_grade",
    "Displaced",
    "Educational_special_needs",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Gender",
    "Scholarship_holder",
    "Age_at_enrollment",
    "International",
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
    "Curricular_units_2nd_sem_credited",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "Curricular_units_2nd_sem_without_evaluations",
    "Unemployment_rate",
    "Inflation_rate",
    "GDP",
]

st.set_page_config(
    page_title="Early Warning Student Dropout | Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-box {
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(46, 139, 125, 0.12), rgba(30, 58, 138, 0.08));
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        opacity: 0.86;
        margin: 0;
    }
    .risk-card {
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        border-left: 6px solid;
        background-color: rgba(128, 128, 128, 0.07);
        margin-bottom: 0.9rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #ffffff;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# KAMUS LABEL MANUSIAWI (BERDASARKAN data/DATASET_README.md)
# ==============================================================================
COURSE_OPTIONS = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening Attendance)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (Evening Attendance)",
}

MARITAL_OPTIONS = {
    1: "Belum Menikah (Single)",
    2: "Menikah (Married)",
    3: "Duda/Janda (Widower)",
    4: "Cerai (Divorced)",
    5: "Facto Union",
    6: "Berpisah Secara Hukum",
}

APPLICATION_MODE_OPTIONS = {
    1: "1st Phase - General Contingent",
    2: "Ordinance No. 612/93",
    5: "1st Phase - Special (Azores Island)",
    7: "Holders of Other Higher Courses",
    10: "Ordinance No. 854-B/99",
    15: "International Student (Bachelor)",
    16: "1st Phase - Special (Madeira Island)",
    17: "2nd Phase - General Contingent",
    18: "3rd Phase - General Contingent",
    26: "Ordinance No. 533-A/99, item b2",
    27: "Ordinance No. 533-A/99, item b3",
    39: "Usia > 23 Tahun",
    42: "Transfer",
    43: "Change of Course",
    44: "Technological Specialization Diploma",
    51: "Change of Institution/Course",
    53: "Short Cycle Diploma Holders",
    57: "Change of Institution/Course (Intl)",
}

PREV_QUAL_OPTIONS = {
    1: "Secondary Education",
    2: "Higher Education - Bachelor's",
    3: "Higher Education - Degree",
    4: "Higher Education - Master's",
    5: "Higher Education - Doctorate",
    6: "Frequency of Higher Education",
    9: "12th Year - Not Completed",
    10: "11th Year - Not Completed",
    12: "Other - 11th Year",
    14: "10th Year of Schooling",
    15: "10th Year - Not Completed",
    19: "Basic Education 3rd Cycle (9th-11th)",
    38: "Basic Education 2nd Cycle (6th-8th)",
    39: "Technological Specialization Course",
    40: "Higher Education - Degree (1st Cycle)",
    42: "Professional Higher Technical Course",
    43: "Higher Education - Master (2nd Cycle)",
}

NATIONALITY_OPTIONS = {
    1: "Portuguese",
    2: "German",
    6: "Spanish",
    11: "Italian",
    13: "Dutch",
    14: "English",
    17: "Lithuanian",
    21: "Angolan",
    22: "Cape Verdean",
    24: "Guinean",
    25: "Mozambican",
    26: "Santomean",
    32: "Turkish",
    41: "Brazilian",
    62: "Romanian",
    100: "Moldova",
    101: "Mexican",
    103: "Ukrainian",
    105: "Russian",
    108: "Cuban",
    109: "Colombian",
}

PARENT_QUAL_OPTIONS = {
    1: "Secondary Education (12th Year)",
    2: "Higher Education - Bachelor's",
    3: "Higher Education - Degree",
    4: "Higher Education - Master's",
    5: "Higher Education - Doctorate",
    6: "Frequency of Higher Education",
    9: "12th Year - Not Completed",
    10: "11th Year - Not Completed",
    11: "7th Year (Old)",
    12: "Other - 11th Year",
    13: "2nd Year Complementary HS",
    14: "10th Year of Schooling",
    18: "General Commerce Course",
    19: "Basic Education 3rd Cycle (9th-11th)",
    20: "Complementary High School",
    22: "Technical-Professional Course",
    25: "Complementary HS - Not Concluded",
    26: "7th Year of Schooling",
    27: "2nd Cycle General HS",
    29: "9th Year - Not Completed",
    30: "8th Year of Schooling",
    31: "General Course Admin & Commerce",
    33: "Supplementary Accounting & Admin",
    34: "Unknown",
    35: "Can't Read or Write",
    36: "Can Read Without 4th Year",
    37: "Basic Education 1st Cycle (4th/5th)",
    38: "Basic Education 2nd Cycle (6th-8th)",
    39: "Technological Specialization",
    40: "Higher Education - Degree (1st Cycle)",
    41: "Specialized Higher Studies",
    42: "Professional Higher Technical",
    43: "Higher Education - Master (2nd Cycle)",
    44: "Higher Education - Doctorate (3rd Cycle)",
}

MOTHER_QUAL_CODES = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 14, 18, 19, 22, 26, 27, 29, 30, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44]
FATHER_QUAL_CODES = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 18, 19, 20, 22, 25, 26, 27, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44]

OCCUPATION_GROUP_LABEL = {
    0: "Student",
    1: "Legislative/Executive/Managers",
    2: "Intellectual & Scientific Specialists",
    3: "Intermediate Technicians",
    4: "Administrative Staff",
    5: "Personal Services & Sellers",
    6: "Farmers & Skilled Agriculture",
    7: "Industry, Construction & Crafts",
    8: "Machine Operators & Assembly",
    9: "Unskilled Workers",
    10: "Armed Forces Professions",
    90: "Other Situation",
    99: "(Blank / Unknown)",
}

MOTHER_OCC_CODES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 122, 123, 125, 131, 132, 134, 141, 143, 144, 151, 152, 153, 171, 173, 175, 191, 192, 193, 194]
FATHER_OCC_CODES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 101, 102, 103, 112, 114, 121, 122, 123, 124, 131, 132, 134, 135, 141, 143, 144, 151, 152, 153, 154, 161, 163, 171, 172, 174, 175, 181, 182, 183, 192, 193, 194, 195]


def format_occupation(code: int) -> str:
    if code in OCCUPATION_GROUP_LABEL:
        return OCCUPATION_GROUP_LABEL[code]
    prefix = int(str(code)[:1])
    group = OCCUPATION_GROUP_LABEL.get(prefix, "Specialized Occupation")
    return f"{group} (sub-kode {code})"


PRESET_HIGH_RISK = {
    "Marital_status": 1,
    "Application_mode": 18,
    "Application_order": 2,
    "Course": 9147,
    "Daytime_evening_attendance": 1,
    "Previous_qualification": 1,
    "Previous_qualification_grade": 132.0,
    "Nacionality": 1,
    "Mothers_qualification": 3,
    "Fathers_qualification": 3,
    "Mothers_occupation": 5,
    "Fathers_occupation": 7,
    "Admission_grade": 119.1,
    "Displaced": 1,
    "Educational_special_needs": 0,
    "Debtor": 1,
    "Tuition_fees_up_to_date": 0,
    "Gender": 0,
    "Scholarship_holder": 0,
    "Age_at_enrollment": 20,
    "International": 0,
    "Curricular_units_1st_sem_credited": 0,
    "Curricular_units_1st_sem_enrolled": 5,
    "Curricular_units_1st_sem_evaluations": 9,
    "Curricular_units_1st_sem_approved": 3,
    "Curricular_units_1st_sem_grade": 10.0,
    "Curricular_units_1st_sem_without_evaluations": 0,
    "Curricular_units_2nd_sem_credited": 0,
    "Curricular_units_2nd_sem_enrolled": 5,
    "Curricular_units_2nd_sem_evaluations": 9,
    "Curricular_units_2nd_sem_approved": 3,
    "Curricular_units_2nd_sem_grade": 10.57,
    "Curricular_units_2nd_sem_without_evaluations": 0,
    "Unemployment_rate": 10.8,
    "Inflation_rate": 1.4,
    "GDP": 1.74,
}

PRESET_LOW_RISK = {
    "Marital_status": 1,
    "Application_mode": 1,
    "Application_order": 3,
    "Course": 9238,
    "Daytime_evening_attendance": 1,
    "Previous_qualification": 1,
    "Previous_qualification_grade": 137.0,
    "Nacionality": 62,
    "Mothers_qualification": 1,
    "Fathers_qualification": 1,
    "Mothers_occupation": 9,
    "Fathers_occupation": 9,
    "Admission_grade": 129.3,
    "Displaced": 0,
    "Educational_special_needs": 0,
    "Debtor": 0,
    "Tuition_fees_up_to_date": 1,
    "Gender": 0,
    "Scholarship_holder": 1,
    "Age_at_enrollment": 21,
    "International": 1,
    "Curricular_units_1st_sem_credited": 0,
    "Curricular_units_1st_sem_enrolled": 6,
    "Curricular_units_1st_sem_evaluations": 8,
    "Curricular_units_1st_sem_approved": 6,
    "Curricular_units_1st_sem_grade": 13.88,
    "Curricular_units_1st_sem_without_evaluations": 0,
    "Curricular_units_2nd_sem_credited": 0,
    "Curricular_units_2nd_sem_enrolled": 6,
    "Curricular_units_2nd_sem_evaluations": 7,
    "Curricular_units_2nd_sem_approved": 6,
    "Curricular_units_2nd_sem_grade": 14.14,
    "Curricular_units_2nd_sem_without_evaluations": 0,
    "Unemployment_rate": 16.2,
    "Inflation_rate": 0.3,
    "GDP": -0.92,
}

RISK_META = {
    "Rendah": {"color": "#2E8B7D", "label": "Risiko Rendah", "desc": "Pemantauan akademik rutin tiap akhir semester."},
    "Sedang": {
        "color": "#D9921E",
        "label": "Risiko Sedang",
        "desc": "Evaluasi akademik berkala, pengingat pembayaran, dan tawarkan sesi konseling.",
    },
    "Tinggi": {
        "color": "#D94A4A",
        "label": "Risiko Tinggi",
        "desc": "Prioritas intervensi dini: bimbingan intensif, skema cicilan UKT, atau evaluasi beasiswa.",
    },
}

FLOAT_COLS = {
    "Previous_qualification_grade",
    "Admission_grade",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_2nd_sem_grade",
    "Unemployment_rate",
    "Inflation_rate",
    "GDP",
}


# ==============================================================================
# UTILITAS & PEMUATAN MODEL/DATA (CACHED)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model dropout_pipeline.joblib...")
def load_pipeline_bundle(path_str: str) -> dict:
    return joblib.load(Path(path_str))


@st.cache_data(show_spinner=False)
def load_enrolled_examples(ranking_path_str: str, data_path_str: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    r_path, d_path = Path(ranking_path_str), Path(data_path_str)
    if not r_path.exists() or not d_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    ranking_df = pd.read_csv(r_path)
    raw_df = pd.read_csv(d_path, sep=";")
    return ranking_df, raw_df


@st.cache_data(show_spinner=False)
def load_dashboard_data(path_str: str) -> pd.DataFrame:
    d_path = Path(path_str)
    if not d_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(d_path)
    except Exception:
        return pd.DataFrame()


def classify_risk(prob: float, low_max: float, med_max: float) -> str:
    if prob < low_max:
        return "Rendah"
    if prob < med_max:
        return "Sedang"
    return "Tinggi"


def cast_feature_value(col: str, value) -> int | float:
    return float(value) if col in FLOAT_COLS else int(round(float(value)))


def apply_preset_to_state(values: dict, feature_names: list[str], defaults: dict) -> None:
    for col in feature_names:
        raw_val = values.get(col, defaults[col])
        st.session_state[f"inp_{col}"] = cast_feature_value(col, raw_val)
    st.session_state["last_prediction"] = None


def ensure_state_initialized(feature_names: list[str], defaults: dict) -> None:
    for col in feature_names:
        key = f"inp_{col}"
        if key not in st.session_state:
            st.session_state[key] = cast_feature_value(col, defaults[col])


def read_uploaded_csv(uploaded_file, delimiter_choice: str) -> tuple[pd.DataFrame, str]:
    raw_bytes = uploaded_file.getvalue()
    if delimiter_choice == "Titik koma (;)":
        sep = ";"
    elif delimiter_choice == "Koma (,)":
        sep = ","
    else:
        first_line = raw_bytes.decode("utf-8-sig", errors="replace").splitlines()[0] if raw_bytes else ""
        sep = ";" if first_line.count(";") >= first_line.count(",") else ","
    return pd.read_csv(io.BytesIO(raw_bytes), sep=sep), sep


def get_triggered_signals(row: dict) -> list[str]:
    signals = []
    if int(row.get("Tuition_fees_up_to_date", 1)) == 0:
        signals.append("Biaya kuliah **menunggak** (historis dropout 86,55% di dataset).")
    if int(row.get("Debtor", 0)) == 1:
        signals.append("Berstatus **debitur / memiliki utang** (historis dropout 62,03%).")
    if int(row.get("Curricular_units_1st_sem_approved", 1)) == 0:
        signals.append("**0 MK lulus di Semester 1** (historis dropout 79,4%).")
    if int(row.get("Curricular_units_2nd_sem_approved", 1)) == 0:
        signals.append("**0 MK lulus di Semester 2** (historis dropout 83,6%).")
    if int(row.get("Scholarship_holder", 0)) == 0:
        signals.append("Bukan penerima beasiswa (historis dropout 38,71% vs 12,19%).")
    if int(row.get("Age_at_enrollment", 18)) >= 26:
        signals.append("Usia saat mendaftar **≥26 tahun** (historis dropout >50%).")
    if int(row.get("Daytime_evening_attendance", 1)) == 0:
        signals.append("Mengikuti **kelas malam** (historis dropout 42,86%).")
    return signals


# ==============================================================================
# PEMUATAN & VALIDASI KETAT `model.feature_names_in_`
# ==============================================================================
if not MODEL_PATH.exists():
    st.error(
        f"File model tidak ditemukan di `{MODEL_PATH}`.\n\n"
        "Pastikan Tahap 1 pada `notebook.ipynb` sudah dijalankan sehingga `model/dropout_pipeline.joblib` tersedia."
    )
    st.stop()

try:
    bundle = load_pipeline_bundle(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Gagal memuat bundle model dari `{MODEL_PATH}`: {exc}")
    st.stop()

model = bundle["model"]
if not hasattr(model, "feature_names_in_"):
    st.error("Pipeline tidak memiliki atribut `feature_names_in_`; validasi skema fitur gagal.")
    st.stop()

model_features_in = list(model.feature_names_in_)
bundle_features = list(bundle.get("feature_names", []))

if model_features_in != EXPECTED_MODEL_FEATURES or model_features_in != bundle_features:
    st.error(
        "Validasi skema fitur GAGAL! Jumlah, nama, atau urutan `model.feature_names_in_` "
        "tidak sama persis dengan 36 `MODEL_FEATURES` dari notebook."
    )
    st.code(f"Diharapkan ({len(EXPECTED_MODEL_FEATURES)}): {EXPECTED_MODEL_FEATURES}\n\n"
            f"Di model ({len(model_features_in)}): {model_features_in}")
    st.stop()

model_name = bundle.get("model_name", "Logistic Regression")
default_values: dict = bundle["default_values"]
optimal_thr_cv = float(bundle.get("optimal_threshold_cv", 0.4382))
risk_thresholds: dict = bundle.get("risk_thresholds", {"low_max": 0.35, "medium_max": 0.65})
low_max = float(risk_thresholds.get("low_max", 0.35))
med_max = float(risk_thresholds.get("medium_max", 0.65))
metrics_cv: dict = bundle.get("metrics_cv", {})
metrics_test: dict = bundle.get("metrics_test", {})
cm_test = np.array(bundle.get("confusion_matrix_test", [[408, 34], [21, 263]]))
perm_top15 = bundle.get("permutation_importance_top15", [])
class_labels = {0: "Graduate", 1: "Dropout"}

ensure_state_initialized(model_features_in, default_values)
enrolled_ranking_df, raw_data_df = load_enrolled_examples(str(ENROLLED_RANKING_PATH), str(DATA_PATH))

# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎓 Jaya Jaya Institut")
    st.caption("Early Warning System — Risiko *Student Dropout*")
    st.divider()

    st.markdown("**Informasi Model**")
    st.markdown(
        f"""
        - **Algoritma:** {model_name}
        - **Framing Target:** `Dropout (1)` vs `Graduate (0)`
        - **Validasi Fitur:** ✅ `{len(model_features_in)}` fitur cocok persis
        - **Titik Prediksi:** Akhir Semester 2 (Tahun 1)
        - **Threshold CV (OOF):** `{optimal_thr_cv:.4f}`
        - **Test PR-AUC / ROC-AUC:** `{metrics_test.get('test_pr_auc', 0.0):.4f}` / `{metrics_test.get('test_roc_auc', 0.0):.4f}`
        """
    )

    st.markdown("**Kategori Skor Risiko `P(Dropout)`**")
    st.markdown(
        f"""
        - 🟢 **Rendah:** `< {low_max:.2f}`
        - 🟡 **Sedang:** `{low_max:.2f} – {med_max:.2f}`
        - 🔴 **Tinggi:** `≥ {med_max:.2f}`
        - ⚑ **Label `Dropout` (Threshold CV):** `≥ {optimal_thr_cv:.4f}`
        """
    )

    st.divider()
    saved_sk = bundle.get("sklearn_version", "?")
    saved_jl = bundle.get("joblib_version", "?")
    st.caption(f"Artefak: `sklearn {saved_sk}` | `joblib {saved_jl}`")
    st.caption(f"Runtime: `sklearn {sklearn.__version__}` | `joblib {joblib.__version__}`")
    if saved_sk != "?" and saved_sk != sklearn.__version__:
        st.warning(
            f"Versi `scikit-learn` runtime (`{sklearn.__version__}`) berbeda dari artefak (`{saved_sk}`)."
        )

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🎓 Sistem Prediksi & Early Warning Student Dropout</div>
        <p class="hero-sub">
            Prototipe <strong>Jaya Jaya Institut</strong> (klasifikasi biner <strong>Dropout</strong> vs <strong>Graduate</strong>,
            dengan siswa berstatus <em>Enrolled</em> dipisahkan khusus untuk prediksi risiko masa depan).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_summary, tab_dashboard = st.tabs(
    [
        "🎯 Prediksi Individual",
        "📂 Batch Prediction (CSV)",
        "📊 Ringkasan Model & Insight",
        "📈 Business Dashboard",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: PREDIKSI INDIVIDUAL
# ------------------------------------------------------------------------------
with tab_single:
    st.markdown("#### Simulasi & Prediksi Mahasiswa Individual")
    st.caption(
        "Gunakan preset cepat atau muat contoh mahasiswa **Enrolled** dari `enrolled_risk_ranking.csv`, "
        "lalu sesuaikan fitur dan klik **Prediksi Risiko Dropout**. Input dirakit tepat sesuai urutan "
        "`model.feature_names_in_` (36 fitur)."
    )

    p1, p2, p3 = st.columns([1.2, 1.2, 1.0])
    with p1:
        st.button(
            "🔴 Contoh Risiko Tinggi",
            use_container_width=True,
            on_click=apply_preset_to_state,
            args=(PRESET_HIGH_RISK, model_features_in, default_values),
        )
    with p2:
        st.button(
            "🟢 Contoh Risiko Rendah",
            use_container_width=True,
            on_click=apply_preset_to_state,
            args=(PRESET_LOW_RISK, model_features_in, default_values),
        )
    with p3:
        st.button(
            "↩️ Reset ke Default",
            use_container_width=True,
            on_click=apply_preset_to_state,
            args=(default_values, model_features_in, default_values),
        )

    # Opsi muat contoh nyata dari outputs/enrolled_risk_ranking.csv
    if not enrolled_ranking_df.empty and not raw_data_df.empty:
        sample_rank_df = pd.concat(
            [
                enrolled_ranking_df.head(5),
                enrolled_ranking_df[enrolled_ranking_df["Kategori_Risiko"] == "Sedang"].head(3),
                enrolled_ranking_df.tail(3),
            ]
        ).drop_duplicates(subset=["Student_Row_Index"])
        rank_lookup = {
            int(row["Student_Row_Index"]): (
                f"Rank #{int(row['Priority_Rank'])} | Row {int(row['Student_Row_Index'])} | "
                f"{row['Course_name']} | {row['Kategori_Risiko']} ({row['Probabilitas_Dropout'] * 100:.1f}%)"
            )
            for _, row in sample_rank_df.iterrows()
        }
        ec1, ec2 = st.columns([3.0, 1.0])
        with ec1:
            selected_row_idx = st.selectbox(
                "Atau muat contoh mahasiswa Enrolled dari `outputs/enrolled_risk_ranking.csv`:",
                options=list(rank_lookup.keys()),
                format_func=lambda idx: rank_lookup[idx],
                key="enrolled_sample_picker",
            )
        with ec2:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("📥 Muat Baris Enrolled", use_container_width=True):
                row_vals = raw_data_df.loc[int(selected_row_idx), model_features_in].to_dict()
                apply_preset_to_state(row_vals, model_features_in, default_values)
                st.rerun()

    def _opts(base_list: list[int], col: str) -> list[int]:
        cur = int(st.session_state.get(f"inp_{col}", default_values[col]))
        return base_list if cur in base_list else sorted(set(base_list + [cur]))

    with st.form("single_prediction_form"):
        st.markdown("##### 💳 Faktor Finansial & Bantuan")
        f1, f2, f3 = st.columns(3)
        with f1:
            st.selectbox(
                "Status Pembayaran Biaya Kuliah",
                options=[1, 0],
                format_func=lambda x: "Lancar (Up to date)" if x == 1 else "Menunggak (Not up to date)",
                key="inp_Tuition_fees_up_to_date",
            )
        with f2:
            st.selectbox(
                "Status Debitur / Utang",
                options=[0, 1],
                format_func=lambda x: "Ya (Memiliki Tunggakan)" if x == 1 else "Tidak",
                key="inp_Debtor",
            )
        with f3:
            st.selectbox(
                "Penerima Beasiswa",
                options=[0, 1],
                format_func=lambda x: "Ya (Penerima Beasiswa)" if x == 1 else "Tidak",
                key="inp_Scholarship_holder",
            )

        st.markdown("##### 📚 Performa Akademik Semester 1 & 2")
        s1_col, s2_col = st.columns(2)
        with s1_col:
            st.markdown("**Semester 1**")
            a1, a2 = st.columns(2)
            with a1:
                st.number_input("MK Diambil (Sem 1)", min_value=0, max_value=30, step=1, key="inp_Curricular_units_1st_sem_enrolled")
                st.number_input("MK Lulus (Sem 1)", min_value=0, max_value=30, step=1, key="inp_Curricular_units_1st_sem_approved")
                st.number_input("MK Diakui/Credited (Sem 1)", min_value=0, max_value=25, step=1, key="inp_Curricular_units_1st_sem_credited")
            with a2:
                st.number_input("Jumlah Evaluasi (Sem 1)", min_value=0, max_value=50, step=1, key="inp_Curricular_units_1st_sem_evaluations")
                st.number_input("Rata-rata Nilai Sem 1 (0–20)", min_value=0.0, max_value=20.0, step=0.1, format="%.2f", key="inp_Curricular_units_1st_sem_grade")
                st.number_input("MK Tanpa Evaluasi (Sem 1)", min_value=0, max_value=20, step=1, key="inp_Curricular_units_1st_sem_without_evaluations")

        with s2_col:
            st.markdown("**Semester 2**")
            b1, b2 = st.columns(2)
            with b1:
                st.number_input("MK Diambil (Sem 2)", min_value=0, max_value=30, step=1, key="inp_Curricular_units_2nd_sem_enrolled")
                st.number_input("MK Lulus (Sem 2)", min_value=0, max_value=30, step=1, key="inp_Curricular_units_2nd_sem_approved")
                st.number_input("MK Diakui/Credited (Sem 2)", min_value=0, max_value=25, step=1, key="inp_Curricular_units_2nd_sem_credited")
            with b2:
                st.number_input("Jumlah Evaluasi (Sem 2)", min_value=0, max_value=50, step=1, key="inp_Curricular_units_2nd_sem_evaluations")
                st.number_input("Rata-rata Nilai Sem 2 (0–20)", min_value=0.0, max_value=20.0, step=0.1, format="%.2f", key="inp_Curricular_units_2nd_sem_grade")
                st.number_input("MK Tanpa Evaluasi (Sem 2)", min_value=0, max_value=20, step=1, key="inp_Curricular_units_2nd_sem_without_evaluations")

        st.markdown("##### 👤 Demografi & Profil Pendaftaran")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.number_input("Usia Saat Mendaftar (tahun)", min_value=17, max_value=75, step=1, key="inp_Age_at_enrollment")
            st.selectbox(
                "Jenis Kelamin",
                options=[0, 1],
                format_func=lambda x: "Perempuan" if x == 0 else "Laki-laki",
                key="inp_Gender",
            )
            st.selectbox(
                "Waktu Perkuliahan",
                options=[1, 0],
                format_func=lambda x: "Pagi/Siang (Daytime)" if x == 1 else "Malam (Evening)",
                key="inp_Daytime_evening_attendance",
            )
        with d2:
            st.selectbox(
                "Program Studi",
                options=_opts(list(COURSE_OPTIONS.keys()), "Course"),
                format_func=lambda x: COURSE_OPTIONS.get(x, f"Lainnya ({x})"),
                key="inp_Course",
            )
            st.selectbox(
                "Status Pernikahan",
                options=_opts(list(MARITAL_OPTIONS.keys()), "Marital_status"),
                format_func=lambda x: MARITAL_OPTIONS.get(x, f"Lainnya ({x})"),
                key="inp_Marital_status",
            )
            st.selectbox(
                "Mahasiswa Perantau (Displaced)",
                options=[0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak",
                key="inp_Displaced",
            )
        with d3:
            st.selectbox(
                "Jalur Pendaftaran",
                options=_opts(list(APPLICATION_MODE_OPTIONS.keys()), "Application_mode"),
                format_func=lambda x: APPLICATION_MODE_OPTIONS.get(x, f"Lainnya ({x})"),
                key="inp_Application_mode",
            )
            st.number_input("Nilai Masuk (0–200)", min_value=0.0, max_value=200.0, step=0.5, format="%.1f", key="inp_Admission_grade")
            st.number_input("Nilai Kualifikasi Sebelumnya (0–200)", min_value=0.0, max_value=200.0, step=0.5, format="%.1f", key="inp_Previous_qualification_grade")

        with st.expander("⚙️ Pengaturan Lanjutan (Opsional: Kualifikasi, Orang Tua, Makroekonomi)"):
            x1, x2, x3 = st.columns(3)
            with x1:
                st.number_input("Urutan Pilihan Prodi (0=pertama, 9=terakhir)", min_value=0, max_value=9, step=1, key="inp_Application_order")
                st.selectbox(
                    "Kualifikasi Sebelumnya",
                    options=_opts(list(PREV_QUAL_OPTIONS.keys()), "Previous_qualification"),
                    format_func=lambda x: PREV_QUAL_OPTIONS.get(x, f"Lainnya ({x})"),
                    key="inp_Previous_qualification",
                )
                st.selectbox(
                    "Kebangsaan",
                    options=_opts(list(NATIONALITY_OPTIONS.keys()), "Nacionality"),
                    format_func=lambda x: NATIONALITY_OPTIONS.get(x, f"Lainnya ({x})"),
                    key="inp_Nacionality",
                )
                st.selectbox(
                    "Mahasiswa Internasional",
                    options=[0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="inp_International",
                )
            with x2:
                st.selectbox(
                    "Pendidikan Ibu",
                    options=_opts(MOTHER_QUAL_CODES, "Mothers_qualification"),
                    format_func=lambda x: PARENT_QUAL_OPTIONS.get(x, f"Lainnya ({x})"),
                    key="inp_Mothers_qualification",
                )
                st.selectbox(
                    "Pendidikan Ayah",
                    options=_opts(FATHER_QUAL_CODES, "Fathers_qualification"),
                    format_func=lambda x: PARENT_QUAL_OPTIONS.get(x, f"Lainnya ({x})"),
                    key="inp_Fathers_qualification",
                )
                st.selectbox(
                    "Pekerjaan Ibu",
                    options=_opts(MOTHER_OCC_CODES, "Mothers_occupation"),
                    format_func=format_occupation,
                    key="inp_Mothers_occupation",
                )
                st.selectbox(
                    "Pekerjaan Ayah",
                    options=_opts(FATHER_OCC_CODES, "Fathers_occupation"),
                    format_func=format_occupation,
                    key="inp_Fathers_occupation",
                )
            with x3:
                st.selectbox(
                    "Kebutuhan Khusus Pendidikan",
                    options=[0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="inp_Educational_special_needs",
                )
                st.number_input("Tingkat Pengangguran (%)", min_value=0.0, max_value=30.0, step=0.1, format="%.1f", key="inp_Unemployment_rate")
                st.number_input("Tingkat Inflasi (%)", min_value=-5.0, max_value=15.0, step=0.1, format="%.1f", key="inp_Inflation_rate")
                st.number_input("Pertumbuhan GDP", min_value=-10.0, max_value=10.0, step=0.1, format="%.2f", key="inp_GDP")

        submitted = st.form_submit_button("🔍 Prediksi Risiko Dropout", type="primary", use_container_width=True)

    if submitted:
        input_row = {col: cast_feature_value(col, st.session_state[f"inp_{col}"]) for col in model_features_in}
        # Susun DataFrame 1 baris sesuai persis urutan model.feature_names_in_
        input_df = pd.DataFrame([input_row])[model_features_in]
        prob_dropout = float(model.predict_proba(input_df)[0, 1])
        pred_class = int(prob_dropout >= optimal_thr_cv)
        tier = classify_risk(prob_dropout, low_max, med_max)
        st.session_state["last_prediction"] = {
            "prob": prob_dropout,
            "pred_class": pred_class,
            "tier": tier,
            "signals": get_triggered_signals(input_row),
        }

    last_pred = st.session_state.get("last_prediction")
    if last_pred is not None:
        meta = RISK_META[last_pred["tier"]]
        prob = last_pred["prob"]
        pred_label = class_labels[last_pred["pred_class"]]

        st.divider()
        st.markdown("#### Hasil Prediksi Risiko")
        rc1, rc2 = st.columns([1.35, 1.0])
        with rc1:
            st.markdown(
                f"""
                <div class="risk-card" style="border-left-color: {meta['color']};">
                    <span class="risk-badge" style="background-color: {meta['color']};">{meta['label']}</span>
                    <div style="font-size: 2.1rem; font-weight: 800; line-height: 1.15;">{prob * 100:.2f}%</div>
                    <div style="font-size: 0.92rem; opacity: 0.85; margin-bottom: 0.45rem;">
                        Estimasi probabilitas <strong>Dropout</strong>
                        &nbsp;|&nbsp; Klasifikasi (threshold CV `{optimal_thr_cv:.4f}`): <strong>{pred_label}</strong>
                    </div>
                    <div style="font-size: 0.92rem;"><strong>Rekomendasi Awal:</strong> {meta['desc']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(
                min(max(prob, 0.0), 1.0),
                text=f"Skor Risiko: {prob:.4f} (Rendah < {low_max:.2f} | Flag Dropout ≥ {optimal_thr_cv:.4f} | Tinggi ≥ {med_max:.2f})",
            )

        with rc2:
            st.markdown("**Faktor Risiko yang Terdeteksi pada Input Ini:**")
            if last_pred["signals"]:
                for sig in last_pred["signals"]:
                    st.markdown(f"- {sig}")
            else:
                st.success("Tidak ada bendera risiko utama (keuangan lancar, ada MK lulus, usia <26 tahun, kelas pagi/siang).")

        st.caption(
            "Catatan: Skor risiko ini dihasilkan oleh model **Dropout (1) vs Graduate (0)** pada titik waktu "
            "akhir Semester 2 dan digunakan sebagai alat bantu *early warning*, bukan keputusan final."
        )

# ------------------------------------------------------------------------------
# TAB 2: BATCH PREDICTION (CSV)
# ------------------------------------------------------------------------------
with tab_batch:
    st.markdown("#### Prediksi Massal (Upload File CSV)")
    st.caption(
        "Unggah CSV berisi data mahasiswa (mendukung delimiter `;` atau `,`). "
        "Ke-36 kolom `MODEL_FEATURES` divalidasi otomatis dan diurutkan sesuai `model.feature_names_in_`."
    )

    tc1, tc2 = st.columns([2.2, 1.0])
    with tc1:
        delimiter_choice = st.radio(
            "Pemisah Kolom (Delimiter CSV)",
            options=["Otomatis", "Titik koma (;)", "Koma (,)"],
            horizontal=True,
        )
    with tc2:
        template_df = pd.DataFrame([PRESET_HIGH_RISK, PRESET_LOW_RISK], columns=model_features_in)
        st.download_button(
            "📥 Unduh Template CSV",
            data=template_df.to_csv(index=False, sep=";").encode("utf-8"),
            file_name="template_prediksi_dropout.csv",
            mime="text/csv",
            use_container_width=True,
        )

    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df, detected_sep = read_uploaded_csv(uploaded_file, delimiter_choice)
        except Exception as exc:
            st.error(f"Gagal membaca file CSV: {exc}")
            st.stop()

        st.info(f"File **{uploaded_file.name}** terbaca: **{len(batch_df):,} baris × {batch_df.shape[1]} kolom** (delimiter: `{detected_sep}`).")

        missing_cols = [c for c in model_features_in if c not in batch_df.columns]
        if missing_cols:
            st.error(
                f"Ditemukan **{len(missing_cols)} kolom wajib yang belum ada**: "
                + ", ".join(f"`{c}`" for c in missing_cols)
            )
        elif len(batch_df) == 0:
            st.warning("File CSV tidak memiliki baris data untuk diprediksi.")
        else:
            X_batch = batch_df[model_features_in].copy()
            for col in model_features_in:
                X_batch[col] = pd.to_numeric(X_batch[col], errors="coerce")

            n_nan = int(X_batch.isna().sum().sum())
            if n_nan > 0:
                st.warning(f"Terdapat **{n_nan} sel kosong/non-numerik**; otomatis diimputasi oleh pipeline.")

            probs = model.predict_proba(X_batch)[:, 1]
            preds = (probs >= optimal_thr_cv).astype(int)

            result_df = batch_df.copy()
            result_df.insert(0, "Probabilitas_Dropout", np.round(probs, 4))
            result_df.insert(1, "Kategori_Risiko", [classify_risk(float(p), low_max, med_max) for p in probs])
            result_df.insert(2, "Prediksi_Kelas_CV", [class_labels[int(c)] for c in preds])

            total_n = len(result_df)
            high_n = int((result_df["Kategori_Risiko"] == "Tinggi").sum())
            med_n = int((result_df["Kategori_Risiko"] == "Sedang").sum())
            low_n = int((result_df["Kategori_Risiko"] == "Rendah").sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Mahasiswa", f"{total_n:,}")
            k2.metric("🔴 Risiko Tinggi", f"{high_n:,}", f"{high_n / total_n * 100:.1f}%")
            k3.metric("🟡 Risiko Sedang", f"{med_n:,}", f"{med_n / total_n * 100:.1f}%")
            k4.metric("🟢 Risiko Rendah", f"{low_n:,}", f"{low_n / total_n * 100:.1f}%")

            c1, c2 = st.columns([1.3, 1.0])
            with c1:
                order_tiers = ["Rendah", "Sedang", "Tinggi"]
                counts = [low_n, med_n, high_n]
                fig_b, ax_b = plt.subplots(figsize=(6.2, 2.8))
                bars = ax_b.barh(order_tiers, counts, color=[RISK_META[t]["color"] for t in order_tiers], height=0.58)
                for bar, val in zip(bars, counts):
                    ax_b.text(val + max(total_n * 0.015, 0.2), bar.get_y() + bar.get_height() / 2,
                              f"{val:,} ({val / total_n * 100:.1f}%)", va="center", fontsize=9, fontweight="bold")
                ax_b.set_xlim(0, max(counts) * 1.28 if max(counts) > 0 else 1)
                ax_b.set_title("Distribusi Kategori Risiko (Batch)", loc="left", fontweight="bold", fontsize=11)
                ax_b.spines["top"].set_visible(False)
                ax_b.spines["right"].set_visible(False)
                ax_b.grid(axis="x", linestyle="--", alpha=0.45)
                plt.tight_layout()
                st.pyplot(fig_b)
                plt.close(fig_b)

            with c2:
                selected_tiers = st.multiselect(
                    "Filter Kategori Risiko",
                    options=["Tinggi", "Sedang", "Rendah"],
                    default=["Tinggi", "Sedang", "Rendah"],
                )
                sort_desc = st.checkbox("Urutkan dari probabilitas tertinggi", value=True)
                st.download_button(
                    "💾 Unduh Hasil Prediksi (CSV)",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_dropout.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )

            view_df = result_df[result_df["Kategori_Risiko"].isin(selected_tiers)].copy()
            if sort_desc:
                view_df = view_df.sort_values("Probabilitas_Dropout", ascending=False)

            preview_cols = ["Probabilitas_Dropout", "Kategori_Risiko", "Prediksi_Kelas_CV"]
            for opt_col in ["Status", "Course", "Age_at_enrollment", "Tuition_fees_up_to_date", "Debtor", "Scholarship_holder", "Curricular_units_1st_sem_approved", "Curricular_units_2nd_sem_approved"]:
                if opt_col in view_df.columns:
                    preview_cols.append(opt_col)
            st.markdown(f"**Pratinjau Hasil ({len(view_df):,} baris cocok, maks. 200 ditampilkan):**")
            st.dataframe(view_df[preview_cols].head(200), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: RINGKASAN MODEL & INSIGHT
# ------------------------------------------------------------------------------
with tab_summary:
    st.markdown("#### Performa Model Final (`Dropout` vs `Graduate`)")
    st.caption(
        f"Evaluasi pada **`X_test` asli (726 mahasiswa: 284 `Dropout`, 442 `Graduate`)** tanpa SMOTE "
        f"dan tanpa mahasiswa `Enrolled`. Threshold **`{optimal_thr_cv:.4f}`** ditentukan dari OOF 5-Fold CV di `X_train`."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("CV PR-AUC", f"{metrics_cv.get('cv_pr_auc_mean', 0.0):.4f}")
    m2.metric("Test PR-AUC", f"{metrics_test.get('test_pr_auc', 0.0):.4f}")
    m3.metric("Test ROC-AUC", f"{metrics_test.get('test_roc_auc', 0.0):.4f}")
    m4.metric("Recall (Dropout)", f"{metrics_test.get('test_recall_dropout', 0.0) * 100:.2f}%")
    m5.metric("Precision / F1", f"{metrics_test.get('test_precision_dropout', 0.0) * 100:.1f}% / {metrics_test.get('test_f1_dropout', 0.0) * 100:.1f}%")

    c_left, c_right = st.columns([1.0, 1.25])
    with c_left:
        st.markdown(f"##### Confusion Matrix (`X_test`, thr CV = `{optimal_thr_cv:.4f}`)")
        cm_pct = cm_test / cm_test.sum(axis=1, keepdims=True) * 100
        annot = np.array([[f"{cm_test[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
        fig_cm, ax_cm = plt.subplots(figsize=(5.2, 4.1))
        sns.heatmap(
            cm_test,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: Graduate", "Pred: Dropout"],
            yticklabels=["Aktual: Graduate", "Aktual: Dropout"],
            annot_kws={"size": 11, "weight": "bold"},
            linewidths=1.5,
            linecolor="white",
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Prediksi Model")
        ax_cm.set_ylabel("Label Aktual")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with c_right:
        st.markdown("##### Top 12 Fitur Terpenting (*Permutation Importance*, PR-AUC Drop)")
        if perm_top15:
            imp_df = pd.DataFrame(perm_top15).head(12).sort_values("Importance Mean", ascending=True)
            fig_imp, ax_imp = plt.subplots(figsize=(6.8, 4.1))
            bars = ax_imp.barh(imp_df["Feature"], imp_df["Importance Mean"], color="#2E8B7D", height=0.66)
            for bar, val in zip(bars, imp_df["Importance Mean"]):
                ax_imp.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.3, fontweight="bold")
            ax_imp.set_xlabel("Rata-rata Penurunan PR-AUC di X_test")
            ax_imp.set_xlim(0, imp_df["Importance Mean"].max() * 1.22)
            ax_imp.spines["top"].set_visible(False)
            ax_imp.spines["right"].set_visible(False)
            ax_imp.grid(axis="x", linestyle="--", alpha=0.45)
            plt.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

    st.divider()
    st.markdown("#### Ringkasan Peringkat Risiko Mahasiswa `Enrolled` & Catatan Etika")
    if not enrolled_ranking_df.empty:
        e_counts = enrolled_ranking_df["Kategori_Risiko"].value_counts()
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Enrolled", f"{len(enrolled_ranking_df):,}")
        e2.metric("🔴 Tinggi (≥ 0,65)", f"{int(e_counts.get('Tinggi', 0)):,}")
        e3.metric("🟡 Sedang (0,35–0,65)", f"{int(e_counts.get('Sedang', 0)):,}")
        e4.metric("🟢 Rendah (< 0,35)", f"{int(e_counts.get('Rendah', 0)):,}")

    st.warning(
        "**Catatan Metodologi & Etika Penggunaan:**\n"
        "- Model dilatih hanya pada mahasiswa yang status akhirnya sudah pasti (**`Dropout` vs `Graduate`**); "
        "794 mahasiswa **`Enrolled`** dipisahkan sebagai target pemeringkatan risiko masa depan (tanpa metrik akurasi).\n"
        "- Titik waktu prediksi adalah **akhir Semester 2 (tahun pertama)**. Gunakan skor `P(Dropout)` **hanya sebagai "
        "sinyal peringatan dini** (*early warning*) untuk mendukung bimbingan akademik, konseling, atau opsi keringanan biaya — "
        "**bukan** keputusan administratif otomatis."
    )

# ------------------------------------------------------------------------------
# TAB 4: BUSINESS DASHBOARD (INTERAKTIF)
# ------------------------------------------------------------------------------
with tab_dashboard:
    st.markdown("#### Business Dashboard — Monitoring Student Dropout")
    st.caption(
        "Eksplorasi interaktif berbasis `data/dashboard_students.csv` untuk memantau profil retensi, "
        "faktor finansial, kelompok usia, dan peringkat risiko antar program studi di Jaya Jaya Institut."
    )

    dash_df = load_dashboard_data(str(DASHBOARD_DATA_PATH))
    required_dash_cols = ["Course_name", "Status", "Tuition_status", "Scholarship_label", "Age_group"]

    if dash_df.empty:
        st.warning(
            f"File dataset dashboard tidak ditemukan atau gagal dimuat di `{DASHBOARD_DATA_PATH.name}`. "
            "Pastikan `data/dashboard_students.csv` tersedia pada repositori untuk menampilkan visualisasi interaktif."
        )
    elif any(c not in dash_df.columns for c in required_dash_cols):
        missing_dash = [c for c in required_dash_cols if c not in dash_df.columns]
        st.warning(
            "Kolom yang dibutuhkan pada `data/dashboard_students.csv` belum lengkap: "
            + ", ".join(f"`{c}`" for c in missing_dash)
        )
    else:
        status_order = ["Graduate", "Enrolled", "Dropout"]
        status_colors = {
            "Graduate": "#2E8B7D",
            "Enrolled": "#E5A93B",
            "Dropout": "#D94A4A",
        }
        age_order_pref = ["17-20 th", "21-25 th", "26-30 th", "31-40 th", ">40 th"]
        age_options = [a for a in age_order_pref if a in set(dash_df["Age_group"].dropna().astype(str))]
        extra_ages = sorted(set(dash_df["Age_group"].dropna().astype(str)) - set(age_options))
        age_options.extend(extra_ages)

        course_options = sorted(dash_df["Course_name"].dropna().astype(str).unique().tolist())
        status_options = [s for s in status_order if s in set(dash_df["Status"].dropna().astype(str))]
        tuition_options = sorted(dash_df["Tuition_status"].dropna().astype(str).unique().tolist())
        scholarship_options = sorted(dash_df["Scholarship_label"].dropna().astype(str).unique().tolist())

        # Rata-rata dropout seluruh kampus (benchmark tetap)
        campus_dropout_pct = float((dash_df["Status"] == "Dropout").mean() * 100)

        with st.expander("🔎 Filter Interaktif Dashboard", expanded=True):
            fc1, fc2, fc3 = st.columns([1.4, 1.0, 1.0])
            with fc1:
                sel_courses = st.multiselect(
                    "Program Studi (`Course_name`)",
                    options=course_options,
                    default=course_options,
                    key="dash_filter_course",
                )
            with fc2:
                sel_statuses = st.multiselect(
                    "Status Akhir (`Status`)",
                    options=status_options,
                    default=status_options,
                    key="dash_filter_status",
                )
            with fc3:
                sel_tuition = st.multiselect(
                    "Biaya Kuliah (`Tuition_status`)",
                    options=tuition_options,
                    default=tuition_options,
                    key="dash_filter_tuition",
                )

            fc4, fc5 = st.columns(2)
            with fc4:
                sel_scholarship = st.multiselect(
                    "Penerima Beasiswa (`Scholarship_label`)",
                    options=scholarship_options,
                    default=scholarship_options,
                    key="dash_filter_scholarship",
                )
            with fc5:
                sel_age = st.multiselect(
                    "Kelompok Usia (`Age_group`)",
                    options=age_options,
                    default=age_options,
                    key="dash_filter_age",
                )

        filtered_df = dash_df[
            dash_df["Course_name"].astype(str).isin(sel_courses)
            & dash_df["Status"].astype(str).isin(sel_statuses)
            & dash_df["Tuition_status"].astype(str).isin(sel_tuition)
            & dash_df["Scholarship_label"].astype(str).isin(sel_scholarship)
            & dash_df["Age_group"].astype(str).isin(sel_age)
        ].copy()

        if filtered_df.empty:
            st.info("Tidak ada data yang cocok dengan kombinasi filter saat ini. Silakan perluas pilihan filter di atas.")
        else:
            # --- KPI Cards ---
            n_total = len(filtered_df)
            n_grad = int((filtered_df["Status"] == "Graduate").sum())
            n_drop = int((filtered_df["Status"] == "Dropout").sum())
            n_enr = int((filtered_df["Status"] == "Enrolled").sum())
            pct_grad = n_grad / n_total * 100
            pct_drop = n_drop / n_total * 100
            pct_enr = n_enr / n_total * 100

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total Mahasiswa", f"{n_total:,}", f"dari {len(dash_df):,}" if n_total != len(dash_df) else "100% populasi")
            k2.metric("🟢 Graduate", f"{n_grad:,}", f"{pct_grad:.2f}%")
            k3.metric("🔴 Dropout", f"{n_drop:,}", f"{pct_drop:.2f}%")
            k4.metric("🟡 Enrolled", f"{n_enr:,}", f"{pct_enr:.2f}%")
            k5.metric("Rata-rata Dropout Kampus", f"{campus_dropout_pct:.2f}%", f"{pct_drop - campus_dropout_pct:+.2f} pp" if n_total != len(dash_df) else "Benchmark")

            st.divider()

            # --- Chart 1 & Chart 2 ---
            col_c1, col_c2 = st.columns(2)

            with col_c1:
                st.markdown("##### 1. Proporsi Status per Kelancaran Biaya Kuliah")
                ct_tuition = (
                    pd.crosstab(filtered_df["Tuition_status"], filtered_df["Status"], normalize="index")
                    .reindex(columns=status_order, fill_value=0.0)
                    * 100
                )
                t_counts = filtered_df["Tuition_status"].value_counts()
                y_labels = [f"{idx}\n(n={int(t_counts.get(idx, 0)):,})" for idx in ct_tuition.index]

                fig_t, ax_t = plt.subplots(figsize=(6.4, 3.8))
                left = np.zeros(len(ct_tuition))
                for st_name in status_order:
                    vals = ct_tuition[st_name].to_numpy()
                    ax_t.barh(y_labels, vals, left=left, color=status_colors[st_name], height=0.52, edgecolor="white", label=st_name)
                    for i, v in enumerate(vals):
                        if v >= 8.0:
                            ax_t.text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
                    left += vals
                ax_t.set_xlim(0, 100)
                ax_t.xaxis.set_major_formatter(mtick.PercentFormatter())
                ax_t.set_xlabel("Proporsi Mahasiswa (%)")
                ax_t.spines["top"].set_visible(False)
                ax_t.spines["right"].set_visible(False)
                ax_t.grid(axis="x", linestyle="--", alpha=0.45)
                ax_t.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=8.8)
                plt.tight_layout()
                st.pyplot(fig_t)
                plt.close(fig_t)

            with col_c2:
                st.markdown("##### 2. Distribusi Status per Kelompok Usia")
                ordered_ages_in_filt = [a for a in age_options if a in set(filtered_df["Age_group"].astype(str))]
                ct_age = (
                    pd.crosstab(filtered_df["Age_group"], filtered_df["Status"], normalize="index")
                    .reindex(index=ordered_ages_in_filt, columns=status_order, fill_value=0.0)
                    * 100
                )
                a_counts = filtered_df["Age_group"].value_counts()
                x_labels = [f"{idx}\n(n={int(a_counts.get(idx, 0)):,})" for idx in ct_age.index]

                fig_a, ax_a = plt.subplots(figsize=(6.4, 3.8))
                bottom = np.zeros(len(ct_age))
                x_pos = np.arange(len(ct_age))
                for st_name in status_order:
                    vals = ct_age[st_name].to_numpy()
                    ax_a.bar(x_pos, vals, bottom=bottom, color=status_colors[st_name], width=0.58, edgecolor="white", label=st_name)
                    for i, v in enumerate(vals):
                        if v >= 9.0:
                            ax_a.text(x_pos[i], bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
                    bottom += vals
                ax_a.set_xticks(x_pos)
                ax_a.set_xticklabels(x_labels, fontsize=8.2)
                ax_a.set_ylim(0, 100)
                ax_a.yaxis.set_major_formatter(mtick.PercentFormatter())
                ax_a.set_ylabel("Proporsi Mahasiswa (%)")
                ax_a.spines["top"].set_visible(False)
                ax_a.spines["right"].set_visible(False)
                ax_a.grid(axis="y", linestyle="--", alpha=0.45)
                ax_a.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=8.8)
                plt.tight_layout()
                st.pyplot(fig_a)
                plt.close(fig_a)

            # --- Chart 3: Peringkat Dropout per Course_name ---
            st.markdown("##### 3. Peringkat Tingkat Dropout per Program Studi")
            course_stats = (
                filtered_df.groupby("Course_name")["Status"]
                .agg(total="count", dropout_pct=lambda s: (s == "Dropout").mean() * 100)
                .sort_values(["dropout_pct", "total"], ascending=[True, True])
            )
            bar_colors = [
                "#D94A4A" if v >= 45 else ("#E5A93B" if v >= campus_dropout_pct else "#2E8B7D")
                for v in course_stats["dropout_pct"]
            ]

            fig_c_height = max(4.2, len(course_stats) * 0.36 + 1.1)
            fig_c, ax_c = plt.subplots(figsize=(10.5, fig_c_height))
            bars_c = ax_c.barh(course_stats.index, course_stats["dropout_pct"], color=bar_colors, height=0.66, zorder=2)
            ax_c.axvline(
                campus_dropout_pct,
                color="#2F3640",
                linestyle="--",
                linewidth=1.4,
                zorder=1,
                label=f"Rata-rata dropout kampus ({campus_dropout_pct:.2f}%)",
            )
            max_pct = max(float(course_stats["dropout_pct"].max()), campus_dropout_pct, 10.0)
            for bar, pct_val, n_val in zip(bars_c, course_stats["dropout_pct"], course_stats["total"]):
                ax_c.text(
                    pct_val + max_pct * 0.012,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct_val:.1f}%  (n={int(n_val):,})",
                    va="center",
                    fontsize=8.5,
                    color="#222831",
                    zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88),
                )
            ax_c.set_xlim(0, max_pct * 1.24)
            ax_c.xaxis.set_major_formatter(mtick.PercentFormatter())
            ax_c.set_xlabel("Tingkat Dropout (%)")
            ax_c.spines["top"].set_visible(False)
            ax_c.spines["right"].set_visible(False)
            ax_c.grid(axis="x", linestyle="--", alpha=0.45)
            ax_c.legend(frameon=False, loc="lower right")
            plt.tight_layout()
            st.pyplot(fig_c)
            plt.close(fig_c)

            st.caption(
                "Catatan: Merah = ≥45% dropout, Kuning = di atas rata-rata kampus, Hijau = di bawah rata-rata kampus. "
                "Perhatikan ukuran sampel `n` pada tiap program studi (mis. sampel kecil memiliki variasi persentase lebih tinggi). "
                "Pola historis penerima beasiswa bersifat asosiatif, bukan klaim sebab-akibat langsung."
            )
