from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.predictor import (
    build_feature_frame,
    encode_with_label_encoder,
    get_feature_columns,
    load_artifacts as load_model_artifacts,
    load_label_encoders,
    predict_readmission,
)
from src.preprocessing import (
    AGE_MAPPING,
    BINARY_MAPPING,
    CHANGE_MAPPING,
    FEATURE_DEFAULTS,
    MEDICATION_MAPPING,
)
from src.utils import clamp_int


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetic_data.csv"
CLEANED_X_PATH = PROJECT_ROOT / "notebooks" / "cleaned_X.pkl"
CLEANED_Y_PATH = PROJECT_ROOT / "notebooks" / "cleaned_y.pkl"
REPORTS_DIR = PROJECT_ROOT / "reports"

CHART_COLORS = {
    "teal": "#176b75",
    "navy": "#152033",
    "amber": "#b86b27",
    "rose": "#b42318",
    "green": "#157347",
    "line": "#d9e2ec",
    "muted": "#607086",
}


@st.cache_resource
def load_artifacts():
    scaler, pca, model = load_model_artifacts()
    label_encoders = load_label_encoders()
    return scaler, pca, model, label_encoders


@st.cache_data(show_spinner=False)
def load_dataset_overview():
    columns = ["readmitted", "age", "medical_specialty"]
    return pd.read_csv(DATA_PATH, usecols=columns)


@st.cache_data(show_spinner=False)
def load_cleaned_model_data():
    return joblib.load(CLEANED_X_PATH), joblib.load(CLEANED_Y_PATH)


def field(label, description):
    st.markdown(
        f"""
        <div class="field-label">
            <div class="field-title">{label}</div>
            <div class="field-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def numeric_input(label, default):
    return st.text_input(label, value=str(default), label_visibility="collapsed")


def to_int(value, fallback, minimum, maximum):
    return clamp_int(value, fallback, minimum, maximum)


def stat_card(label, value, detail):
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_tile(symbol, title, detail):
    st.markdown(
        f"""
        <div class="info-tile">
            <div class="tile-symbol">{symbol}</div>
            <div>
                <div class="tile-title">{title}</div>
                <div class="tile-detail">{detail}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pipeline_step(symbol, title, detail):
    st.markdown(
        f"""
        <div class="pipeline-step">
            <div class="pipeline-symbol">{symbol}</div>
            <div>
                <div class="pipeline-title">{title}</div>
                <div class="pipeline-detail">{detail}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title, detail):
    st.markdown(
        f"""
        <div class="section-header">
            <div>
                <div class="section-title">{title}</div>
                <div class="section-detail">{detail}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def dashboard_heading(eyebrow, title, detail):
    st.markdown(
        f"""
        <div class="dashboard-heading">
            <div class="dashboard-eyebrow">{eyebrow}</div>
            <div class="dashboard-title">{title}</div>
            <div class="dashboard-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_shell(title, detail):
    st.markdown(
        f"""
        <div class="chart-shell">
            <div class="chart-title">{title}</div>
            <div class="chart-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def unavailable_chart(title, detail):
    st.markdown(
        f"""
        <div class="chart-empty">
            <div class="chart-empty-title">{title}</div>
            <div class="chart-empty-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def report_chart(filename, title, detail):
    chart_shell(title, detail)
    path = REPORTS_DIR / filename
    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        unavailable_chart(title, f"{detail} Missing file: reports/{filename}")


def prediction_summary(probability):
    risk_color = CHART_COLORS["rose"] if probability >= 0.5 else CHART_COLORS["green"]
    safe_probability = max(0.0, min(1.0, probability))
    st.markdown(
        f"""
        <div class="probability-card">
            <div class="probability-topline">
                <span>Risk score</span>
                <strong>{safe_probability:.1%}</strong>
            </div>
            <div class="probability-track">
                <div class="probability-fill" style="width: {safe_probability * 100:.1f}%; background: {risk_color};"></div>
            </div>
            <div class="probability-scale">
                <span>0%</span>
                <span>50% threshold</span>
                <span>100%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def default_label(encoder, encoded_value):
    try:
        return str(encoder.inverse_transform([encoded_value])[0])
    except Exception:
        return str(encoder.classes_[0])


def mapping_display(mapping):
    return lambda option: f"{option} ({mapping[option]})"


def select_encoded_label(label, encoder, default_encoded):
    options = [str(value) for value in encoder.classes_]
    default = default_label(encoder, default_encoded)
    index = options.index(default) if default in options else 0
    return st.selectbox(
        label,
        options,
        index=index,
        format_func=lambda option: (
            f"{option} ({int(encoder.transform([option])[0])})"
            if option in encoder.classes_
            else option
        ),
        label_visibility="collapsed",
    )


def main():
    st.set_page_config(
        page_title="Hospital Readmission Risk Dashboard",
        page_icon="H",
        layout="wide",
    )

    st.markdown(
        """
        <style>
            :root {
                --ink: #152033;
                --ink-strong: #0b1220;
                --muted: #607086;
                --line: #d9e2ec;
                --panel: #ffffff;
                --soft: #f4f7fb;
                --teal: #176b75;
                --teal-dark: #0f4c5a;
                --amber: #b86b27;
            }

            .stApp {
                background:
                    linear-gradient(180deg, rgba(239, 246, 249, 0.95) 0%, #f7f9fc 34%, #f7f9fc 100%);
                color: var(--ink);
            }

            .block-container {
                max-width: 1240px;
                padding-top: 1.4rem;
                padding-bottom: 2.2rem;
            }

            header[data-testid="stHeader"] {
                background: transparent;
            }

            h1, h2, h3, p, label, span {
                letter-spacing: 0;
            }

            div[data-testid="stMarkdownContainer"] p,
            div[data-testid="stMarkdownContainer"] h1,
            div[data-testid="stMarkdownContainer"] h2,
            div[data-testid="stMarkdownContainer"] h3 {
                color: var(--ink);
            }

            .hero-panel {
                background:
                    linear-gradient(135deg, #10263b 0%, #155c66 58%, #27786f 100%);
                border-radius: 8px;
                padding: 1.45rem 1.55rem;
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 0.18);
                box-shadow: 0 20px 44px rgba(21, 76, 90, 0.18);
            }

            .eyebrow {
                color: #bde8e4;
                font-size: 0.78rem;
                font-weight: 800;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.45rem;
            }

            .hero-title {
                color: #ffffff;
                font-size: 2.05rem;
                font-weight: 850;
                line-height: 1.12;
                margin-bottom: 0.45rem;
            }

            .hero-copy {
                color: rgba(255, 255, 255, 0.82);
                max-width: 760px;
                font-size: 1rem;
                line-height: 1.45;
            }

            .hero-meta {
                display: flex;
                flex-wrap: wrap;
                gap: 0.45rem;
                margin-top: 0.9rem;
            }

            .hero-chip {
                color: #e7fbf8;
                background: rgba(255, 255, 255, 0.12);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 999px;
                padding: 0.32rem 0.58rem;
                font-size: 0.78rem;
                font-weight: 800;
            }

            .stat-card {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem 1.05rem;
                min-height: 108px;
                box-shadow: 0 10px 28px rgba(20, 42, 66, 0.06);
            }

            .stat-label {
                color: var(--muted);
                font-size: 0.82rem;
                font-weight: 750;
                text-transform: uppercase;
                letter-spacing: 0.04em;
            }

            .stat-value {
                color: var(--ink);
                font-size: 1.7rem;
                font-weight: 850;
                line-height: 1.2;
                margin-top: 0.22rem;
            }

            .stat-detail {
                color: var(--muted);
                font-size: 0.86rem;
                margin-top: 0.28rem;
            }

            .info-tile {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 0.92rem 1rem;
                min-height: 116px;
                display: grid;
                grid-template-columns: 2.35rem 1fr;
                gap: 0.75rem;
                align-items: start;
                box-shadow: 0 10px 28px rgba(20, 42, 66, 0.05);
            }

            .tile-symbol,
            .pipeline-symbol {
                width: 2.2rem;
                height: 2.2rem;
                display: grid;
                place-items: center;
                border-radius: 8px;
                background: #eef7f8;
                border: 1px solid #cfe4e8;
                color: var(--teal-dark);
                font-weight: 900;
                font-size: 1rem;
            }

            .tile-title,
            .pipeline-title {
                color: var(--ink);
                font-size: 0.94rem;
                font-weight: 850;
                line-height: 1.2;
            }

            .tile-detail,
            .pipeline-detail {
                color: var(--muted);
                font-size: 0.8rem;
                line-height: 1.32;
                margin-top: 0.22rem;
            }

            .pipeline-step {
                background: #fbfdff;
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 0.82rem 0.9rem;
                min-height: 96px;
                display: grid;
                grid-template-columns: 2.35rem 1fr;
                gap: 0.72rem;
                align-items: start;
            }

            .project-band {
                margin-top: 0.85rem;
                margin-bottom: 0.85rem;
            }

            .dashboard-heading {
                margin: 1.55rem 0 0.9rem;
                padding-top: 0.2rem;
            }

            .dashboard-eyebrow {
                color: var(--teal);
                font-size: 0.75rem;
                font-weight: 850;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.18rem;
            }

            .dashboard-title {
                color: var(--ink);
                font-size: 1.45rem;
                font-weight: 900;
                line-height: 1.18;
            }

            .dashboard-detail {
                color: var(--muted);
                font-size: 0.92rem;
                line-height: 1.42;
                margin-top: 0.2rem;
                max-width: 840px;
            }

            .chart-shell {
                background: var(--panel);
                border: 1px solid var(--line);
                border-bottom: 0;
                border-radius: 8px 8px 0 0;
                padding: 0.85rem 0.95rem 0.62rem;
                min-height: 86px;
                box-shadow: 0 12px 30px rgba(20, 42, 66, 0.05);
            }

            .chart-title {
                color: var(--ink);
                font-size: 1rem;
                font-weight: 900;
                line-height: 1.2;
            }

            .chart-detail {
                color: var(--muted);
                font-size: 0.8rem;
                line-height: 1.35;
                margin-top: 0.22rem;
            }

            .chart-empty {
                background: #fbfdff;
                border: 1px dashed #b8c7d6;
                border-radius: 0 0 8px 8px;
                padding: 1.3rem;
                min-height: 210px;
                display: grid;
                align-content: center;
                text-align: center;
            }

            .chart-empty-title {
                color: var(--ink);
                font-weight: 850;
            }

            .chart-empty-detail {
                color: var(--muted);
                font-size: 0.84rem;
                margin-top: 0.25rem;
            }

            div[data-testid="stImage"] {
                background: var(--panel);
                border: 1px solid var(--line);
                border-top: 0;
                border-radius: 0 0 8px 8px;
                padding: 0.35rem 0.55rem 0.7rem;
                box-shadow: 0 12px 30px rgba(20, 42, 66, 0.05);
                margin-bottom: 0.95rem;
            }

            div[data-testid="stImage"] img {
                border-radius: 6px;
                width: 100%;
            }

            div[data-testid="stForm"] {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1.45rem 1.55rem 1.6rem;
                box-shadow: 0 16px 38px rgba(20, 42, 66, 0.08);
            }

            .panel-heading {
                margin-bottom: 1.05rem;
                padding-bottom: 0.95rem;
                border-bottom: 1px solid var(--line);
            }

            .panel-title {
                color: var(--ink);
                font-size: 1.35rem;
                font-weight: 850;
                line-height: 1.2;
            }

            .panel-subtitle {
                color: var(--muted);
                font-size: 0.94rem;
                margin-top: 0.2rem;
            }

            .section-header {
                background: #eef7f8;
                border: 1px solid #cfe4e8;
                border-left: 4px solid var(--teal);
                border-radius: 8px;
                padding: 0.72rem 0.82rem;
                margin: 0.15rem 0 0.9rem;
                min-height: 76px;
                display: flex;
                align-items: center;
            }

            .section-title {
                color: #103847;
                font-size: 0.98rem;
                font-weight: 850;
                line-height: 1.2;
            }

            .section-detail {
                color: #53707d;
                font-size: 0.78rem;
                margin-top: 0.1rem;
            }

            .field-label {
                margin: 0.78rem 0 0.28rem;
                min-height: 46px;
            }

            .field-title {
                color: #111827;
                font-size: 0.92rem;
                font-weight: 850;
                line-height: 1.2;
            }

            .field-description {
                color: #64748b;
                font-size: 0.78rem;
                line-height: 1.25;
                margin-top: 0.12rem;
            }

            div[data-testid="stWidgetLabel"] {
                display: none;
            }

            div[data-testid="stTextInput"],
            div[data-testid="stSelectbox"] {
                margin-bottom: 0.68rem;
            }

            div[data-baseweb="input"],
            div[data-baseweb="select"] > div,
            div[data-testid="stTextInput"] input {
                background: #ffffff !important;
                border: 1px solid #cfd9e5 !important;
                border-radius: 8px !important;
                min-height: 48px !important;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
            }

            div[data-baseweb="input"]:focus-within,
            div[data-baseweb="select"] > div:focus-within,
            div[data-testid="stTextInput"] input:focus {
                border-color: var(--teal) !important;
                box-shadow: 0 0 0 3px rgba(23, 107, 117, 0.14) !important;
                outline: none !important;
            }

            input,
            textarea,
            div[data-testid="stTextInput"] input,
            div[data-baseweb="input"] input {
                background: #ffffff !important;
                color: var(--ink-strong) !important;
                font-weight: 750 !important;
                caret-color: var(--teal) !important;
                -webkit-text-fill-color: var(--ink-strong) !important;
                box-shadow: inset 0 0 0 1000px #ffffff !important;
                opacity: 1 !important;
            }

            input::selection {
                background: #cfe4e8 !important;
                color: var(--ink) !important;
            }

            div[data-testid="stSelectbox"],
            div[data-testid="stSelectbox"] *,
            div[data-baseweb="select"],
            div[data-baseweb="select"] *,
            div[data-baseweb="select"] div,
            div[data-baseweb="select"] span,
            div[data-baseweb="select"] p,
            div[data-baseweb="select"] input,
            div[data-baseweb="select"] svg {
                color: var(--ink-strong) !important;
                -webkit-text-fill-color: var(--ink-strong) !important;
                fill: var(--ink-strong) !important;
                font-weight: 750 !important;
                opacity: 1 !important;
            }

            div[data-baseweb="select"] > div {
                height: 48px !important;
                align-items: center !important;
                background: #ffffff !important;
                border: 1px solid #cfd9e5 !important;
                border-radius: 8px !important;
            }

            div[data-baseweb="popover"],
            div[data-baseweb="popover"] *,
            ul[role="listbox"],
            ul[role="listbox"] * {
                color: var(--ink-strong) !important;
                -webkit-text-fill-color: var(--ink-strong) !important;
                opacity: 1 !important;
            }

            ul[role="listbox"] li {
                background: #ffffff !important;
            }

            ul[role="listbox"] li:hover {
                background: #eef7f8 !important;
            }

            .stButton > button {
                background: var(--teal);
                color: #ffffff;
                border: 0;
                border-radius: 8px;
                min-height: 3rem;
                font-weight: 850;
                letter-spacing: 0;
                box-shadow: 0 10px 24px rgba(23, 107, 117, 0.24);
            }

            .stButton > button:hover {
                background: var(--teal-dark);
                color: #ffffff;
                border: 0;
            }

            div[data-testid="stMetric"] {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem;
            }

            div[data-testid="stMetric"] label,
            div[data-testid="stMetric"] div {
                color: var(--ink) !important;
            }

            .result-card {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem 1.1rem;
                box-shadow: 0 12px 30px rgba(20, 42, 66, 0.07);
            }

            .risk-high {
                border-left: 5px solid #b42318;
                background: #fff4f2;
            }

            .risk-low {
                border-left: 5px solid #157347;
                background: #f1fbf5;
            }

            .probability-card {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem 1.05rem;
                box-shadow: 0 12px 30px rgba(20, 42, 66, 0.07);
            }

            .probability-topline {
                display: flex;
                justify-content: space-between;
                align-items: baseline;
                color: var(--muted);
                font-size: 0.86rem;
                font-weight: 800;
            }

            .probability-topline strong {
                color: var(--ink);
                font-size: 1.65rem;
                line-height: 1;
            }

            .probability-track {
                height: 0.8rem;
                background: #e8eef5;
                border-radius: 999px;
                overflow: hidden;
                margin-top: 0.85rem;
            }

            .probability-fill {
                height: 100%;
                border-radius: 999px;
            }

            .probability-scale {
                display: flex;
                justify-content: space-between;
                color: var(--muted);
                font-size: 0.72rem;
                margin-top: 0.45rem;
            }

            .stAlert {
                border-radius: 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    try:
        scaler, pca, model, label_encoders = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Model file missing: {exc.filename}")
        st.stop()
    except Exception as exc:
        st.error(f"Could not load model artifacts: {exc}")
        st.stop()

    feature_columns = get_feature_columns(scaler)
    try:
        overview_df = load_dataset_overview()
        total_records = len(overview_df)
        readmitted_30 = int((overview_df["readmitted"] == "<30").sum())
        readmission_rate = readmitted_30 / total_records if total_records else 0
        specialty_count = int(
            overview_df["medical_specialty"].replace("?", pd.NA).dropna().nunique()
        )
    except Exception:
        total_records = 0
        readmitted_30 = 0
        readmission_rate = 0
        specialty_count = 0

    st.markdown(
        """
        <div class="hero-panel">
            <div class="eyebrow">Machine Learning Dashboard</div>
            <div class="hero-title">Hospital Readmission Risk Prediction</div>
            <div class="hero-copy">
                A focused prediction interface using the top 15 important model features.
                Remaining model inputs use saved training-data defaults, mostly mode values, in the background.
            </div>
            <div class="hero-meta">
                <span class="hero-chip">+ Clinical history</span>
                <span class="hero-chip"># Encoded features</span>
                <span class="hero-chip">% Risk probability</span>
                <span class="hero-chip">-> Scaler + PCA + Logistic Regression</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    card_a, card_b, card_c, card_d = st.columns(4)
    with card_a:
        stat_card("Dataset Rows", f"{total_records:,}" if total_records else "N/A", "Source encounters")
    with card_b:
        stat_card("30-Day Readmits", f"{readmitted_30:,}" if readmitted_30 else "N/A", f"{readmission_rate:.1%} of rows")
    with card_c:
        stat_card("PCA Components", str(pca.n_components_), "Variance-preserving transform")
    with card_d:
        stat_card("Specialties", f"{specialty_count:,}" if specialty_count else "N/A", "Known specialty labels")

    st.write("")

    st.markdown('<div class="project-band">', unsafe_allow_html=True)
    info_a, info_b, info_c = st.columns(3)
    with info_a:
        info_tile(
            "+",
            "Project Goal",
            "Estimate 30-day readmission risk using encounter history, diagnosis context, and medication status.",
        )
    with info_b:
        info_tile(
            "#",
            "Encoding Logic",
            "Dropdown labels show the trained numeric code beside each readable category.",
        )
    with info_c:
        info_tile(
            "%",
            "Probability Output",
            "The final score is the model probability for readmission within 30 days.",
        )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Project pipeline and hidden defaults", expanded=False):
        pipe_a, pipe_b, pipe_c, pipe_d = st.columns(4)
        with pipe_a:
            pipeline_step("1", "Form Inputs", "15 high-signal fields are collected from the dashboard.")
        with pipe_b:
            pipeline_step("2", "Defaults", "26 hidden fields use source-data mode or median-style defaults.")
        with pipe_c:
            pipeline_step("3", "Transform", "Inputs are ordered, scaled, and passed through saved PCA.")
        with pipe_d:
            pipeline_step("4", "Predict", "Logistic Regression returns class and probability.")

    dashboard_heading(
        "Dataset Overview",
        "Readmission Patterns and Patient Mix",
        "Quick visual checks for class balance, patient age bands, and the most frequent specialties in the source dataset.",
    )
    overview_a, overview_b = st.columns(2)
    with overview_a:
        report_chart(
            "readmission_distribution.png",
            "Readmission Distribution",
            "Class balance across no readmission, readmission after 30 days, and readmission within 30 days.",
        )
    with overview_b:
        report_chart(
            "age_distribution.png",
            "Age Distribution",
            "Encounter counts by patient age bracket.",
        )
    report_chart(
        "top_specialties.png",
        "Top Medical Specialties",
        "Most common known specialties after excluding missing specialty labels.",
    )

    dashboard_heading(
        "Model Analysis",
        "Dimensionality Reduction and Classification Quality",
        "Saved notebook outputs for PCA variance, classifier discrimination, precision-recall behavior, and confusion matrix counts.",
    )
    model_a, model_b = st.columns(2)
    with model_a:
        report_chart(
            "pca_variance.png",
            "PCA Explained Variance",
            "Cumulative variance retained by principal components before classification.",
        )
    with model_b:
        report_chart(
            "confusion_matrix.png",
            "Confusion Matrix",
            "Actual versus predicted readmission classes on the evaluation split.",
        )
    model_c, model_d = st.columns(2)
    with model_c:
        report_chart(
            "roc_curve.png",
            "ROC Curve",
            "True-positive rate versus false-positive rate across classification thresholds.",
        )
    with model_d:
        report_chart(
            "pr_curve.png",
            "Precision-Recall Curve",
            "Precision and recall tradeoff for the readmission-positive class.",
        )

    dashboard_heading(
        "Prediction",
        "Patient-Level Readmission Estimate",
        "Enter the high-signal fields, then review the predicted class, risk score, and probability threshold.",
    )

    with st.form("prediction_form"):
        st.markdown(
            """
            <div class="panel-heading">
                <div class="panel-title">Patient Risk Inputs</div>
                <div class="panel-subtitle">Enter only the high-signal fields used by the dashboard.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        history_col, clinical_col, medication_col = st.columns(3)

        with history_col:
            section_header("Visit History", "Utilization and discharge context")

            field("Previous inpatient visits", "Earlier inpatient admissions for this patient.")
            number_inpatient_raw = numeric_input("Previous inpatient visits", 0)

            field("Previous emergency visits", "Emergency visits before this admission.")
            number_emergency_raw = numeric_input("Previous emergency visits", 0)

            field("Hospital stay duration", "Total days spent in hospital.")
            time_in_hospital_raw = numeric_input("Hospital stay duration", 4)

            field("Discharge disposition code", "Dataset discharge destination/status ID.")
            discharge_disposition_id_raw = numeric_input("Discharge disposition code", 1)

            field("Patient age group", "Age bracket at the time of admission.")
            age_group = st.selectbox(
                "Patient age group",
                list(AGE_MAPPING.keys()),
                index=list(AGE_MAPPING.values()).index(FEATURE_DEFAULTS["age"]),
                format_func=mapping_display(AGE_MAPPING),
                label_visibility="collapsed",
            )

        with clinical_col:
            section_header("Clinical Details", "Diagnoses, procedures, and medication count")

            field("Total diagnoses recorded", "Number of diagnoses listed for this encounter.")
            number_diagnoses_raw = numeric_input("Total diagnoses recorded", 8)

            field("Procedures performed", "Number of procedures during the encounter.")
            num_procedures_raw = numeric_input("Procedures performed", 1)

            field("Medications prescribed", "Total medications given or prescribed.")
            num_medications_raw = numeric_input("Medications prescribed", 16)

            field("Primary diagnosis code", "Original dataset diagnosis code, encoded after submit.")
            diag_1_raw = numeric_input(
                "Primary diagnosis code",
                default_label(label_encoders["diag_1"], FEATURE_DEFAULTS["diag_1"]),
            )

            field("Medical specialty", "Physician or department specialty from the trained encoder.")
            medical_specialty_raw = select_encoded_label(
                "Medical specialty",
                label_encoders["medical_specialty"],
                FEATURE_DEFAULTS["medical_specialty"],
            )

        with medication_col:
            section_header("Medication Status", "Diabetes treatment indicators")

            field("Insulin dosage status", "Whether insulin was steady, changed, or not used.")
            insulin = st.selectbox(
                "Insulin dosage status",
                list(MEDICATION_MAPPING.keys()),
                index=list(MEDICATION_MAPPING.values()).index(FEATURE_DEFAULTS["insulin"]),
                format_func=mapping_display(MEDICATION_MAPPING),
                label_visibility="collapsed",
            )

            field("Diabetes medication prescribed", "Whether any diabetes medication was prescribed.")
            diabetes_med = st.selectbox(
                "Diabetes medication prescribed",
                list(BINARY_MAPPING.keys()),
                index=list(BINARY_MAPPING.values()).index(FEATURE_DEFAULTS["diabetesMed"]),
                format_func=mapping_display(BINARY_MAPPING),
                label_visibility="collapsed",
            )

            field("Medication change during visit", "Ch means changed; No means unchanged.")
            change = st.selectbox(
                "Medication change during visit",
                list(CHANGE_MAPPING.keys()),
                index=list(CHANGE_MAPPING.values()).index(FEATURE_DEFAULTS["change"]),
                format_func=mapping_display(CHANGE_MAPPING),
                label_visibility="collapsed",
            )

            field("Metformin dosage status", "Metformin treatment status for this encounter.")
            metformin = st.selectbox(
                "Metformin dosage status",
                list(MEDICATION_MAPPING.keys()),
                index=list(MEDICATION_MAPPING.values()).index(FEATURE_DEFAULTS["metformin"]),
                format_func=mapping_display(MEDICATION_MAPPING),
                label_visibility="collapsed",
            )

            field("Glipizide dosage status", "Glipizide treatment status for this encounter.")
            glipizide = st.selectbox(
                "Glipizide dosage status",
                list(MEDICATION_MAPPING.keys()),
                index=list(MEDICATION_MAPPING.values()).index(FEATURE_DEFAULTS["glipizide"]),
                format_func=mapping_display(MEDICATION_MAPPING),
                label_visibility="collapsed",
            )

        st.write("")
        submitted = st.form_submit_button("Run Readmission Prediction", use_container_width=True)

    number_inpatient = to_int(number_inpatient_raw, 0, 0, 50)
    number_emergency = to_int(number_emergency_raw, 0, 0, 50)
    time_in_hospital = to_int(time_in_hospital_raw, 4, 1, 14)
    discharge_disposition_id = to_int(discharge_disposition_id_raw, 1, 1, 30)
    number_diagnoses = to_int(number_diagnoses_raw, 8, 1, 20)
    num_procedures = to_int(num_procedures_raw, 1, 0, 10)
    num_medications = to_int(num_medications_raw, 16, 0, 100)
    diag_1 = encode_with_label_encoder(
        diag_1_raw,
        label_encoders["diag_1"],
        FEATURE_DEFAULTS["diag_1"],
    )
    medical_specialty = encode_with_label_encoder(
        medical_specialty_raw,
        label_encoders["medical_specialty"],
        FEATURE_DEFAULTS["medical_specialty"],
    )

    input_values = {
        "number_inpatient": number_inpatient,
        "discharge_disposition_id": discharge_disposition_id,
        "number_diagnoses": number_diagnoses,
        "insulin": MEDICATION_MAPPING[insulin],
        "age": AGE_MAPPING[age_group],
        "number_emergency": number_emergency,
        "time_in_hospital": time_in_hospital,
        "diabetesMed": BINARY_MAPPING[diabetes_med],
        "change": CHANGE_MAPPING[change],
        "metformin": MEDICATION_MAPPING[metformin],
        "medical_specialty": medical_specialty,
        "num_procedures": num_procedures,
        "glipizide": MEDICATION_MAPPING[glipizide],
        "diag_1": diag_1,
        "num_medications": num_medications,
    }

    input_df = build_feature_frame(input_values, feature_columns)

    if submitted:
        try:
            prediction, probability = predict_readmission(input_df, scaler, pca, model)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

        st.write("")
        result_col, probability_col = st.columns([1.25, 1])
        with result_col:
            if prediction == 1:
                st.markdown('<div class="result-card risk-high">', unsafe_allow_html=True)
                st.error("High readmission risk within 30 days")
                st.caption("The predicted probability is at or above the 50% model threshold.")
            else:
                st.markdown('<div class="result-card risk-low">', unsafe_allow_html=True)
                st.success("Lower readmission risk within 30 days")
                st.caption("The predicted probability is below the 50% model threshold.")
            st.markdown("</div>", unsafe_allow_html=True)
        with probability_col:
            prediction_summary(probability)

        with st.expander("Model input details"):
            st.caption("Visible fields are user-entered. Remaining columns use saved default values.")
            st.dataframe(input_df, use_container_width=True)


if __name__ == "__main__":
    main()
