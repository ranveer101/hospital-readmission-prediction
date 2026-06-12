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
DATA_PATH    = PROJECT_ROOT / "data" / "diabetic_data.csv"
CLEANED_X_PATH = PROJECT_ROOT / "notebooks" / "cleaned_X.pkl"
CLEANED_Y_PATH = PROJECT_ROOT / "notebooks" / "cleaned_y.pkl"
REPORTS_DIR  = PROJECT_ROOT / "reports"

# Palette kept for probability bar colours
_ROSE  = "#f43f5e"
_GREEN = "#22c55e"

# ─────────────────────────────────────────────────────────────────────────────
# CSS  (injected once)
# ─────────────────────────────────────────────────────────────────────────────
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* ── tokens ─────────────────────────────────────── */
:root {
  --bg:        #0e1117;
  --bg2:       #161b27;
  --bg3:       #1c2333;
  --border:    #252d3d;
  --border2:   #2e3a50;
  --indigo:    #6366f1;
  --indigo-lo: rgba(99,102,241,.12);
  --indigo-md: rgba(99,102,241,.22);
  --ink:       #e8eaf0;
  --ink2:      #9ba3b8;
  --ink3:      #5a6478;
  --rose:      #f43f5e;
  --rose-lo:   rgba(244,63,94,.1);
  --green:     #22c55e;
  --green-lo:  rgba(34,197,94,.1);
  --amber:     #f59e0b;
  --sans: 'Inter', system-ui, sans-serif;
  --mono: 'JetBrains Mono', monospace;
}

/* ── base ───────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp {
  background: var(--bg) !important;
  color: var(--ink) !important;
  font-family: var(--sans) !important;
}
.block-container {
  max-width: 1260px !important;
  padding: 1.6rem 2.2rem 3rem !important;
}
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer { display: none !important; }

div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] span {
  color: var(--ink2) !important;
  font-family: var(--sans) !important;
}

/* ── hero ───────────────────────────────────────── */
.hero {
  position: relative;
  overflow: hidden;
  background: linear-gradient(120deg, #0d1224 0%, #111827 60%, #0f1a2e 100%);
  border: 1px solid var(--border2);
  border-radius: 18px;
  padding: 2.6rem 3rem 2.2rem;
  margin-bottom: 0.2rem;
}
.hero::before {
  content: '';
  position: absolute;
  top: -100px; right: -80px;
  width: 420px; height: 420px;
  background: radial-gradient(circle, rgba(99,102,241,.18) 0%, transparent 65%);
  pointer-events: none;
}
.hero::after {
  content: '';
  position: absolute;
  bottom: -120px; left: 5%;
  width: 320px; height: 320px;
  background: radial-gradient(circle, rgba(34,197,94,.07) 0%, transparent 65%);
  pointer-events: none;
}
.hero-badge {
  display: inline-flex;
  align-items: center;
  gap: .5rem;
  background: var(--indigo-lo);
  border: 1px solid var(--indigo);
  border-radius: 999px;
  padding: .28rem .8rem;
  font-family: var(--mono);
  font-size: .68rem;
  font-weight: 600;
  color: #a5b4fc;
  letter-spacing: .07em;
  text-transform: uppercase;
  margin-bottom: 1.1rem;
}
.hero-dot {
  width: 6px; height: 6px;
  background: var(--indigo);
  border-radius: 50%;
  box-shadow: 0 0 8px var(--indigo);
  animation: blink 2.2s ease-in-out infinite;
}
@keyframes blink {
  0%,100% { opacity:1; }
  50%      { opacity:.25; }
}
.hero-title {
  font-size: 2.6rem;
  font-weight: 800;
  line-height: 1.08;
  letter-spacing: -.03em;
  color: #f0f2f8;
  margin-bottom: .6rem;
}
.hero-title em {
  font-style: normal;
  background: linear-gradient(100deg, #818cf8 0%, #a78bfa 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.hero-sub {
  font-size: .97rem;
  color: var(--ink2);
  line-height: 1.55;
  max-width: 580px;
  margin-bottom: 1.5rem;
}
.hero-tags { display: flex; flex-wrap: wrap; gap: .45rem; }
.hero-tag {
  background: rgba(255,255,255,.04);
  border: 1px solid var(--border2);
  border-radius: 6px;
  padding: .26rem .65rem;
  font-family: var(--mono);
  font-size: .68rem;
  color: var(--ink3);
  letter-spacing: .03em;
}

/* ── stat cards ─────────────────────────────────── */
.stat-card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.3rem 1.4rem;
  position: relative;
  overflow: hidden;
  transition: border-color .2s, transform .2s;
}
.stat-card:hover { border-color: var(--indigo); transform: translateY(-3px); }
.stat-card::after {
  content: '';
  position: absolute;
  inset: 0 0 auto 0;
  height: 2px;
  background: linear-gradient(90deg, var(--indigo), transparent 70%);
  opacity: .5;
}
.stat-ico  { font-size: 1.2rem; margin-bottom: .55rem; }
.stat-lbl  {
  font-family: var(--mono);
  font-size: .64rem;
  font-weight: 600;
  letter-spacing: .12em;
  text-transform: uppercase;
  color: var(--ink3);
  margin-bottom: .25rem;
}
.stat-val  {
  font-family: var(--mono);
  font-size: 2rem;
  font-weight: 700;
  color: #f0f2f8;
  letter-spacing: -.025em;
  line-height: 1;
}
.stat-sub  { font-size: .76rem; color: var(--ink3); margin-top: .3rem; }

/* ── info tiles ─────────────────────────────────── */
.tile {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.2rem 1.3rem;
  display: flex;
  gap: .9rem;
  align-items: flex-start;
  transition: border-color .2s;
}
.tile:hover { border-color: var(--border2); }
.tile-ico {
  flex-shrink: 0;
  width: 2.1rem; height: 2.1rem;
  display: grid; place-items: center;
  border-radius: 8px;
  background: var(--indigo-lo);
  border: 1px solid rgba(99,102,241,.3);
  color: #a5b4fc;
  font-weight: 700;
  font-family: var(--mono);
  font-size: .9rem;
}
.tile-ttl { font-size: .88rem; font-weight: 700; color: var(--ink); margin-bottom: .2rem; }
.tile-txt { font-size: .76rem; color: var(--ink2); line-height: 1.4; }

/* ── pipeline ───────────────────────────────────── */
.pipe {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: .9rem 1rem;
  display: flex; gap: .75rem; align-items: flex-start;
}
.pipe-num {
  flex-shrink: 0;
  width: 1.7rem; height: 1.7rem;
  display: grid; place-items: center;
  border-radius: 50%;
  background: var(--indigo-lo);
  border: 1px solid rgba(99,102,241,.35);
  color: #a5b4fc;
  font-family: var(--mono);
  font-size: .72rem;
  font-weight: 700;
}
.pipe-ttl { font-size: .84rem; font-weight: 700; color: var(--ink); }
.pipe-txt { font-size: .73rem; color: var(--ink2); line-height: 1.35; margin-top: .12rem; }

/* ── section headings ───────────────────────────── */
.sh {
  margin: 2.2rem 0 1.2rem;
}
.sh-eye {
  font-family: var(--mono);
  font-size: .65rem;
  font-weight: 700;
  letter-spacing: .15em;
  text-transform: uppercase;
  color: #818cf8;
  margin-bottom: .3rem;
}
.sh-ttl {
  font-size: 1.42rem;
  font-weight: 800;
  color: #f0f2f8;
  letter-spacing: -.02em;
}
.sh-txt {
  font-size: .85rem;
  color: var(--ink2);
  line-height: 1.5;
  max-width: 800px;
  margin-top: .25rem;
}
.sh-rule {
  border: none;
  border-top: 1px solid var(--border);
  margin: 1rem 0 1.3rem;
}

/* ── chart containers ───────────────────────────── */
.ch-head {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-bottom: none;
  border-radius: 12px 12px 0 0;
  padding: .85rem 1.1rem .6rem;
}
.ch-ttl  { font-size: .9rem; font-weight: 700; color: var(--ink); }
.ch-txt  { font-size: .73rem; color: var(--ink3); margin-top: .12rem; }
.ch-miss {
  background: var(--bg3);
  border: 1px dashed var(--border2);
  border-radius: 0 0 12px 12px;
  padding: 2.5rem 1.5rem;
  text-align: center;
  min-height: 180px;
  display: grid; align-content: center;
  margin-bottom: 1rem;
}
.ch-miss-ttl { font-size: .84rem; font-weight: 700; color: var(--ink2); }
.ch-miss-txt { font-size: .73rem; color: var(--ink3); margin-top: .2rem; }
div[data-testid="stImage"] {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  border-top: none !important;
  border-radius: 0 0 12px 12px !important;
  padding: .5rem .7rem .75rem !important;
  margin-bottom: 1rem !important;
}
div[data-testid="stImage"] img { border-radius: 6px; width: 100%; }

/* ── form ───────────────────────────────────────── */
div[data-testid="stForm"] {
  background: var(--bg2) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 18px !important;
  padding: 2rem 2.2rem 2.2rem !important;
}
.fhd { border-bottom: 1px solid var(--border); padding-bottom: 1.2rem; margin-bottom: 1.5rem; }
.fhd-ttl { font-size: 1.2rem; font-weight: 800; color: #f0f2f8; letter-spacing: -.01em; }
.fhd-sub { font-size: .82rem; color: var(--ink2); margin-top: .18rem; }

/* ── column section strips ──────────────────────── */
.col-strip {
  background: linear-gradient(90deg, var(--indigo-lo), transparent);
  border-left: 3px solid var(--indigo);
  border-radius: 0 8px 8px 0;
  padding: .6rem .9rem;
  margin-bottom: 1.3rem;
}
.col-strip-ttl { font-size: .88rem; font-weight: 700; color: #a5b4fc; }
.col-strip-sub { font-size: .7rem; color: var(--ink3); margin-top: .06rem; }

/* ── field labels ───────────────────────────────── */
.fl { margin: .65rem 0 .18rem; }
.fl-ttl { font-size: .8rem; font-weight: 600; color: var(--ink); }
.fl-sub { font-size: .7rem; color: var(--ink3); line-height: 1.3; margin-top: .05rem; }

/* ── hide streamlit widget labels ───────────────── */
div[data-testid="stWidgetLabel"] { display: none !important; }
div[data-testid="stTextInput"],
div[data-testid="stSelectbox"]   { margin-bottom: .05rem; }

/* ── inputs ─────────────────────────────────────── */
div[data-baseweb="input"],
div[data-baseweb="select"] > div {
  background: var(--bg) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 8px !important;
  min-height: 42px !important;
  transition: border-color .15s, box-shadow .15s;
}
div[data-baseweb="input"]:focus-within,
div[data-baseweb="select"] > div:focus-within {
  border-color: var(--indigo) !important;
  box-shadow: 0 0 0 3px var(--indigo-lo) !important;
}
input,
textarea,
div[data-testid="stTextInput"] input,
div[data-baseweb="input"] input {
  background: var(--bg) !important;
  color: #f0f2f8 !important;
  font-family: var(--mono) !important;
  font-size: .84rem !important;
  font-weight: 500 !important;
  caret-color: var(--indigo) !important;
  -webkit-text-fill-color: #f0f2f8 !important;
  box-shadow: inset 0 0 0 1000px var(--bg) !important;
  opacity: 1 !important;
}
/* select text */
div[data-testid="stSelectbox"] *,
div[data-baseweb="select"] *,
div[data-baseweb="select"] span,
div[data-baseweb="select"] input {
  color: #f0f2f8 !important;
  -webkit-text-fill-color: #f0f2f8 !important;
  font-family: var(--mono) !important;
  font-size: .8rem !important;
  font-weight: 500 !important;
  opacity: 1 !important;
}
div[data-baseweb="select"] svg { fill: var(--ink3) !important; }
div[data-baseweb="select"] > div {
  height: 42px !important;
  align-items: center !important;
  background: var(--bg) !important;
}
/* dropdown list */
div[data-baseweb="popover"],
div[data-baseweb="popover"] * {
  background: var(--bg3) !important;
  color: #f0f2f8 !important;
  -webkit-text-fill-color: #f0f2f8 !important;
  border-color: var(--border2) !important;
  font-family: var(--mono) !important;
  font-size: .8rem !important;
}
ul[role="listbox"] li { background: var(--bg3) !important; }
ul[role="listbox"] li:hover { background: var(--indigo-lo) !important; }

/* ── submit button ──────────────────────────────── */
.stButton > button {
  background: var(--indigo) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 10px !important;
  min-height: 3rem !important;
  font-weight: 700 !important;
  font-family: var(--sans) !important;
  font-size: .94rem !important;
  letter-spacing: .01em !important;
  box-shadow: 0 6px 20px rgba(99,102,241,.35) !important;
  transition: all .2s !important;
}
.stButton > button:hover {
  background: #4f46e5 !important;
  box-shadow: 0 10px 28px rgba(99,102,241,.48) !important;
  transform: translateY(-1px) !important;
}

/* ── result panels ──────────────────────────────── */
.res {
  border-radius: 14px;
  padding: 1.5rem 1.6rem;
  border: 1px solid;
  display: flex; flex-direction: column; gap: .55rem;
}
.res-hi { background: var(--rose-lo);  border-color: var(--rose); }
.res-lo { background: var(--green-lo); border-color: var(--green); }
.res-ico { font-size: 1.7rem; }
.res-verdict { font-size: 1.06rem; font-weight: 800; letter-spacing: -.01em; }
.res-hi .res-verdict { color: var(--rose); }
.res-lo .res-verdict { color: var(--green); }
.res-cap { font-size: .78rem; color: var(--ink2); line-height: 1.45; }

/* ── probability card ───────────────────────────── */
.prob-card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.5rem 1.6rem;
}
.prob-eye {
  font-family: var(--mono);
  font-size: .63rem;
  font-weight: 700;
  letter-spacing: .12em;
  text-transform: uppercase;
  color: var(--ink3);
  margin-bottom: .4rem;
}
.prob-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 1.1rem;
}
.prob-val {
  font-family: var(--mono);
  font-size: 2.8rem;
  font-weight: 700;
  letter-spacing: -.035em;
  line-height: 1;
}
.prob-thr {
  font-family: var(--mono);
  font-size: .68rem;
  color: var(--ink3);
  text-align: right;
  line-height: 1.4;
}
.prob-track {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 999px;
  height: 10px;
  overflow: hidden;
}
.prob-fill {
  height: 100%;
  border-radius: 999px;
  transition: width .7s cubic-bezier(.34,1.4,.64,1);
}
.prob-scale {
  display: flex;
  justify-content: space-between;
  font-family: var(--mono);
  font-size: .6rem;
  color: var(--ink3);
  margin-top: .4rem;
}

/* ── expander ───────────────────────────────────── */
div[data-testid="stExpander"] {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}
div[data-testid="stExpander"] summary {
  color: var(--ink2) !important;
  font-weight: 600 !important;
  font-size: .84rem !important;
}

/* ── scrollbar ──────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--ink3); }

/* ── spacing helpers ─────────────────────────────── */
.g-sm { margin-top: .6rem; }
.g-md { margin-top: 1.2rem; }
.g-lg { margin-top: 2rem; }
</style>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    scaler, pca, model = load_model_artifacts()
    label_encoders = load_label_encoders()
    return scaler, pca, model, label_encoders


@st.cache_data(show_spinner=False)
def load_dataset_overview():
    return pd.read_csv(DATA_PATH, usecols=["readmitted", "age", "medical_specialty"])


@st.cache_data(show_spinner=False)
def load_cleaned_model_data():
    return joblib.load(CLEANED_X_PATH), joblib.load(CLEANED_Y_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# UI component helpers
# ─────────────────────────────────────────────────────────────────────────────
def field(title, desc):
    st.markdown(
        f'<div class="fl"><div class="fl-ttl">{title}</div>'
        f'<div class="fl-sub">{desc}</div></div>',
        unsafe_allow_html=True,
    )


def numeric_input(label, default):
    return st.text_input(label, value=str(default), label_visibility="collapsed")


def to_int(value, fallback, minimum, maximum):
    return clamp_int(value, fallback, minimum, maximum)


def stat_card(ico, lbl, val, sub):
    st.markdown(
        f'<div class="stat-card"><div class="stat-ico">{ico}</div>'
        f'<div class="stat-lbl">{lbl}</div><div class="stat-val">{val}</div>'
        f'<div class="stat-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def info_tile(sym, ttl, txt):
    st.markdown(
        f'<div class="tile"><div class="tile-ico">{sym}</div>'
        f'<div><div class="tile-ttl">{ttl}</div>'
        f'<div class="tile-txt">{txt}</div></div></div>',
        unsafe_allow_html=True,
    )


def pipeline_step(num, ttl, txt):
    st.markdown(
        f'<div class="pipe"><div class="pipe-num">{num}</div>'
        f'<div><div class="pipe-ttl">{ttl}</div>'
        f'<div class="pipe-txt">{txt}</div></div></div>',
        unsafe_allow_html=True,
    )


def section_heading(eye, ttl, txt):
    st.markdown(
        f'<div class="sh"><div class="sh-eye">{eye}</div>'
        f'<div class="sh-ttl">{ttl}</div>'
        f'<div class="sh-txt">{txt}</div></div>'
        f'<hr class="sh-rule">',
        unsafe_allow_html=True,
    )


def col_strip(ttl, sub):
    st.markdown(
        f'<div class="col-strip"><div class="col-strip-ttl">{ttl}</div>'
        f'<div class="col-strip-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def chart_block(filename, ttl, txt):
    st.markdown(
        f'<div class="ch-head"><div class="ch-ttl">{ttl}</div>'
        f'<div class="ch-txt">{txt}</div></div>',
        unsafe_allow_html=True,
    )
    path = REPORTS_DIR / filename
    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.markdown(
            f'<div class="ch-miss">'
            f'<div class="ch-miss-ttl">{ttl}</div>'
            f'<div class="ch-miss-txt">File not found: reports/{filename}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def probability_card(probability):
    safe  = max(0.0, min(1.0, probability))
    color = _ROSE if safe >= 0.5 else _GREEN
    glow  = "rgba(244,63,94,.35)" if safe >= 0.5 else "rgba(34,197,94,.35)"
    st.markdown(
        f'<div class="prob-card">'
        f'<div class="prob-eye">Readmission Probability Score</div>'
        f'<div class="prob-row">'
        f'  <span class="prob-val" style="color:{color}">{safe:.1%}</span>'
        f'  <span class="prob-thr">Decision<br>threshold: 50%</span>'
        f'</div>'
        f'<div class="prob-track">'
        f'  <div class="prob-fill" style="width:{safe*100:.1f}%;background:{color};'
        f'box-shadow:0 0 12px {glow};"></div>'
        f'</div>'
        f'<div class="prob-scale">'
        f'  <span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def default_label(encoder, encoded_value):
    try:
        return str(encoder.inverse_transform([encoded_value])[0])
    except Exception:
        return str(encoder.classes_[0])


def mapping_display(mapping):
    return lambda opt: f"{opt}  ({mapping[opt]})"


def select_encoded_label(label, encoder, default_encoded):
    options = [str(v) for v in encoder.classes_]
    default = default_label(encoder, default_encoded)
    index   = options.index(default) if default in options else 0
    return st.selectbox(
        label, options, index=index,
        format_func=lambda o: (
            f"{o}  [{int(encoder.transform([o])[0])}]"
            if o in encoder.classes_ else o
        ),
        label_visibility="collapsed",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Readmission Risk · Clinical ML",
        page_icon="🏥",
        layout="wide",
    )
    st.markdown(_CSS, unsafe_allow_html=True)

    # Load model artifacts ────────────────────────────────────────────────────
    try:
        scaler, pca, model, label_encoders = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Model file missing: {exc.filename}")
        st.stop()
    except Exception as exc:
        st.error(f"Could not load model artifacts: {exc}")
        st.stop()

    feature_columns = get_feature_columns(scaler)

    # Dataset stats ───────────────────────────────────────────────────────────
    try:
        ov = load_dataset_overview()
        total_records    = len(ov)
        readmitted_30    = int((ov["readmitted"] == "<30").sum())
        readmission_rate = readmitted_30 / total_records if total_records else 0
        specialty_count  = int(ov["medical_specialty"].replace("?", pd.NA).dropna().nunique())
    except Exception:
        total_records = readmitted_30 = readmission_rate = specialty_count = 0

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-badge">
            <span class="hero-dot"></span>
            Clinical ML · Live
          </div>
          <div class="hero-title">
            Hospital Readmission<br><em>Risk Prediction</em>
          </div>
          <div class="hero-sub">
            Precision risk scoring powered by the 15 highest-signal clinical features.
            All remaining model inputs are resolved automatically from training-set defaults.
          </div>
          <div class="hero-tags">
            <span class="hero-tag">Scaler → PCA → Logistic Regression</span>
            <span class="hero-tag">15 active features</span>
            <span class="hero-tag">30-day readmission window</span>
            <span class="hero-tag">Label-encoded categories</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="g-md"></div>', unsafe_allow_html=True)

    # ── Stat row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("🗂", "Dataset Rows",
                  f"{total_records:,}" if total_records else "N/A",
                  "Source patient encounters")
    with c2:
        stat_card("⚡", "30-Day Readmits",
                  f"{readmitted_30:,}" if readmitted_30 else "N/A",
                  f"{readmission_rate:.1%} of all records")
    with c3:
        stat_card("📐", "PCA Components",
                  str(pca.n_components_),
                  "Variance-preserving axes")
    with c4:
        stat_card("🏥", "Specialties",
                  f"{specialty_count:,}" if specialty_count else "N/A",
                  "Known department labels")

    st.markdown('<div class="g-md"></div>', unsafe_allow_html=True)

    # ── Info tiles ────────────────────────────────────────────────────────────
    t1, t2, t3 = st.columns(3)
    with t1:
        info_tile("▲", "Project Goal",
                  "Estimate 30-day readmission risk from encounter history, diagnosis context, and medication status.")
    with t2:
        info_tile("#", "Encoding Logic",
                  "Dropdowns show the human-readable label alongside its trained numeric code in brackets.")
    with t3:
        info_tile("%", "Probability Output",
                  "The final score is the model's calibrated probability for readmission within 30 days.")

    # ── Pipeline expander ─────────────────────────────────────────────────────
    with st.expander("Pipeline & hidden defaults", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            pipeline_step("1", "Collect", "15 high-signal fields captured from the form.")
        with p2:
            pipeline_step("2", "Fill", "26 background fields use training-set mode/median defaults.")
        with p3:
            pipeline_step("3", "Transform", "Feature matrix is scaled then projected via saved PCA.")
        with p4:
            pipeline_step("4", "Predict", "Logistic Regression returns class label and probability.")

    # ── Dataset overview ──────────────────────────────────────────────────────
    section_heading(
        "Dataset Overview",
        "Readmission Patterns & Patient Mix",
        "Visual checks for class balance, patient age bands, and the most frequent medical specialties in the source data.",
    )
    ov1, ov2 = st.columns(2)
    with ov1:
        chart_block("readmission_distribution.png", "Readmission Distribution",
                    "Class balance across no readmission, >30 days, and <30 days.")
    with ov2:
        chart_block("age_distribution.png", "Age Distribution",
                    "Encounter volume by patient age bracket.")
    chart_block("top_specialties.png", "Top Medical Specialties",
                "Most common known specialties after filtering missing labels.")

    # ── Model analysis ────────────────────────────────────────────────────────
    section_heading(
        "Model Analysis",
        "Dimensionality Reduction & Classification Quality",
        "Saved outputs for PCA variance, ROC discrimination, precision-recall tradeoff, and confusion matrix breakdown.",
    )
    m1, m2 = st.columns(2)
    with m1:
        chart_block("pca_variance.png", "PCA Explained Variance",
                    "Cumulative variance retained across principal components.")
    with m2:
        chart_block("confusion_matrix.png", "Confusion Matrix",
                    "Actual vs. predicted readmission classes on the evaluation split.")
    m3, m4 = st.columns(2)
    with m3:
        chart_block("roc_curve.png", "ROC Curve",
                    "True-positive rate vs. false-positive rate across thresholds.")
    with m4:
        chart_block("pr_curve.png", "Precision-Recall Curve",
                    "Precision and recall tradeoff for the readmission-positive class.")

    # ── Prediction form ───────────────────────────────────────────────────────
    section_heading(
        "Prediction",
        "Patient-Level Readmission Estimate",
        "Fill in the 15 high-signal fields and run the model to get a risk class and probability score.",
    )

    with st.form("prediction_form"):
        st.markdown(
            '<div class="fhd">'
            '<div class="fhd-ttl">Patient Risk Inputs</div>'
            '<div class="fhd-sub">Enter the 15 high-signal fields. All other model inputs resolve automatically.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        hist_col, clin_col, med_col = st.columns(3)

        # Visit history ───────────────────────────────────────────────────────
        with hist_col:
            col_strip("Visit History", "Utilization & discharge context")

            field("Previous inpatient visits", "Prior inpatient admissions for this patient.")
            number_inpatient_raw = numeric_input("number_inpatient", 0)

            field("Previous emergency visits", "Emergency visits before this admission.")
            number_emergency_raw = numeric_input("number_emergency", 0)

            field("Hospital stay (days)", "Total days admitted during this encounter.")
            time_in_hospital_raw = numeric_input("time_in_hospital", 4)

            field("Discharge disposition code", "Discharge destination/status dataset ID.")
            discharge_disposition_id_raw = numeric_input("discharge_disposition_id", 1)

            field("Patient age group", "Age bracket at time of admission.")
            age_group = st.selectbox(
                "age_group",
                list(AGE_MAPPING.keys()),
                index=list(AGE_MAPPING.values()).index(FEATURE_DEFAULTS["age"]),
                format_func=mapping_display(AGE_MAPPING),
                label_visibility="collapsed",
            )

        # Clinical details ────────────────────────────────────────────────────
        with clin_col:
            col_strip("Clinical Details", "Diagnoses, procedures & medication count")

            field("Total diagnoses recorded", "Number of diagnoses listed for this encounter.")
            number_diagnoses_raw = numeric_input("number_diagnoses", 8)

            field("Procedures performed", "Number of procedures during the encounter.")
            num_procedures_raw = numeric_input("num_procedures", 1)

            field("Medications prescribed", "Total medications given or prescribed.")
            num_medications_raw = numeric_input("num_medications", 16)

            field("Primary diagnosis code", "ICD code from source dataset, encoded on submit.")
            diag_1_raw = numeric_input(
                "diag_1",
                default_label(label_encoders["diag_1"], FEATURE_DEFAULTS["diag_1"]),
            )

            field("Medical specialty", "Physician/department specialty from trained encoder.")
            medical_specialty_raw = select_encoded_label(
                "medical_specialty",
                label_encoders["medical_specialty"],
                FEATURE_DEFAULTS["medical_specialty"],
            )

        # Medication status ────────────────────────────────────────────────────
        with med_col:
            col_strip("Medication Status", "Diabetes treatment indicators")

            field("Insulin dosage status", "Steady, changed, up, down, or not used.")
            insulin = st.selectbox(
                "insulin",
                list(MEDICATION_MAPPING.keys()),
                index=list(MEDICATION_MAPPING.values()).index(FEATURE_DEFAULTS["insulin"]),
                format_func=mapping_display(MEDICATION_MAPPING),
                label_visibility="collapsed",
            )

            field("Diabetes medication prescribed", "Any diabetes medication during this visit.")
            diabetes_med = st.selectbox(
                "diabetesMed",
                list(BINARY_MAPPING.keys()),
                index=list(BINARY_MAPPING.values()).index(FEATURE_DEFAULTS["diabetesMed"]),
                format_func=mapping_display(BINARY_MAPPING),
                label_visibility="collapsed",
            )

            field("Medication change during visit", "Ch = changed; No = unchanged.")
            change = st.selectbox(
                "change",
                list(CHANGE_MAPPING.keys()),
                index=list(CHANGE_MAPPING.values()).index(FEATURE_DEFAULTS["change"]),
                format_func=mapping_display(CHANGE_MAPPING),
                label_visibility="collapsed",
            )

            field("Metformin dosage status", "Metformin treatment status this encounter.")
            metformin = st.selectbox(
                "metformin",
                list(MEDICATION_MAPPING.keys()),
                index=list(MEDICATION_MAPPING.values()).index(FEATURE_DEFAULTS["metformin"]),
                format_func=mapping_display(MEDICATION_MAPPING),
                label_visibility="collapsed",
            )

            field("Glipizide dosage status", "Glipizide treatment status this encounter.")
            glipizide = st.selectbox(
                "glipizide",
                list(MEDICATION_MAPPING.keys()),
                index=list(MEDICATION_MAPPING.values()).index(FEATURE_DEFAULTS["glipizide"]),
                format_func=mapping_display(MEDICATION_MAPPING),
                label_visibility="collapsed",
            )

        st.markdown('<div class="g-md"></div>', unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "▶  Run Readmission Prediction",
            use_container_width=True,
        )

    # ── Coerce inputs ─────────────────────────────────────────────────────────
    number_inpatient         = to_int(number_inpatient_raw, 0, 0, 50)
    number_emergency         = to_int(number_emergency_raw, 0, 0, 50)
    time_in_hospital         = to_int(time_in_hospital_raw, 4, 1, 14)
    discharge_disposition_id = to_int(discharge_disposition_id_raw, 1, 1, 30)
    number_diagnoses         = to_int(number_diagnoses_raw, 8, 1, 20)
    num_procedures           = to_int(num_procedures_raw, 1, 0, 10)
    num_medications          = to_int(num_medications_raw, 16, 0, 100)
    diag_1 = encode_with_label_encoder(
        diag_1_raw, label_encoders["diag_1"], FEATURE_DEFAULTS["diag_1"]
    )
    medical_specialty = encode_with_label_encoder(
        medical_specialty_raw,
        label_encoders["medical_specialty"],
        FEATURE_DEFAULTS["medical_specialty"],
    )

    input_values = {
        "number_inpatient":         number_inpatient,
        "discharge_disposition_id": discharge_disposition_id,
        "number_diagnoses":         number_diagnoses,
        "insulin":                  MEDICATION_MAPPING[insulin],
        "age":                      AGE_MAPPING[age_group],
        "number_emergency":         number_emergency,
        "time_in_hospital":         time_in_hospital,
        "diabetesMed":              BINARY_MAPPING[diabetes_med],
        "change":                   CHANGE_MAPPING[change],
        "metformin":                MEDICATION_MAPPING[metformin],
        "medical_specialty":        medical_specialty,
        "num_procedures":           num_procedures,
        "glipizide":                MEDICATION_MAPPING[glipizide],
        "diag_1":                   diag_1,
        "num_medications":          num_medications,
    }

    input_df = build_feature_frame(input_values, feature_columns)

    # ── Result display ────────────────────────────────────────────────────────
    if submitted:
        try:
            prediction, probability = predict_readmission(input_df, scaler, pca, model)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

        st.markdown('<div class="g-md"></div>', unsafe_allow_html=True)
        res_col, gauge_col = st.columns([1.3, 1])

        with res_col:
            if prediction == 1:
                st.markdown(
                    '<div class="res res-hi">'
                    '<div class="res-ico">⚠️</div>'
                    '<div class="res-verdict">High Readmission Risk Within 30 Days</div>'
                    '<div class="res-cap">The predicted probability meets or exceeds the 50% decision threshold. '
                    'Consider enhanced discharge planning and targeted follow-up interventions.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="res res-lo">'
                    '<div class="res-ico">✅</div>'
                    '<div class="res-verdict">Lower Readmission Risk Within 30 Days</div>'
                    '<div class="res-cap">The predicted probability falls below the 50% decision threshold. '
                    'Standard discharge protocol is indicated based on this prediction.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

        with gauge_col:
            probability_card(probability)

        with st.expander("Model input details"):
            st.caption("Shown fields are user-entered. All other columns use saved training defaults.")
            st.dataframe(input_df, use_container_width=True)


if __name__ == "__main__":
    main()