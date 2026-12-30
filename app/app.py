import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Loan Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "loan_approval_model.pkl"

DATA_PATHS = [
    BASE_DIR / "data" / "processed" / "loan_approval_cleaned.csv",
    BASE_DIR / "data" / "raw" / "loan_approval_dataset.csv"
]

# =====================================================
# 2. CUSTOM CSS - MODERN WHITE & ORANGE BANKING THEME
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --li-bg: #FFFFFF;
    --li-surface: #F9FAFB;
    --li-surface-hover: #F3F4F6;
    --li-border: #E5E7EB;
    --li-border-subtle: #F0F1F3;
    --li-ink: #14171A;
    --li-ink-secondary: #4B5563;
    --li-ink-muted: #6B7280;
    --li-orange: #E07210;
    --li-orange-bright: #F28C28;
    --li-orange-hover: #C25E0A;
    --li-orange-soft: #FFF7F0;
    --li-orange-border: #FFD8B5;
    --li-success: #15803D;
    --li-success-soft: #F0FDF4;
    --li-success-border: #BBF7D0;
    --li-danger: #B91C1C;
    --li-danger-soft: #FEF2F2;
    --li-danger-border: #FECACA;
    --li-warn: #B45309;
    --li-warn-soft: #FFFBEB;
    --li-radius: 12px;
    --li-radius-sm: 8px;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background-color: var(--li-bg) !important;
    color: var(--li-ink) !important;
}

/* Completely remove sidebar and Streamlit chrome */
section[data-testid="stSidebar"],
button[data-testid="stSidebarCollapsedControl"],
div[data-testid="collapsedControl"],
#MainMenu,
footer,
div[data-testid="stToolbar"],
div[data-testid="stDecoration"] {
    display: none !important;
    visibility: hidden !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: hidden !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1280px !important;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
}

h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--li-ink) !important;
    letter-spacing: -0.025em !important;
    font-weight: 700 !important;
}

p, label, span {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Clean Top Brand Bar */
.li-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 1.25rem 0;
    border-bottom: 1px solid var(--li-border);
    margin-bottom: 0.75rem;
    gap: 1rem;
    flex-wrap: wrap;
}

.li-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.li-brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: var(--li-orange);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.li-brand-name {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--li-ink);
    line-height: 1.2;
}

.li-topbar-meta {
    font-size: 0.8125rem;
    color: var(--li-ink-muted);
    font-weight: 500;
}

/* Horizontal Navigation Tabs */
div[data-testid="stTabs"] {
    margin-top: 0;
}

div[data-testid="stTabs"] > div[role="tablist"] {
    gap: 2rem;
    border-bottom: 1px solid var(--li-border);
    background-color: #FFFFFF;
    padding: 0;
    overflow-x: auto;
    scrollbar-width: none;
}

div[data-testid="stTabs"] > div[role="tablist"]::-webkit-scrollbar {
    display: none;
}

div[data-testid="stTabs"] button[role="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.9rem 0.15rem !important;
    margin-bottom: -1px !important;
    color: var(--li-ink-muted) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    white-space: nowrap !important;
    transition: color 150ms ease, border-color 150ms ease !important;
    box-shadow: none !important;
}

div[data-testid="stTabs"] button[role="tab"]:hover {
    color: var(--li-ink) !important;
    background: transparent !important;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--li-orange) !important;
    border-bottom: 2px solid var(--li-orange) !important;
    background: transparent !important;
}

div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
    display: none !important;
}

div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
    display: none !important;
}

div[data-testid="stTabs"] > div[role="tabpanel"] {
    padding-top: 2rem !important;
}

/* Page Section Heading */
.li-section-head {
    margin-bottom: 1.5rem;
}

.li-section-title {
    font-size: 1.625rem;
    font-weight: 700;
    color: var(--li-ink);
    letter-spacing: -0.025em;
    margin: 0 0 0.35rem 0;
    line-height: 1.25;
}

.li-section-subtitle {
    font-size: 0.9375rem;
    color: var(--li-ink-muted);
    margin: 0;
    line-height: 1.5;
}

/* KPI Grid & Cards */
.li-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}

.li-kpi-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}

@media (max-width: 1024px) {
    .li-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 640px) {
    .li-kpi-grid,
    .li-kpi-grid-3 {
        grid-template-columns: 1fr;
    }
}

.li-kpi-card {
    background: #FFFFFF;
    border: 1px solid var(--li-border);
    border-radius: var(--li-radius);
    padding: 1.25rem 1.35rem;
    transition: border-color 160ms ease;
}

.li-kpi-card:hover {
    border-color: #D1D5DB;
}

.li-kpi-card-accent {
    background: var(--li-orange-soft);
    border: 1px solid var(--li-orange-border);
}

.li-kpi-label {
    font-size: 0.8125rem;
    font-weight: 500;
    color: var(--li-ink-muted);
    margin-bottom: 0.5rem;
}

.li-kpi-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--li-ink);
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
}

.li-kpi-card-accent .li-kpi-value {
    color: var(--li-orange-hover);
}

.li-kpi-note {
    font-size: 0.75rem;
    color: var(--li-ink-muted);
    margin-top: 0.45rem;
    font-variant-numeric: tabular-nums;
}

/* Panels */
.li-panel {
    background: #FFFFFF;
    border: 1px solid var(--li-border);
    border-radius: var(--li-radius);
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

.li-panel-soft {
    background: var(--li-surface);
    border: 1px solid var(--li-border);
    border-radius: var(--li-radius);
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

.li-panel-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--li-ink);
    margin: 0 0 0.25rem 0;
    letter-spacing: -0.015em;
}

.li-panel-desc {
    font-size: 0.8125rem;
    color: var(--li-ink-muted);
    margin: 0 0 1.25rem 0;
}

/* Two-Column Charts Layout */
.li-grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.25rem;
    margin-bottom: 1.5rem;
}

@media (max-width: 900px) {
    .li-grid-2 {
        grid-template-columns: 1fr;
    }
}

/* Donut Layout */
.li-donut-wrap {
    display: flex;
    align-items: center;
    gap: 2rem;
    flex-wrap: wrap;
}

.li-donut-legend {
    flex: 1;
    min-width: 180px;
    display: flex;
    flex-direction: column;
    gap: 1rem;
}

.li-legend-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--li-border-subtle);
}

.li-legend-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.li-legend-left {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 0.875rem;
    font-weight: 500;
    color: var(--li-ink-secondary);
}

.li-swatch {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
    flex-shrink: 0;
}

.li-legend-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--li-ink);
    font-variant-numeric: tabular-nums;
}

.li-legend-pct {
    font-size: 0.75rem;
    color: var(--li-ink-muted);
    margin-left: 0.35rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 500;
}

/* Progress / Rate Bars */
.li-rate-item {
    margin-bottom: 1.25rem;
}

.li-rate-item:last-child {
    margin-bottom: 0;
}

.li-rate-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.45rem;
}

.li-rate-name {
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--li-ink);
}

.li-rate-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--li-ink);
    font-variant-numeric: tabular-nums;
}

.li-bar-track {
    width: 100%;
    height: 10px;
    background: #F1F3F5;
    border-radius: 6px;
    overflow: hidden;
}

.li-bar-fill-orange {
    height: 100%;
    background: var(--li-orange);
    border-radius: 6px;
}

.li-bar-fill-slate {
    height: 100%;
    background: #94A3B8;
    border-radius: 6px;
}

.li-bar-fill-green {
    height: 100%;
    background: #16A34A;
    border-radius: 6px;
}

.li-bar-fill-amber {
    height: 100%;
    background: #D97706;
    border-radius: 6px;
}

/* Clean Banking Data Table */
.li-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--li-border);
    border-radius: var(--li-radius);
    background: #FFFFFF;
}

.li-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.875rem;
    min-width: 640px;
}

.li-table th {
    text-align: left;
    padding: 0.75rem 1.1rem;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--li-ink-muted);
    background: var(--li-surface);
    border-bottom: 1px solid var(--li-border);
    white-space: nowrap;
}

.li-table th.num,
.li-table td.num {
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
}

.li-table td {
    padding: 0.8rem 1.1rem;
    color: var(--li-ink);
    border-bottom: 1px solid var(--li-border-subtle);
    white-space: nowrap;
}

.li-table tbody tr:last-child td {
    border-bottom: none;
}

.li-table tbody tr:hover td {
    background: #FAFAFB;
}

.li-status-approved {
    color: var(--li-success);
    font-weight: 600;
}

.li-status-rejected {
    color: var(--li-danger);
    font-weight: 600;
}

/* Applicant Profile Details */
.li-profile-banner {
    background: var(--li-surface);
    border: 1px solid var(--li-border);
    border-radius: var(--li-radius);
    padding: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1.5rem;
    margin-bottom: 1.25rem;
}

.li-profile-id {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--li-ink);
    margin: 0.25rem 0;
}

.li-profile-meta {
    font-size: 0.875rem;
    color: var(--li-ink-secondary);
}

.li-cibil-box {
    min-width: 220px;
    flex: 0 1 280px;
}

.li-detail-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}

@media (max-width: 900px) {
    .li-detail-grid {
        grid-template-columns: 1fr;
    }
}

.li-detail-card {
    background: #FFFFFF;
    border: 1px solid var(--li-border);
    border-radius: var(--li-radius);
    padding: 1.25rem 1.35rem;
}

.li-detail-heading {
    font-size: 0.8125rem;
    font-weight: 700;
    color: var(--li-orange-hover);
    margin: 0 0 0.9rem 0;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--li-border-subtle);
}

.li-kv-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 0.45rem 0;
    gap: 0.75rem;
    border-bottom: 1px solid #F6F7F9;
}

.li-kv-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.li-kv-key {
    font-size: 0.8125rem;
    color: var(--li-ink-muted);
}

.li-kv-val {
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--li-ink);
    font-variant-numeric: tabular-nums;
    text-align: right;
}

/* Prediction Decision Card */
.li-decision-card {
    border-radius: var(--li-radius);
    padding: 1.75rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1.5rem;
    margin-bottom: 1.5rem;
}

.li-decision-approved {
    background: var(--li-success-soft);
    border: 1px solid var(--li-success-border);
}

.li-decision-rejected {
    background: var(--li-danger-soft);
    border: 1px solid var(--li-danger-border);
}

.li-decision-kicker {
    font-size: 0.8125rem;
    font-weight: 600;
    color: var(--li-ink-secondary);
    margin-bottom: 0.35rem;
}

.li-decision-verdict {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin: 0 0 0.35rem 0;
    line-height: 1.1;
}

.li-decision-approved .li-decision-verdict {
    color: var(--li-success);
}

.li-decision-rejected .li-decision-verdict {
    color: var(--li-danger);
}

.li-decision-sub {
    font-size: 0.9rem;
    color: var(--li-ink-secondary);
    margin: 0;
}

/* SHAP Rationale Rows */
.li-shap-row {
    padding: 0.95rem 0;
    border-bottom: 1px solid var(--li-border-subtle);
}

.li-shap-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.li-shap-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    margin-bottom: 0.5rem;
    flex-wrap: wrap;
}

.li-shap-name {
    font-size: 0.9375rem;
    font-weight: 600;
    color: var(--li-ink);
}

.li-shap-meta {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
    font-size: 0.8125rem;
    font-weight: 600;
}

.li-shap-support {
    color: var(--li-success);
}

.li-shap-oppose {
    color: var(--li-warn);
}

.li-shap-num {
    font-family: 'JetBrains Mono', monospace;
    color: var(--li-ink-secondary);
    font-variant-numeric: tabular-nums;
    font-weight: 500;
}

/* Feature Importance Horizontal Bars */
.li-fi-row {
    display: grid;
    grid-template-columns: 200px 1fr 64px;
    align-items: center;
    gap: 1rem;
    padding: 0.5rem 0;
}

@media (max-width: 640px) {
    .li-fi-row {
        grid-template-columns: 140px 1fr 54px;
        gap: 0.6rem;
    }
}

.li-fi-label {
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--li-ink-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.li-fi-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8125rem;
    font-weight: 600;
    color: var(--li-ink);
    text-align: right;
    font-variant-numeric: tabular-nums;
}

/* Empty State Card */
.li-empty-state {
    border: 1px dashed #D1D5DB;
    border-radius: var(--li-radius);
    background: var(--li-surface);
    padding: 3rem 1.5rem;
    text-align: center;
    margin-top: 1.25rem;
}

.li-empty-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--li-ink);
    margin: 0 0 0.35rem 0;
}

.li-empty-desc {
    font-size: 0.875rem;
    color: var(--li-ink-muted);
    margin: 0 auto;
    max-width: 440px;
    line-height: 1.5;
}

/* Specification Grid */
.li-spec-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0 2.5rem;
}

@media (max-width: 640px) {
    .li-spec-grid {
        grid-template-columns: 1fr;
    }
}

/* Buttons & Inputs */
.stButton > button {
    background-color: var(--li-orange) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--li-orange) !important;
    border-radius: var(--li-radius-sm) !important;
    min-height: 44px !important;
    padding: 0.5rem 1.25rem !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    transition: background-color 150ms ease, border-color 150ms ease !important;
    box-shadow: none !important;
}

.stButton > button:hover {
    background-color: var(--li-orange-hover) !important;
    border-color: var(--li-orange-hover) !important;
    color: #FFFFFF !important;
}

.stButton > button:focus-visible {
    outline: 2px solid var(--li-orange) !important;
    outline-offset: 2px !important;
}

.stDownloadButton > button {
    background-color: #FFFFFF !important;
    color: var(--li-orange-hover) !important;
    border: 1px solid var(--li-orange-border) !important;
    border-radius: var(--li-radius-sm) !important;
    min-height: 42px !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
}

.stDownloadButton > button:hover {
    background-color: var(--li-orange-soft) !important;
    border-color: var(--li-orange) !important;
    color: var(--li-orange-hover) !important;
}

div[data-testid="stTextInput"] input {
    background-color: #FFFFFF !important;
    border: 1px solid #D1D5DB !important;
    border-radius: var(--li-radius-sm) !important;
    min-height: 44px !important;
    padding: 0.55rem 0.9rem !important;
    font-size: 0.9375rem !important;
    color: var(--li-ink) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

div[data-testid="stTextInput"] input:focus {
    border-color: var(--li-orange) !important;
    box-shadow: 0 0 0 3px rgba(224, 114, 16, 0.14) !important;
}

div[data-testid="stTextInput"] label {
    font-size: 0.8125rem !important;
    font-weight: 600 !important;
    color: var(--li-ink-secondary) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--li-border) !important;
    border-radius: var(--li-radius) !important;
    padding: 0.25rem !important;
    background: #FFFFFF !important;
}

div[data-testid="stFileUploader"] section {
    border: 1px dashed #D1D5DB !important;
    border-radius: var(--li-radius) !important;
    background: var(--li-surface) !important;
    padding: 1.25rem !important;
}

/* Note Callout */
.li-note {
    background: var(--li-surface);
    border: 1px solid var(--li-border);
    border-radius: var(--li-radius-sm);
    padding: 0.9rem 1.1rem;
    font-size: 0.84rem;
    color: var(--li-ink-secondary);
    line-height: 1.5;
    margin-top: 1rem;
}

/* Footer */
.li-footer {
    border-top: 1px solid var(--li-border);
    margin-top: 3rem;
    padding-top: 1.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-size: 0.8125rem;
    color: var(--li-ink-muted);
}

.li-caption {
    font-size: 0.8125rem;
    color: var(--li-ink-muted);
    margin-top: 0.65rem;
    line-height: 1.45;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL AND DATASET (UNCHANGED)
# =====================================================

@st.cache_resource
def load_model():

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    feature_names = artifact["feature_names"]

    return model, feature_names


@st.cache_data
def load_dataset():

    for path in DATA_PATHS:

        if path.exists():

            df = pd.read_csv(path)

            df.columns = df.columns.str.strip()

            if "loan_id" not in df.columns:
                raise ValueError("Dataset must contain loan_id.")

            df["loan_id"] = df["loan_id"].apply(
                lambda x: str(int(float(x)))
                if pd.notna(x) and str(x).replace(".", "", 1).isdigit()
                else str(x).strip()
            )

            for col in ["education", "self_employed", "loan_status"]:
                if col in df.columns:
                    df[col] = df[col].astype(str).str.strip()

            return df

    raise FileNotFoundError(
        "Dataset not found. Upload the cleaned CSV to data/processed/."
    )


model = None
feature_names = None
dataset = None

try:
    model, feature_names = load_model()
    dataset = load_dataset()
    app_ready = True

except Exception as e:
    app_ready = False

    st.error(
        "The model or dataset could not be loaded. "
        "Please check the repository files and dependency versions."
    )

    st.code(str(e))


# =====================================================
# 4. HELPER FUNCTIONS (LOGIC UNCHANGED)
# =====================================================

def prepare_features(raw_data):

    data = raw_data.copy()

    data.columns = data.columns.str.strip()

    data = data.drop(
        columns=["loan_id", "loan_status"],
        errors="ignore"
    )

    for col in ["education", "self_employed"]:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()

    encoded = pd.get_dummies(
        data,
        columns=["education", "self_employed"],
        drop_first=True,
        dtype=int
    )

    encoded = encoded.reindex(
        columns=feature_names,
        fill_value=0
    )

    return encoded


def get_prediction(raw_data):

    prepared = prepare_features(raw_data)

    prediction = int(model.predict(prepared)[0])

    probabilities = model.predict_proba(prepared)[0]

    class_index = list(model.classes_).index(prediction)

    confidence = probabilities[class_index] * 100

    return prediction, confidence, prepared


def get_rationale(prepared, prediction):

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(prepared)

    class_index = list(model.classes_).index(prediction)

    if isinstance(shap_values, list):

        contributions = np.asarray(
            shap_values[class_index]
        )[0]

    else:

        contributions = np.asarray(shap_values)

        if contributions.ndim == 3:
            contributions = contributions[0, :, class_index]

        elif contributions.ndim == 2:
            contributions = contributions[0]

    # Convert contribution direction to the predicted class.
    # Positive means support for the predicted class.
    if prediction == 0:
        contributions = -contributions

    labels = {
        "no_of_dependents": "Number of Dependents",
        "income_annum": "Annual Income",
        "loan_amount": "Loan Amount",
        "loan_term": "Loan Term",
        "cibil_score": "CIBIL Score",
        "residential_assets_value": "Residential Assets",
        "commercial_assets_value": "Commercial Assets",
        "luxury_assets_value": "Luxury Assets",
        "bank_asset_value": "Bank Assets",
        "education_Not Graduate": "Education",
        "self_employed_Yes": "Self Employment"
    }

    result = pd.DataFrame({
        "Feature": [
            labels.get(name, name.replace("_", " ").title())
            for name in feature_names
        ],
        "Contribution": contributions
    })

    result = result.reindex(
        result["Contribution"].abs().sort_values(
            ascending=False
        ).index
    )

    return result.head(3)


# =====================================================
# 4B. UI PRESENTATION HELPERS
# =====================================================

def format_inr(value):
    try:
        return f"₹{float(value):,.0f}"
    except Exception:
        return html.escape(str(value))


def build_donut_svg(approved, rejected):
    total = approved + rejected
    approved_pct = (approved / total * 100) if total else 0
    radius = 60
    circumference = 2 * np.pi * radius
    approved_len = circumference * (approved_pct / 100)
    rejected_len = circumference - approved_len

    return (
        f'<svg width="156" height="156" viewBox="0 0 156 156" role="img" aria-label="Application status distribution">'
        f'<circle cx="78" cy="78" r="{radius}" fill="none" stroke="#F1F3F5" stroke-width="18"></circle>'
        f'<circle cx="78" cy="78" r="{radius}" fill="none" stroke="#E07210" stroke-width="18" '
        f'stroke-dasharray="{approved_len:.2f} {circumference:.2f}" '
        f'transform="rotate(-90 78 78)"></circle>'
        f'<circle cx="78" cy="78" r="{radius}" fill="none" stroke="#CBD5E1" stroke-width="18" '
        f'stroke-dasharray="{rejected_len:.2f} {circumference:.2f}" '
        f'stroke-dashoffset="{-approved_len:.2f}" '
        f'transform="rotate(-90 78 78)"></circle>'
        f'<text x="78" y="75" text-anchor="middle" fill="#14171A" font-size="22" font-weight="700" '
        f'font-family="Plus Jakarta Sans, sans-serif">{approved_pct:.1f}%</text>'
        f'<text x="78" y="94" text-anchor="middle" fill="#6B7280" font-size="11" font-weight="500" '
        f'font-family="Plus Jakarta Sans, sans-serif">Approved</text>'
        f'</svg>'
    )


def build_confidence_gauge_svg(confidence, is_approved):
    clamped = max(0.0, min(100.0, float(confidence)))
    radius = 52
    arc_len = np.pi * radius
    fill_len = arc_len * (clamped / 100.0)
    stroke_color = "#15803D" if is_approved else "#B91C1C"
    track_color = "#DCFCE7" if is_approved else "#FEE2E2"

    return (
        f'<svg width="160" height="96" viewBox="0 0 160 96" role="img" aria-label="Model confidence gauge">'
        f'<path d="M 28 78 A {radius} {radius} 0 0 1 132 78" fill="none" stroke="{track_color}" '
        f'stroke-width="12" stroke-linecap="round"></path>'
        f'<path d="M 28 78 A {radius} {radius} 0 0 1 132 78" fill="none" stroke="{stroke_color}" '
        f'stroke-width="12" stroke-linecap="round" stroke-dasharray="{fill_len:.2f} {arc_len:.2f}"></path>'
        f'<text x="80" y="66" text-anchor="middle" fill="#14171A" font-size="20" font-weight="700" '
        f'font-family="JetBrains Mono, monospace">{clamped:.2f}%</text>'
        f'<text x="80" y="84" text-anchor="middle" fill="#4B5563" font-size="11" font-weight="500" '
        f'font-family="Plus Jakarta Sans, sans-serif">Model confidence</text>'
        f'</svg>'
    )


def display_applicant(record):

    loan_id = html.escape(str(record["loan_id"]))
    education = html.escape(str(record["education"]))
    self_employed = html.escape(str(record["self_employed"]))
    dependents = html.escape(str(record["no_of_dependents"]))
    loan_term = html.escape(str(record["loan_term"]))

    try:
        cibil = float(record["cibil_score"])
        cibil_display = f"{int(cibil)}"
        cibil_pct = max(0.0, min(100.0, (cibil - 300.0) / 600.0 * 100.0))
        cibil_band = "Strong" if cibil >= 700 else ("Moderate" if cibil >= 550 else "Below standard")
    except Exception:
        cibil_display = html.escape(str(record["cibil_score"]))
        cibil_pct = 0.0
        cibil_band = "Recorded"

    try:
        total_assets = (
            float(record["residential_assets_value"])
            + float(record["commercial_assets_value"])
            + float(record["luxury_assets_value"])
            + float(record["bank_asset_value"])
        )
        total_assets_display = format_inr(total_assets)
    except Exception:
        total_assets_display = "—"

    profile_html = (
        f'<div class="li-profile-banner">'
        f'<div>'
        f'<div class="li-kpi-label" style="margin-bottom:0.15rem;">Application ID</div>'
        f'<div class="li-profile-id">{loan_id}</div>'
        f'<div class="li-profile-meta">{education} &middot; Self-employed: {self_employed} &middot; {dependents} dependents</div>'
        f'</div>'
        f'<div class="li-cibil-box">'
        f'<div class="li-rate-head">'
        f'<span class="li-kv-key">CIBIL score ({html.escape(cibil_band)})</span>'
        f'<span class="li-rate-val">{cibil_display} <span style="font-weight:400;color:#6B7280;font-size:0.75rem;">/ 900</span></span>'
        f'</div>'
        f'<div class="li-bar-track"><div class="li-bar-fill-orange" style="width:{cibil_pct:.1f}%;"></div></div>'
        f'</div>'
        f'</div>'
    )

    st.markdown(profile_html, unsafe_allow_html=True)

    cards_html = (
        f'<div class="li-detail-grid">'
        f'<div class="li-detail-card">'
        f'<div class="li-detail-heading">Loan Details</div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Loan Amount</span><span class="li-kv-val">{format_inr(record["loan_amount"])}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Loan Term</span><span class="li-kv-val">{loan_term} years</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Dependents</span><span class="li-kv-val">{dependents}</span></div>'
        f'</div>'
        f'<div class="li-detail-card">'
        f'<div class="li-detail-heading">Income &amp; Profile</div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Annual Income</span><span class="li-kv-val">{format_inr(record["income_annum"])}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">CIBIL Score</span><span class="li-kv-val">{cibil_display}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Education</span><span class="li-kv-val">{education}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Self Employed</span><span class="li-kv-val">{self_employed}</span></div>'
        f'</div>'
        f'<div class="li-detail-card">'
        f'<div class="li-detail-heading">Asset Portfolio</div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Residential Assets</span><span class="li-kv-val">{format_inr(record["residential_assets_value"])}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Commercial Assets</span><span class="li-kv-val">{format_inr(record["commercial_assets_value"])}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Luxury Assets</span><span class="li-kv-val">{format_inr(record["luxury_assets_value"])}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Bank Assets</span><span class="li-kv-val">{format_inr(record["bank_asset_value"])}</span></div>'
        f'<div class="li-kv-row"><span class="li-kv-key">Total Assets</span><span class="li-kv-val">{total_assets_display}</span></div>'
        f'</div>'
        f'</div>'
    )

    st.markdown(cards_html, unsafe_allow_html=True)


def display_prediction(prediction, confidence, prepared):

    is_approved = prediction == 1
    card_cls = "li-decision-approved" if is_approved else "li-decision-rejected"
    verdict_text = "APPROVED" if is_approved else "REJECTED"
    verdict_desc = (
        "The Random Forest model predicts loan approval based on the applicant profile."
        if is_approved
        else "The Random Forest model predicts loan rejection based on the applicant profile."
    )

    gauge_svg = build_confidence_gauge_svg(confidence, is_approved)

    decision_html = (
        f'<div class="li-decision-card {card_cls}">'
        f'<div>'
        f'<div class="li-decision-kicker">Random Forest Prediction</div>'
        f'<div class="li-decision-verdict">{verdict_text}</div>'
        f'<p class="li-decision-sub">{verdict_desc}</p>'
        f'</div>'
        f'<div>{gauge_svg}</div>'
        f'</div>'
    )

    st.markdown(decision_html, unsafe_allow_html=True)

    try:

        rationale = get_rationale(prepared, prediction)

        max_abs = float(rationale["Contribution"].abs().max()) or 1.0
        rows_html = []

        for _, row in rationale.iterrows():
            feat_name = html.escape(str(row["Feature"]))
            contrib = float(row["Contribution"])
            bar_pct = min(100.0, abs(contrib) / max_abs * 100.0)
            supports = contrib > 0
            label_cls = "li-shap-support" if supports else "li-shap-oppose"
            label_text = "Supports prediction" if supports else "Opposes prediction"
            bar_cls = "li-bar-fill-green" if supports else "li-bar-fill-amber"
            signed_val = f"+{contrib:.4f}" if contrib >= 0 else f"{contrib:.4f}"

            rows_html.append(
                f'<div class="li-shap-row">'
                f'<div class="li-shap-top">'
                f'<span class="li-shap-name">{feat_name}</span>'
                f'<span class="li-shap-meta">'
                f'<span class="{label_cls}">{label_text}</span>'
                f'<span class="li-shap-num">{signed_val}</span>'
                f'</span>'
                f'</div>'
                f'<div class="li-bar-track"><div class="{bar_cls}" style="width:{bar_pct:.1f}%;"></div></div>'
                f'</div>'
            )

        shap_panel = (
            f'<div class="li-panel">'
            f'<div class="li-panel-title">Prediction Rationale (SHAP)</div>'
            f'<div class="li-panel-desc">Three strongest feature contributions explaining model behavior for this application.</div>'
            f'{"".join(rows_html)}'
            f'<div class="li-caption">These are the three strongest SHAP factors for this prediction. They explain model behaviour, not causation.</div>'
            f'</div>'
        )

        st.markdown(shap_panel, unsafe_allow_html=True)

    except Exception:

        st.warning(
            "The prediction is available, but its SHAP explanation "
            "could not be calculated."
        )

    st.markdown(
        '<div class="li-note">This is an AI-generated assessment, not an official bank decision.</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 5. HEADER (CLEAN SINGLE-ROW, NO SIDEBAR)
# =====================================================

brand_svg = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M3 21h18"></path>'
    '<path d="M5 21V7l7-4 7 4v14"></path>'
    '<path d="M9 21v-4h6v4"></path>'
    '</svg>'
)

st.markdown(
    f'<div class="li-topbar">'
    f'<div class="li-brand">'
    f'<span class="li-brand-mark">{brand_svg}</span>'
    f'<span class="li-brand-name">Loan Intelligence</span>'
    f'</div>'
    f'<div class="li-topbar-meta">Loan Management Platform &middot; Random Forest Assessment</div>'
    f'</div>',
    unsafe_allow_html=True
)


# =====================================================
# 6. HORIZONTAL NAVIGATION
# =====================================================

overview, individual, bulk, insights = st.tabs([
    "Overview",
    "Application Lookup",
    "Bulk Testing",
    "AI Insights"
])


# =====================================================
# 7. OVERVIEW
# =====================================================

with overview:

    st.markdown(
        '<div class="li-section-head">'
        '<h1 class="li-section-title">Dashboard Overview</h1>'
        '<p class="li-section-subtitle">Historical loan portfolio metrics and Random Forest model performance.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    if app_ready:

        total = len(dataset)

        approved = int(
            (dataset["loan_status"].str.casefold() == "approved").sum()
        )

        rejected = int(
            (dataset["loan_status"].str.casefold() == "rejected").sum()
        )

        approval_rate = (approved / total * 100) if total else 0
        rejection_rate = (rejected / total * 100) if total else 0

        kpi_html = (
            f'<div class="li-kpi-grid">'
            f'<div class="li-kpi-card">'
            f'<div class="li-kpi-label">Total Applications</div>'
            f'<div class="li-kpi-value">{total:,}</div>'
            f'<div class="li-kpi-note">Historical dataset records</div>'
            f'</div>'
            f'<div class="li-kpi-card">'
            f'<div class="li-kpi-label">Approved</div>'
            f'<div class="li-kpi-value">{approved:,}</div>'
            f'<div class="li-kpi-note">{approval_rate:.2f}% approval rate</div>'
            f'</div>'
            f'<div class="li-kpi-card">'
            f'<div class="li-kpi-label">Rejected</div>'
            f'<div class="li-kpi-value">{rejected:,}</div>'
            f'<div class="li-kpi-note">{rejection_rate:.2f}% rejection rate</div>'
            f'</div>'
            f'<div class="li-kpi-card li-kpi-card-accent">'
            f'<div class="li-kpi-label">Model Accuracy</div>'
            f'<div class="li-kpi-value">98.36%</div>'
            f'<div class="li-kpi-note">Random Forest &middot; 100 trees</div>'
            f'</div>'
            f'</div>'
        )

        st.markdown(kpi_html, unsafe_allow_html=True)

        donut_svg = build_donut_svg(approved, rejected)

        charts_html = (
            f'<div class="li-grid-2">'
            f'<div class="li-panel">'
            f'<div class="li-panel-title">Application Distribution</div>'
            f'<div class="li-panel-desc">Outcome breakdown across all recorded loan applications.</div>'
            f'<div class="li-donut-wrap">'
            f'{donut_svg}'
            f'<div class="li-donut-legend">'
            f'<div class="li-legend-row">'
            f'<span class="li-legend-left"><span class="li-swatch" style="background:#E07210;"></span>Approved</span>'
            f'<span class="li-legend-val">{approved:,}<span class="li-legend-pct">({approval_rate:.1f}%)</span></span>'
            f'</div>'
            f'<div class="li-legend-row">'
            f'<span class="li-legend-left"><span class="li-swatch" style="background:#CBD5E1;"></span>Rejected</span>'
            f'<span class="li-legend-val">{rejected:,}<span class="li-legend-pct">({rejection_rate:.1f}%)</span></span>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'<div class="li-panel">'
            f'<div class="li-panel-title">Application Summary</div>'
            f'<div class="li-panel-desc">Proportional approval and rejection rates from historical records.</div>'
            f'<div class="li-rate-item">'
            f'<div class="li-rate-head"><span class="li-rate-name">Approval Rate</span><span class="li-rate-val">{approval_rate:.2f}%</span></div>'
            f'<div class="li-bar-track"><div class="li-bar-fill-orange" style="width:{approval_rate:.2f}%;"></div></div>'
            f'</div>'
            f'<div class="li-rate-item">'
            f'<div class="li-rate-head"><span class="li-rate-name">Rejection Rate</span><span class="li-rate-val">{rejection_rate:.2f}%</span></div>'
            f'<div class="li-bar-track"><div class="li-bar-fill-slate" style="width:{rejection_rate:.2f}%;"></div></div>'
            f'</div>'
            f'</div>'
            f'</div>'
        )

        st.markdown(charts_html, unsafe_allow_html=True)

        recent = dataset.tail(10).sort_index(ascending=False).copy()

        display_columns = [
            col for col in [
                "loan_id",
                "no_of_dependents",
                "education",
                "income_annum",
                "loan_amount",
                "loan_status"
            ]
            if col in recent.columns
        ]

        header_labels = {
            "loan_id": ("Loan ID", ""),
            "no_of_dependents": ("Dependents", "num"),
            "education": ("Education", ""),
            "income_annum": ("Annual Income", "num"),
            "loan_amount": ("Loan Amount", "num"),
            "loan_status": ("Status", "")
        }

        thead_cells = "".join(
            f'<th class="{header_labels[c][1]}">{header_labels[c][0]}</th>'
            for c in display_columns
        )

        tbody_rows = []
        for _, row in recent.iterrows():
            cells = []
            for col in display_columns:
                val = row[col]
                if col in ("income_annum", "loan_amount"):
                    cells.append(f'<td class="num">{format_inr(val)}</td>')
                elif col == "no_of_dependents":
                    cells.append(f'<td class="num">{html.escape(str(val))}</td>')
                elif col == "loan_id":
                    cells.append(f'<td style="font-family:JetBrains Mono,monospace;font-weight:600;">{html.escape(str(val))}</td>')
                elif col == "loan_status":
                    status_str = str(val).strip()
                    cls = "li-status-approved" if status_str.casefold() == "approved" else "li-status-rejected"
                    cells.append(f'<td class="{cls}">{html.escape(status_str)}</td>')
                else:
                    cells.append(f'<td>{html.escape(str(val))}</td>')
            tbody_rows.append(f'<tr>{"".join(cells)}</tr>')

        table_html = (
            f'<div class="li-panel">'
            f'<div class="li-panel-title">Recent Applications</div>'
            f'<div class="li-panel-desc">Latest 10 records from the historical dataset.</div>'
            f'<div class="li-table-wrap">'
            f'<table class="li-table"><thead><tr>{thead_cells}</tr></thead><tbody>{"".join(tbody_rows)}</tbody></table>'
            f'</div>'
            f'<div class="li-caption">Statistics are based on the historical dataset, not live daily application activity.</div>'
            f'</div>'
        )

        st.markdown(table_html, unsafe_allow_html=True)

    else:

        st.warning("Dashboard data is unavailable.")


# =====================================================
# 8. INDIVIDUAL APPLICATION LOOKUP (LOAN ID ONLY)
# =====================================================

with individual:

    st.markdown(
        '<div class="li-section-head">'
        '<h1 class="li-section-title">Application Lookup</h1>'
        '<p class="li-section-subtitle">Enter an existing Loan Application ID to retrieve applicant details and run a Random Forest assessment with SHAP rationale.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    if app_ready:

        with st.container(border=True):

            col1, col2 = st.columns([4, 1], vertical_alignment="bottom")

            with col1:

                loan_id = st.text_input(
                    "Loan Application ID",
                    value="",
                    placeholder="Enter Loan ID...",
                    key="lookup_id"
                )

            with col2:

                search_clicked = st.button(
                    "Search Application",
                    use_container_width=True
                )

        if search_clicked:

            if not loan_id.strip():

                st.warning("Please enter a Loan Application ID.")

                st.session_state.pop("selected_applicant", None)

            else:

                search_value = loan_id.strip()

                matched = dataset[
                    dataset["loan_id"].str.casefold()
                    == search_value.casefold()
                ]

                if matched.empty:

                    st.error(
                        "No application found with this Loan ID."
                    )

                    st.session_state.pop(
                        "selected_applicant", None
                    )

                else:

                    st.session_state.selected_applicant = (
                        matched.iloc[[0]].copy()
                    )

        if "selected_applicant" in st.session_state:

            applicant = st.session_state.selected_applicant

            st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)

            display_applicant(applicant.iloc[0])

            try:

                prediction, confidence, prepared = get_prediction(
                    applicant
                )

                display_prediction(
                    prediction,
                    confidence,
                    prepared
                )

            except Exception as e:

                st.error("Prediction could not be generated.")

                st.caption(str(e))

            # Show original dataset outcome separately
            if "loan_status" in applicant.columns:

                recorded_status = html.escape(str(applicant.iloc[0]["loan_status"]))
                st.markdown(
                    f'<div class="li-caption">Original recorded dataset outcome: <strong>{recorded_status}</strong></div>',
                    unsafe_allow_html=True
                )

        else:

            st.markdown(
                '<div class="li-empty-state">'
                '<p class="li-empty-title">No application loaded</p>'
                '<p class="li-empty-desc">Enter a Loan Application ID above to automatically retrieve the applicant record from your dataset and view the prediction and SHAP explanation.</p>'
                '</div>',
                unsafe_allow_html=True
            )

    else:

        st.warning("Model and dataset must be loaded first.")


# =====================================================
# 9. BULK DATASET TESTING
# =====================================================

with bulk:

    st.markdown(
        '<div class="li-section-head">'
        '<h1 class="li-section-title">Bulk Dataset Testing</h1>'
        '<p class="li-section-subtitle">Upload a CSV file containing applicant records to run batch Random Forest predictions and export the results.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    if app_ready:

        with st.container(border=True):

            uploaded_file = st.file_uploader(
                "Upload application CSV",
                type=["csv"]
            )

            st.markdown(
                '<div class="li-caption">Required columns: no_of_dependents, education, self_employed, income_annum, loan_amount, loan_term, cibil_score, residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value.</div>',
                unsafe_allow_html=True
            )

        if uploaded_file is not None:

            try:

                bulk_data = pd.read_csv(uploaded_file)

                bulk_data.columns = bulk_data.columns.str.strip()

                required_columns = [
                    "no_of_dependents",
                    "education",
                    "self_employed",
                    "income_annum",
                    "loan_amount",
                    "loan_term",
                    "cibil_score",
                    "residential_assets_value",
                    "commercial_assets_value",
                    "luxury_assets_value",
                    "bank_asset_value"
                ]

                missing = [
                    col for col in required_columns
                    if col not in bulk_data.columns
                ]

                if missing:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing)
                    )

                else:

                    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

                    if st.button(
                        "Generate Bulk Predictions",
                        use_container_width=True
                    ):

                        prepared = prepare_features(bulk_data)

                        predictions = model.predict(prepared)

                        probabilities = model.predict_proba(prepared)

                        classes = list(model.classes_)

                        results = bulk_data.copy()

                        results["Predicted Status"] = [
                            "APPROVED" if int(p) == 1 else "REJECTED"
                            for p in predictions
                        ]

                        results["Confidence"] = [
                            round(
                                probabilities[i][
                                    classes.index(predictions[i])
                                ] * 100,
                                2
                            )
                            for i in range(len(predictions))
                        ]

                        st.session_state.bulk_results = results

                        st.success(
                            f"Successfully processed {len(results)} applications."
                        )

            except Exception as e:

                st.error("Unable to process the uploaded CSV.")

                st.caption(str(e))

        if "bulk_results" in st.session_state:

            results = st.session_state.bulk_results

            total_tested = len(results)
            approved_count = int((results["Predicted Status"] == "APPROVED").sum())
            rejected_count = int((results["Predicted Status"] == "REJECTED").sum())
            approved_share = (approved_count / total_tested * 100) if total_tested else 0

            st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)

            bulk_kpi_html = (
                f'<div class="li-kpi-grid-3">'
                f'<div class="li-kpi-card">'
                f'<div class="li-kpi-label">Total Tested</div>'
                f'<div class="li-kpi-value">{total_tested:,}</div>'
                f'</div>'
                f'<div class="li-kpi-card li-kpi-card-accent">'
                f'<div class="li-kpi-label">Predicted Approved</div>'
                f'<div class="li-kpi-value">{approved_count:,}</div>'
                f'<div class="li-kpi-note">{approved_share:.1f}% of uploaded batch</div>'
                f'</div>'
                f'<div class="li-kpi-card">'
                f'<div class="li-kpi-label">Predicted Rejected</div>'
                f'<div class="li-kpi-value">{rejected_count:,}</div>'
                f'<div class="li-kpi-note">{100 - approved_share:.1f}% of uploaded batch</div>'
                f'</div>'
                f'</div>'
            )

            st.markdown(bulk_kpi_html, unsafe_allow_html=True)

            display_cols = [
                col for col in [
                    "loan_id",
                    "Predicted Status",
                    "Confidence"
                ]
                if col in results.columns
            ]

            st.dataframe(
                results[display_cols],
                use_container_width=True,
                hide_index=True
            )

            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

            csv_data = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Prediction Results",
                data=csv_data,
                file_name="loan_prediction_results.csv",
                mime="text/csv"
            )

    else:

        st.warning("Model and dataset must be loaded first.")


# =====================================================
# 10. AI MODEL INSIGHTS
# =====================================================

with insights:

    st.markdown(
        '<div class="li-section-head">'
        '<h1 class="li-section-title">AI Model Insights</h1>'
        '<p class="li-section-subtitle">Architecture overview and global feature importance for the trained Random Forest classifier.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    if app_ready:

        insights_kpi_html = (
            f'<div class="li-kpi-grid">'
            f'<div class="li-kpi-card">'
            f'<div class="li-kpi-label">Algorithm</div>'
            f'<div class="li-kpi-value" style="font-size:1.35rem;">Random Forest</div>'
            f'<div class="li-kpi-note">Ensemble classifier</div>'
            f'</div>'
            f'<div class="li-kpi-card li-kpi-card-accent">'
            f'<div class="li-kpi-label">Model Accuracy</div>'
            f'<div class="li-kpi-value">98.36%</div>'
            f'<div class="li-kpi-note">Hold-out evaluation</div>'
            f'</div>'
            f'<div class="li-kpi-card">'
            f'<div class="li-kpi-label">Decision Trees</div>'
            f'<div class="li-kpi-value">100</div>'
            f'<div class="li-kpi-note">Number of estimators</div>'
            f'</div>'
            f'<div class="li-kpi-card">'
            f'<div class="li-kpi-label">Input Features</div>'
            f'<div class="li-kpi-value">11</div>'
            f'<div class="li-kpi-note">Encoded applicant attributes</div>'
            f'</div>'
            f'</div>'
        )

        st.markdown(insights_kpi_html, unsafe_allow_html=True)

        spec_html = (
            f'<div class="li-panel">'
            f'<div class="li-panel-title">Model Information</div>'
            f'<div class="li-panel-desc">Training configuration and evaluation split for the deployed artifact.</div>'
            f'<div class="li-spec-grid">'
            f'<div>'
            f'<div class="li-kv-row"><span class="li-kv-key">Algorithm</span><span class="li-kv-val">Random Forest Classifier</span></div>'
            f'<div class="li-kv-row"><span class="li-kv-key">Training Samples</span><span class="li-kv-val">3,415</span></div>'
            f'<div class="li-kv-row"><span class="li-kv-key">Testing Samples</span><span class="li-kv-val">854</span></div>'
            f'</div>'
            f'<div>'
            f'<div class="li-kv-row"><span class="li-kv-key">Input Features</span><span class="li-kv-val">11</span></div>'
            f'<div class="li-kv-row"><span class="li-kv-key">Number of Estimators</span><span class="li-kv-val">100</span></div>'
            f'<div class="li-kv-row"><span class="li-kv-key">Reported Accuracy</span><span class="li-kv-val">98.36%</span></div>'
            f'</div>'
            f'</div>'
            f'</div>'
        )

        st.markdown(spec_html, unsafe_allow_html=True)

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        importance["Feature"] = (
            importance["Feature"]
            .str.replace("_", " ", regex=False)
            .str.title()
        )

        max_imp = float(importance["Importance"].max()) or 1.0
        fi_rows = []
        for idx, (_, row) in enumerate(importance.iterrows()):
            fname = html.escape(str(row["Feature"]))
            imp_val = float(row["Importance"])
            imp_pct = imp_val * 100.0
            bar_w = imp_val / max_imp * 100.0
            bar_color = "#E07210" if idx == 0 else ("#F28C28" if idx < 3 else "#F5B881")
            fi_rows.append(
                f'<div class="li-fi-row">'
                f'<div class="li-fi-label" title="{fname}">{fname}</div>'
                f'<div class="li-bar-track"><div style="height:100%;width:{bar_w:.1f}%;background:{bar_color};border-radius:6px;"></div></div>'
                f'<div class="li-fi-pct">{imp_pct:.1f}%</div>'
                f'</div>'
            )

        fi_html = (
            f'<div class="li-panel">'
            f'<div class="li-panel-title">Feature Importance</div>'
            f'<div class="li-panel-desc">Relative contribution of each feature across the 100 decision trees in the Random Forest model.</div>'
            f'{"".join(fi_rows)}'
            f'<div class="li-caption">Feature importance indicates how much features contributed to the Random Forest model\'s decisions overall. It does not establish causation.</div>'
            f'</div>'
        )

        st.markdown(fi_html, unsafe_allow_html=True)

    else:

        st.warning("Model insights are unavailable.")


# =====================================================
# 11. FOOTER
# =====================================================

st.markdown(
    '<div class="li-footer">'
    '<span>Loan Intelligence Platform &middot; Random Forest Machine Learning</span>'
    '<span>AI-generated predictions are for assessment purposes only.</span>'
    '</div>',
    unsafe_allow_html=True
)
