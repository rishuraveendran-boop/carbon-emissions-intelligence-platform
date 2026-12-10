"""Shared data loading, caching and styling for every page."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed"
sys.path.insert(0, str(ROOT / "src"))

# Read OPENAQ_API_KEY / DATABASE_URL from .env when running outside Docker
# (inside Docker, compose passes them in as environment variables).
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass

from anomaly import annual_anomalies, daily_anomalies, events  # noqa: E402
from db import read_table, source_label  # noqa: E402
from forecast import Forecaster  # noqa: E402
from scenario import FACTORS, Levers, ScenarioEngine  # noqa: E402

ORIGIN = 2022          # last year with GDP; shared base year for models and scenarios

C = {
    "bg": "#070B13", "panel": "#0C1320", "border": "#1B2840", "grid": "#1A2638",
    "text": "#E6EDF7", "muted": "#93A3BA", "dim": "#6F819A",
    "accent": "#38BDF8", "warm": "#E8926A", "observed": "#C7D6E8",
    "high": "#F87171", "medium": "#FBBF24", "low": "#4ADE80",
}
# Plotly fetches its world map from a CDN by default. Point it at the copy
# bundled in app/static so the globe also works offline (e.g. in a viva room).
PLOTLY_CONFIG = {"displayModeBar": False, "topojsonURL": "/app/static/topojson/"}

SEQ_WARM = [[0, "#1B2A3F"], [0.25, "#5B3A3A"], [0.5, "#A2543F"],
            [0.75, "#E8926A"], [1, "#FBD3B5"]]

# One colour per fuel, same on every page. Checked for colour-blind separation
# and contrast against the dark background (dataviz palette validator).
FUEL = {"coal_co2": ("Coal", "#3987E5"), "oil_co2": ("Oil", "#D95926"),
        "gas_co2": ("Gas", "#199E70"), "cement_co2": ("Cement", "#C98500"),
        "flaring_co2": ("Flaring", "#D55181")}


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def country_year():
    return read_table("country_year")


@st.cache_data(show_spinner=False)
def names():
    cy = country_year()
    return cy.drop_duplicates("iso3").set_index("iso3")["country"].to_dict()


@st.cache_resource(show_spinner="Loading forecasting models...")
def forecaster():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Forecaster(ROOT)


@st.cache_resource(show_spinner="Preparing scenario engine...")
def engine():
    return ScenarioEngine(country_year())


@st.cache_data(show_spinner="Scoring annual anomalies...")
def annual_flags():
    return annual_anomalies(country_year())


@st.cache_data(show_spinner="Scoring weekly sector data...")
def weekly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = daily_anomalies(read_table("daily_sector"))
    return w, events(w)


# ---------------------------------------------------------------- state
def pick_country(label, options, key, default="IND"):
    """Country selector that remembers the choice across pages."""
    nm = names()
    current = st.session_state.get("iso3", default)
    if current not in options:
        current = default if default in options else options[0]
    choice = st.selectbox(label, options, index=options.index(current),
                          format_func=lambda i: f"{nm.get(i, i)} ({i})", key=key)
    st.session_state["iso3"] = choice
    return choice


# ---------------------------------------------------------------- styling
def page_setup():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"], .stMarkdown, .stText, label, button, input, select, textarea {
        font-family: 'IBM Plex Sans', system-ui, sans-serif;
    }
    .block-container { padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1440px; }
    h1 { font-size: 1.7rem !important; font-weight: 600 !important; letter-spacing: -0.015em;
         padding-bottom: 0.1rem !important; }
    h3 { font-size: 1rem !important; font-weight: 600 !important; letter-spacing: 0.005em; }
    [data-testid="stCaptionContainer"] p { color: #7F90A8; }
    [data-testid="stMetric"] {
        background: linear-gradient(180deg, #0E1626 0%, #0B111D 100%);
        border: 1px solid #1B2840; border-radius: 12px; padding: 12px 14px;
        transition: border-color .15s ease;
    }
    [data-testid="stMetric"]:hover { border-color: #2A3E5E; }
    [data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace; font-size: 1.4rem; font-weight: 600;
    }
    [data-testid="stMetricLabel"] p { color: #93A3BA; font-size: 0.78rem;
        text-transform: uppercase; letter-spacing: 0.06em; }
    /* bordered containers = cards */
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
        border-radius: 14px;
    }
    [data-testid="stSidebar"] { background: #04070D; border-right: 1px solid #162134; }
    [data-testid="stSidebarNavLink"] { border-radius: 8px; }
    [data-testid="stSidebarNavLink"][aria-current="page"] {
        background: rgba(56, 189, 248, 0.10); box-shadow: inset 2px 0 0 #38BDF8;
    }
    [data-testid="stDataFrame"] { border: 1px solid #1B2840; border-radius: 10px; }
    hr { border-color: #162134 !important; }
    .caption-note { color: #6F819A; font-size: 0.8rem; line-height: 1.5; }
    .pill { display:inline-block; padding: 2px 9px; border-radius: 10px; font-size: 0.72rem; }
    .eyebrow { color: #38BDF8; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em;
               text-transform: uppercase; margin-bottom: -0.4rem; }
    .insights { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px;
                margin: 0.2rem 0 0.9rem; }
    .insight { background: #0B111D; border: 1px solid #1B2840; border-left: 3px solid #38BDF8;
               border-radius: 10px; padding: 10px 14px; color: #C7D6E8; font-size: 0.86rem;
               line-height: 1.45; }
    .insight b { color: #E6EDF7; font-weight: 600; }
    .insight .tag { display: block; color: #6F819A; font-size: 0.68rem; letter-spacing: 0.1em;
                    text-transform: uppercase; margin-bottom: 3px; }
    @media (max-width: 900px) { .insights { grid-template-columns: 1fr; } }
    </style>""", unsafe_allow_html=True)


def header(title, subtitle, eyebrow=None):
    """Page title block used on every page."""
    if eyebrow:
        st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def note(text):
    st.markdown(f'<div class="caption-note">{text}</div>', unsafe_allow_html=True)


def style(fig, height=380, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=30, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=C["muted"], size=12),
        hoverlabel=dict(bgcolor=C["panel"], bordercolor=C["border"],
                        font=dict(color=C["text"], family="IBM Plex Sans")),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=C["muted"])),
    )
    fig.update_xaxes(gridcolor=C["grid"], zerolinecolor=C["border"],
                     linecolor=C["border"], tickfont=dict(color=C["dim"]))
    fig.update_yaxes(gridcolor=C["grid"], zerolinecolor=C["border"],
                     linecolor=C["border"], tickfont=dict(color=C["dim"]))
    return fig


def fmt_mt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:,.0f} Mt" if abs(v) >= 10 else f"{v:,.2f} Mt"


def fmt_pct(v, digits=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:+.{digits}f}%"
