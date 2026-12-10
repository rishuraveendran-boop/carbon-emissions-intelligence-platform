"""
Carbon Intelligence Platform - Streamlit entry point.

Run from the project root (so .streamlit/config.toml is picked up):
    streamlit run app/app.py
"""

from pathlib import Path

import streamlit as st

# Custom logo: drop PNGs into app/static/ and restart. Missing files fall back to the emoji.
#   logo.png       wide logo shown top-left of the sidebar   (export ~640 x 160 px, transparent)
#   logo_icon.png  square mark: collapsed sidebar + browser tab (export 512 x 512 px, transparent)
STATIC = Path(__file__).resolve().parent / "static"
LOGO, ICON = STATIC / "logo.png", STATIC / "logo_icon.png"

st.set_page_config(page_title="Carbon Intelligence",
                   page_icon=str(ICON) if ICON.exists() else "🌍",
                   layout="wide", initial_sidebar_state="expanded")

if LOGO.exists():
    st.logo(str(LOGO), size="large", icon_image=str(ICON) if ICON.exists() else None)
elif ICON.exists():
    st.logo(str(ICON), size="large")

from common import page_setup, source_label  # noqa: E402
from db import db_error, engine  # noqa: E402

page_setup()

engine()                     # try the database once; falls back to CSV files if it fails
if db_error():
    st.warning(f"Could not connect to PostgreSQL ({db_error()}). The dashboard is using the CSV "
               "files instead. To fix it, correct DATABASE_URL in .env and restart the app.",
               icon=":material/database:")

pages = {
    "Dashboards": [
        st.Page("views/overview.py", title="Global Overview", icon=":material/public:", default=True),
        st.Page("views/country.py", title="Country Analysis", icon=":material/flag:"),
        st.Page("views/prediction.py", title="Emission Prediction", icon=":material/trending_up:"),
        st.Page("views/anomalies.py", title="Anomaly Detection", icon=":material/warning:"),
        st.Page("views/scenarios.py", title="Scenario Analysis", icon=":material/tune:"),
    ],
    "Tools": [
        st.Page("views/footprint_page.py", title="Footprint Calculator", icon=":material/calculate:",
                url_path="footprint"),
        st.Page("views/assistant_page.py", title="Assistant", icon=":material/chat:",
                url_path="assistant"),
    ],
}

with st.sidebar:
    if not LOGO.exists():                     # the wide logo already carries the name
        st.markdown("#### Carbon Intelligence")
    st.caption("Historical: OWID CO₂ & energy, 1950–2024 · "
               "Daily sectors: Carbon Monitor, 2019–2026")
    st.caption(f"Data source: {source_label()}")

st.navigation(pages).run()
