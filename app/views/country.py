import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from common import C, FUEL, country_year, fmt_mt, names, note, pick_country, style

st.title("Country Analysis")
st.caption("What drives the observed pattern in a selected country?")

cy = country_year()
nm = names()
opts = (cy[cy.year == cy.year.max()].sort_values("co2_mt", ascending=False).iso3.tolist())

c1, c2 = st.columns([2, 2])
with c1:
    iso = pick_country("Country", opts, key="country_page_pick")
with c2:
    y0, y1 = st.slider("Years", 1950, int(cy.year.max()), (1990, int(cy.year.max())))

d = cy[(cy.iso3 == iso) & cy.year.between(y0, y1)].sort_values("year")
if d.empty:
    st.warning("No data for this selection.")
    st.stop()

last = d.dropna(subset=["co2_mt"]).iloc[-1]
first = d.dropna(subset=["co2_mt"]).iloc[0]


def latest(col):
    s = d.dropna(subset=[col])
    return (s.iloc[-1][col], int(s.iloc[-1].year)) if len(s) else (np.nan, None)


k = st.columns(5)
k[0].metric(f"Total CO₂ · {int(last.year)}", fmt_mt(last.co2_mt),
            f"{(last.co2_mt / first.co2_mt - 1) * 100:+.0f}% since {int(first.year)}",
            delta_color="inverse")
k[1].metric("Per person", f"{last.co2_per_capita:.2f} t")
pop, _ = latest("population")
k[2].metric("Population", f"{pop / 1e6:,.1f} M" if pd.notna(pop) else "–")
gdp, gy = latest("gdp")
k[3].metric(f"GDP per person · {gy}" if gy else "GDP per person",
            f"${gdp / pop:,.0f}" if pd.notna(gdp) and pd.notna(pop) else "–")
ren, ry = latest("low_carbon_share_energy")
k[4].metric(f"Low-carbon energy · {ry}" if ry else "Low-carbon energy",
            f"{ren:.1f}%" if pd.notna(ren) else "–")

left, right = st.columns([3, 2], gap="medium")

with left:
    st.markdown(f"### Growth since {int(first.year)} (index, {int(first.year)} = 100)")
    # one shared axis: a dual-axis chart can make any two rising lines look
    # alike just by how each axis auto-scales
    f = go.Figure()
    for col, label, colr, dash in [("co2_mt", "Total CO₂", C["warm"], "solid"),
                                   ("co2_per_capita", "CO₂ per person", C["accent"], "dash"),
                                   ("population", "Population", C["observed"], "dot")]:
        s = d.dropna(subset=[col])
        if len(s) < 2:
            continue
        idx = s[col] / s[col].iloc[0] * 100
        f.add_trace(go.Scatter(x=s.year, y=idx, name=label,
                               line=dict(color=colr, width=2.4, dash=dash),
                               customdata=s[col],
                               hovertemplate="%{x}: %{y:.0f} (actual %{customdata:,.2f})<extra></extra>"))
    f.add_hline(y=100, line_color=C["border"], line_width=1)
    style(f, height=330)
    st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
    note("Total emissions = emissions per person × population, so the orange line is roughly "
         "the product of the other two. Hover for actual values.")

    st.markdown("### Where the CO₂ comes from")
    stack = go.Figure()
    for col, (label, colr) in FUEL.items():   # same fuel colours as the Global Overview
        if d[col].notna().any():
            stack.add_trace(go.Scatter(x=d.year, y=d[col].fillna(0), name=label,
                                       stackgroup="one", line=dict(width=0.5, color=colr)))
    style(stack, height=290).update_yaxes(title_text="Mt CO₂", title_font=dict(color=C["dim"]))
    st.plotly_chart(stack, width="stretch", config={"displayModeBar": False})

with right:
    st.markdown(f"### {nm.get(iso, iso)} vs world, {int(last.year)}")
    yr = cy[cy.year == last.year]

    def world(col, weight=None):
        s = yr.dropna(subset=[col] + ([weight] if weight else []))
        if weight:
            return np.average(s[col], weights=s[weight]) if len(s) else np.nan
        return s[col].median()

    rows = [
        ("CO₂ per person (t)", last.co2_per_capita,
         yr.co2_mt.sum() * 1e6 / yr.dropna(subset=["population"]).population.sum()),
        ("Energy per person (kWh)", last.get("energy_per_capita", np.nan),
         world("energy_per_capita", "population")),
        ("Coal share of CO₂ (%)", last.coal_co2 / last.co2_mt * 100
         if pd.notna(last.coal_co2) else np.nan,
         yr.coal_co2.sum() / yr.co2_mt.sum() * 100),
        ("Low-carbon energy (%)", last.get("low_carbon_share_energy", np.nan),
         world("low_carbon_share_energy", "energy_twh")),
    ]
    for label, mine, wld in rows:
        if pd.isna(mine) or pd.isna(wld) or wld == 0:
            continue
        ratio = mine / wld
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;font-size:0.86rem'>"
            f"<span>{label}</span><span style='color:{C['muted']};font-family:IBM Plex Mono'>"
            f"{mine:,.1f} vs {wld:,.1f}</span></div>", unsafe_allow_html=True)
        st.progress(float(min(ratio / 2, 1.0)),
                    text=f"{ratio:.2f}× the world average")

    st.markdown("### Growth rate by year")
    gr = d.dropna(subset=["co2_growth_prct"])
    gb = go.Figure(go.Bar(
        x=gr.year, y=gr.co2_growth_prct,
        marker_color=np.where(gr.co2_growth_prct >= 0, C["warm"], C["accent"]),
        hovertemplate="%{x}: %{y:+.1f}%<extra></extra>"))
    style(gb, height=230, legend=False).update_yaxes(ticksuffix="%")
    st.plotly_chart(gb, width="stretch", config={"displayModeBar": False})
    note("Blue bars are years when emissions fell.")

st.markdown("### Relationship between variables")
pairs = {"GDP per person vs CO₂ per person": ("gdp_pc", "co2_per_capita"),
         "Energy use vs total CO₂": ("energy_twh", "co2_mt"),
         "Low-carbon share vs CO₂ per person": ("low_carbon_share_energy", "co2_per_capita")}
pc1, pc2 = st.columns([1, 2])
pair = pc1.radio("Pair", list(pairs), label_visibility="collapsed")
xcol, ycol = pairs[pair]
dd = d.assign(gdp_pc=d.gdp / d.population).dropna(subset=[xcol, ycol])
with pc2:
    if len(dd) < 3:
        st.info("Not enough overlapping data for this pair.")
    else:
        sc = go.Figure(go.Scatter(
            x=dd[xcol], y=dd[ycol], mode="markers+lines",
            line=dict(color=C["border"], width=1),
            marker=dict(size=7, color=dd.year, colorscale=[[0, "#1B3A57"], [1, C["warm"]]],
                        showscale=True, colorbar=dict(title="Year", thickness=8,
                                                      tickfont=dict(color=C["dim"]))),
            text=dd.year, hovertemplate="%{text}<br>x %{x:,.2f}<br>y %{y:,.2f}<extra></extra>"))
        style(sc, height=300, legend=False)
        AX = {"gdp_pc": "GDP per person (int. $)", "co2_per_capita": "CO₂ per person (t)",
              "energy_twh": "Primary energy (TWh)", "co2_mt": "Total CO₂ (Mt)",
              "low_carbon_share_energy": "Low-carbon share of energy (%)"}
        sc.update_xaxes(title_text=AX.get(xcol, xcol), title_font=dict(color=C["dim"]))
        sc.update_yaxes(title_text=AX.get(ycol, ycol), title_font=dict(color=C["dim"]))
        st.plotly_chart(sc, width="stretch", config={"displayModeBar": False})
note("Each point is one year, coloured from early (blue) to recent (orange). "
     "Shows association over time, not cause and effect.")
