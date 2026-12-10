import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import C, FUEL, SEQ_WARM, country_year, fmt_mt, header, names, note, style
from globe3d import globe, ramp

header("Global Overview",
       "Who emits the most CO₂, how that is changing, and where it comes from. "
       "Click a country on the globe or in the table to inspect it.")

cy = country_year()
years = sorted(cy.year.unique())
nm = names()

# camera: lat, lng, distance (globe radii)
REGIONS = {"Global": (18, 15, 2.15), "Americas": (12, -80, 1.85), "Europe": (50, 14, 1.35),
           "Africa": (2, 20, 1.75), "Asia": (30, 95, 1.75), "Oceania": (-22, 140, 1.7)}
METRICS = {
    "Total CO₂ (Mt)": "co2_mt",
    "CO₂ per person (t)": "co2_per_capita",
    "Change vs previous year (%)": "co2_growth_prct",
    "Share of global CO₂ (%)": "share_global_co2",
}
TEXTURES = {"Satellite": "satellite", "Night lights": "night"}

# ---------------------------------------------------------------- controls
c1, c2, c3 = st.columns([5.2, 3, 1.3], vertical_alignment="bottom")
region = c1.segmented_control("Region", list(REGIONS), default="Global",
                              label_visibility="collapsed") or "Global"
metric_label = c2.selectbox("Metric", list(METRICS), label_visibility="collapsed")
year = c3.selectbox("Year", years[::-1], index=0, label_visibility="collapsed")
metric = METRICS[metric_label]

yr = cy[cy.year == year].copy()
prev = cy[cy.year == year - 1].set_index("iso3")
ranked = yr.dropna(subset=["co2_mt"]).sort_values("co2_mt", ascending=False).reset_index(drop=True)
ranked["rank"] = np.arange(1, len(ranked) + 1)
rank_of = dict(zip(ranked.iso3, ranked["rank"]))


# ---------------------------------------------------------------- global series
@st.cache_data(show_spinner=False)
def global_series(_cy, n):
    g = _cy.groupby("year").agg(co2=("co2_mt", "sum"), coal=("coal_co2", "sum"),
                                oil=("oil_co2", "sum"), gas=("gas_co2", "sum"))
    pop = _cy.dropna(subset=["co2_mt", "population"]).groupby("year")
    g["per_person"] = pop.co2_mt.sum() * 1e6 / pop.population.sum()
    g["fossil_share"] = (g.coal + g.oil + g.gas) / g.co2 * 100
    g["top10_share"] = _cy.groupby("year").co2_mt.apply(lambda s: s.nlargest(10).sum()) / g.co2 * 100
    return g


gs = global_series(cy, len(cy))
spark = gs.loc[max(1990, years[0]):year]


def pct(a, b):
    return (a / b - 1) * 100 if b else np.nan


# ---------------------------------------------------------------- insights
def insights():
    out = []
    tot = gs.co2.get(year)
    before = gs.co2.loc[:year - 1]
    change = pct(tot, gs.co2.get(year - 1, np.nan))
    if len(before) and tot >= before.max():
        out.append(("Record", f"World CO₂ reached <b>{tot / 1000:.1f} Gt</b> in {year} "
                              f"({change:+.1f}%), the highest on record."))
    elif len(before):
        peak_year = int(before.idxmax())
        out.append(("Below peak", f"World CO₂ was <b>{tot / 1000:.1f} Gt</b> in {year}, "
                                  f"{(1 - tot / before.max()) * 100:.1f}% below the {peak_year} peak."))
    if len(ranked) > 2:
        top = ranked.iloc[0]
        rest = ranked.co2_mt.iloc[1:].cumsum().values
        k = int((rest < top.co2_mt).sum())
        out.append(("Concentration",
                    f"<b>{html.escape(top.country)}</b> emitted <b>{top.co2_mt / tot * 100:.0f}%</b> of the "
                    f"world's CO₂{f' - more than the next {k} countries combined' if k >= 2 else ''}."))
    if len(prev):
        delta = (ranked.set_index("iso3").co2_mt - prev.co2_mt).dropna()
        if len(delta):
            up, down = delta.idxmax(), delta.idxmin()
            text = f"Largest rise: <b>{html.escape(nm.get(up, up))}</b> ({delta[up]:+,.0f} Mt)"
            if delta[down] < 0:
                text += f". Largest fall: <b>{html.escape(nm.get(down, down))}</b> ({delta[down]:+,.0f} Mt)"
            out.append((f"Change vs {year - 1}", text + "."))
    return out


st.markdown('<div class="insights">' + "".join(
    f'<div class="insight"><span class="tag">{t}</span>{body}</div>' for t, body in insights())
    + "</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("World CO₂", f"{gs.co2[year] / 1000:.2f} Gt",
          f"{pct(gs.co2[year], gs.co2.get(year - 1)):+.1f}% vs {year - 1}", delta_color="inverse",
          chart_data=(spark.co2 / 1000).round(2).tolist(), chart_type="area",
          help="Fossil CO₂ from the countries in the dataset (no aggregates), 1990 onward in the chart.")
k2.metric("CO₂ per person", f"{gs.per_person[year]:.2f} t",
          f"{pct(gs.per_person[year], gs.per_person.get(year - 1)):+.1f}%", delta_color="inverse",
          chart_data=spark.per_person.round(3).tolist(), chart_type="line")
k3.metric("From coal · oil · gas", f"{gs.fossil_share[year]:.1f}%",
          f"{gs.fossil_share[year] - gs.fossil_share.get(year - 1, np.nan):+.1f} pts",
          delta_color="inverse", chart_data=spark.fossil_share.round(2).tolist(), chart_type="line",
          help="The rest is cement production, gas flaring and other industry.")
k4.metric("Top 10 emitters' share", f"{gs.top10_share[year]:.1f}%",
          f"{gs.top10_share[year] - gs.top10_share.get(year - 1, np.nan):+.1f} pts",
          delta_color="off", chart_data=spark.top10_share.round(2).tolist(), chart_type="line",
          help="How concentrated emissions are: the share of world CO₂ from the 10 largest emitters.")


# ---------------------------------------------------------------- selection
def select(iso):
    st.session_state["iso3"] = iso
    st.session_state["ov_country"] = iso


options = ranked.iso3.tolist()
selected = st.session_state.get("iso3")
if selected not in options:
    selected = options[0]
if st.session_state.get("ov_country") not in options:
    st.session_state["ov_country"] = selected


# ---------------------------------------------------------------- globe values
def globe_values():
    yi = yr.set_index("iso3")
    raw = yi[metric]
    vals = {}
    share = yi.co2_mt / gs.co2[year] * 100
    # saturated heat scale: dark red -> orange -> yellow. Natural land in the satellite
    # image is tan/green, so data colour never looks like terrain.
    warm = [(0, "#6B1414"), (0.4, "#C2301C"), (0.75, "#F2701A"), (1, "#FDE68A")]
    if metric == "co2_mt":
        lo, hi = -1.0, float(np.log10(raw.max()))
        t_of = lambda v: (np.log10(max(v, 0.1)) - lo) / (hi - lo)
        alt_of = lambda v: 0.006 + 0.11 * np.sqrt(v / raw.max())
        legend = {"title": "Total CO₂, Mt (log scale)",
                  "stops": [ramp(warm, t, 0.95) for t in np.linspace(0, 1, 6)],
                  "ticks": ["0.1", "10", "1,000", f"{raw.max():,.0f}"]}
    elif metric == "co2_growth_prct":
        lim = 10.0
        div = [(0, "#3987E5"), (0.5, "#5A6272"), (1, "#E5534B")]
        t_of = lambda v: (np.clip(v, -lim, lim) + lim) / (2 * lim)
        alt_of = lambda v: 0.006 + 0.04 * min(abs(v) / lim, 1)
        legend = {"title": f"Change vs {year - 1}, %",
                  "stops": [ramp(div, t, 0.95) for t in np.linspace(0, 1, 5)],
                  "ticks": [f"−{lim:.0f}", "0", f"+{lim:.0f}"]}
    else:
        top = float(np.nanpercentile(raw, 97)) if raw.notna().any() else 1.0
        t_of = lambda v: v / top
        alt_of = lambda v: 0.006 + 0.09 * np.sqrt(min(v / top, 1.2))
        legend = {"title": metric_label,
                  "stops": [ramp(warm, t, 0.95) for t in np.linspace(0, 1, 6)],
                  "ticks": ["0", f"{top / 2:,.1f}", f"{top:,.1f}+"]}
    for iso, v in raw.dropna().items():
        if metric == "co2_growth_prct":
            colour = ramp(div, t_of(v), 0.55 + 0.35 * min(abs(v) / lim, 1))
            value = f"{v:+.1f}%"
        else:
            t = float(np.clip(t_of(v), 0, 1))
            colour = ramp(warm, t, 0.12 + 0.8 * t ** 2)   # small emitters stay see-through
            value = {"co2_mt": fmt_mt(v), "co2_per_capita": f"{v:.2f} t",
                     "share_global_co2": f"{v:.2f}%"}[metric]
        row = yi.loc[iso]
        rank = rank_of.get(iso)
        tip = (f'<div class="ci-tip"><b>{html.escape(str(row.country))}</b>'
               f'<br><span>{metric_label}:</span> <span class="v">{value}</span>')
        if metric != "co2_mt" and pd.notna(row.co2_mt):
            tip += f'<br><span>Total:</span> <span class="v">{fmt_mt(row.co2_mt)}</span>'
        if rank:
            tip += f'<br><span>Rank #{rank} of {len(ranked)} · {share.get(iso, 0):.1f}% of world</span>'
        vals[iso] = {"c": colour, "a": round(float(alt_of(v)), 4), "t": tip + "</div>"}
    return vals, legend


# ---------------------------------------------------------------- globe + country card
left, right = st.columns([1.75, 1], gap="medium")

with left:
    texture = st.segmented_control("Globe", list(TEXTURES), default="Satellite",
                                   label_visibility="collapsed", key="ov_texture") or "Satellite"
    values, legend = globe_values()
    lat, lng, alt = REGIONS[region]
    globe(values, selected=selected, style=TEXTURES[texture], legend=legend, height=560,
          region={"key": region, "lat": lat, "lng": lng, "altitude": alt}, on_select=select)

with right, st.container(border=True):
    pick = st.selectbox("Find a country", options, key="ov_country",
                        format_func=lambda i: f"{nm.get(i, i)}", on_change=lambda: select(
                            st.session_state["ov_country"]))
    sel = ranked.set_index("iso3").loc[pick]
    hist = cy[(cy.iso3 == pick) & (cy.year.between(1990, year))].sort_values("year")
    st.markdown(f"### {html.escape(str(sel.country))}")
    st.caption(f"#{int(sel['rank'])} of {len(ranked)} emitters in {year} · "
               f"{sel.co2_mt / gs.co2[year] * 100:.2f}% of world CO₂")
    p_prev = prev.co2_mt.get(pick, np.nan)
    st.metric(f"CO₂ in {year}", fmt_mt(sel.co2_mt),
              f"{pct(sel.co2_mt, p_prev):+.1f}% vs {year - 1}" if pd.notna(p_prev) else None,
              delta_color="inverse", chart_data=hist.co2_mt.fillna(0).round(1).tolist(),
              chart_type="area")
    a, b = st.columns(2)
    if pd.notna(sel.co2_per_capita):
        ratio = sel.co2_per_capita / gs.per_person[year]
        a.metric("Per person", f"{sel.co2_per_capita:.1f} t", f"{ratio:.1f}× world avg",
                 delta_color="off", delta_arrow="off")
    if pd.notna(sel.get("low_carbon_share_energy", np.nan)):
        then = hist.set_index("year").low_carbon_share_energy.get(year - 10, np.nan)
        b.metric("Low-carbon", f"{sel.low_carbon_share_energy:.0f}%",
                 f"{sel.low_carbon_share_energy - then:+.0f} vs {year - 10}" if pd.notna(then) else None,
                 help="Nuclear + renewables, share of primary energy.")

    mix = {label: (sel[col] if pd.notna(sel[col]) else 0, colr) for col, (label, colr) in FUEL.items()}
    total = sum(v for v, _ in mix.values())
    if total > 0:
        bar = go.Figure()
        for label, (v, colr) in mix.items():
            if v > 0:
                bar.add_trace(go.Bar(x=[v / total * 100], y=[""], orientation="h", name=label,
                                     marker=dict(color=colr, line=dict(color=C["panel"], width=2)),
                                     hovertemplate=f"{label}: %{{x:.1f}}% ({v:,.1f} Mt)<extra></extra>"))
        style(bar, height=104).update_layout(barmode="stack", margin=dict(l=0, r=0, t=34, b=0),
                                             legend=dict(y=1.0, yanchor="bottom", traceorder="normal",
                                                         font=dict(size=11), itemwidth=30),
                                             bargap=0.1)
        bar.update_xaxes(range=[0, 100], showgrid=False, showticklabels=False, zeroline=False)
        bar.update_yaxes(showticklabels=False, showgrid=False)
        st.markdown("<div class='caption-note'>Where its CO₂ comes from</div>", unsafe_allow_html=True)
        st.plotly_chart(bar, width="stretch", config={"displayModeBar": False})
    if st.button("Open country analysis  →", type="primary", width="stretch"):
        st.session_state["iso3"] = pick
        st.switch_page("views/country.py")

note("Countries in the dataset only - continent and income-group aggregates are excluded so "
     "nothing is double counted. Height and colour show the selected metric; countries without "
     "data for the year are left clear. Earth imagery: NASA Blue Marble / Black Marble.")

# ---------------------------------------------------------------- table + global mix
st.write("")
t_left, t_right = st.columns([1.1, 1], gap="medium")

with t_left:
    st.markdown(f"### Largest emitters, {year}")
    top = ranked.head(15).copy()
    trend = cy[cy.year.between(2000, year) & cy.iso3.isin(top.iso3)].sort_values("year")
    lines = trend.groupby("iso3").co2_mt.apply(lambda s: s.round(1).fillna(0).tolist())
    top["trend"] = top.iso3.map(lines)
    top["share"] = top.co2_mt / gs.co2[year] * 100
    top["change"] = [pct(v, prev.co2_mt.get(i, np.nan)) for i, v in zip(top.iso3, top.co2_mt)]
    st.session_state["_ov_top"] = top.iso3.tolist()

    def _row_picked():
        rows = st.session_state["ov_table"].selection.rows
        if rows:
            select(st.session_state["_ov_top"][rows[0]])

    st.dataframe(
        top[["rank", "country", "co2_mt", "share", "change", "trend"]], hide_index=True,
        height=36 + 35 * len(top), key="ov_table", on_select=_row_picked,
        selection_mode="single-row",
        column_config={
            "rank": st.column_config.NumberColumn("#", width=40),
            "country": st.column_config.TextColumn("Country"),
            "co2_mt": st.column_config.NumberColumn("CO₂ (Mt)", format="%,.0f"),
            "share": st.column_config.ProgressColumn("Share of world", format="%.1f%%", width=140,
                                                     min_value=0, max_value=float(top.share.max())),
            "change": st.column_config.NumberColumn(f"vs {year - 1}", format="%+.1f%%"),
            "trend": st.column_config.AreaChartColumn("Since 2000", width=90),
        })
    note("Select a row to show that country on the globe and in the card above.")

with t_right:
    st.markdown("### Where the world's CO₂ comes from")
    g = cy[cy.year >= 1950].groupby("year")[list(FUEL)].sum()
    fig = go.Figure()
    for col, (label, colr) in FUEL.items():
        fig.add_trace(go.Scatter(x=g.index, y=g[col] / 1000, name=label, stackgroup="one",
                                 line=dict(width=0.6, color=colr), fillcolor=colr,
                                 hovertemplate=f"{label}: %{{y:.2f}} Gt<extra></extra>"))
    if year < g.index.max():
        fig.add_vline(x=year, line_color=C["muted"], line_dash="dot", line_width=1)
    style(fig, height=36 + 35 * 15 - 40).update_layout(hovermode="x unified")
    fig.update_yaxes(title_text="Gt CO₂ per year", title_font=dict(color=C["dim"], size=11))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    biggest = g.loc[year].idxmax()
    note(f"{FUEL[biggest][0]} was the largest single source in {year} "
         f"({g.loc[year, biggest] / g.loc[year].sum() * 100:.0f}%). "
         "Fossil CO₂ only; land-use change is not included.")
