import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import C, ORIGIN, country_year, fmt_mt, forecaster, names, note, pick_country, style
from forecast import FEATURE_LABELS as FEAT_LABEL

st.title("Emission Prediction")
st.caption("What might emissions look like in the future? Baseline forecast with no new policy assumed.")

fc = forecaster()
cy = country_year()
meta = fc.meta
ev = pd.DataFrame(meta["evaluation"])
opts = [i for i in cy[cy.year == ORIGIN].sort_values("co2_mt", ascending=False).iso3
        if i in set(fc.countries())]

c1, c2, c3 = st.columns([2, 2, 1])
with c1:
    iso = pick_country("Country", opts, key="pred_pick")
horizon = c2.select_slider("Forecast to", options=[2027, 2030, 2032, 2035, 2037, 2040],
                           value=2032)
smooth = c3.toggle("Smooth path", value=True,
                   help="Reconcile the separate horizon models into one consistent curve.")

path = fc.baseline(iso, origin=ORIGIN, to_year=horizon, smooth=smooth, anchor=True)
anchor = path.attrs.get("anchor_year", ORIGIN)
hist = cy[(cy.iso3 == iso) & (cy.year >= 1990) & (cy.year <= anchor)][["year", "co2_mt"]]

# typical error from the held-out test, by years ahead
err_h = ev.horizon.to_numpy()
err_v = ev.medape_model.to_numpy() / 100
path["k"] = path.year - anchor
path["band"] = np.where(path.k.between(1, err_h.max()),
                        np.interp(path.k, err_h, err_v), np.nan)

fig = go.Figure()
fig.add_trace(go.Scatter(x=hist.year, y=hist.co2_mt, name="Observed",
                         line=dict(color=C["observed"], width=2.4)))
b = path[path.band.notna()]
fig.add_trace(go.Scatter(
    x=list(b.year) + list(b.year[::-1]),
    y=list(b.co2_mt * (1 + b.band)) + list((b.co2_mt * (1 - b.band))[::-1]),
    fill="toself", fillcolor="rgba(232,146,106,0.15)", line=dict(width=0), mode="lines",
    name="Typical error (held-out test)", hoverinfo="skip"))
styles = {"forecast": ("solid", "Forecast"), "unvalidated": ("dash", "Not validated (11–15 yrs)"),
          "extrapolated": ("dot", "Extrapolated (15+ yrs)")}
start = path[path.status == "observed"]
for status, (dash, label) in styles.items():
    seg = path[path.status == status]
    if seg.empty:
        continue
    prev = path[path.year == seg.year.min() - 1]
    seg = pd.concat([prev, seg])
    fig.add_trace(go.Scatter(x=seg.year, y=seg.co2_mt, name=label, mode="lines",
                             line=dict(color=C["warm"], width=2.5, dash=dash),
                             hovertemplate="%{x}: %{y:,.0f} Mt<extra></extra>"))
fig.add_vline(x=anchor, line_dash="dot", line_color=C["dim"], line_width=1)
fig.add_annotation(x=anchor, y=1, yref="paper", text=" forecast from " + str(anchor),
                   showarrow=False, xanchor="left", font=dict(color=C["dim"], size=11))
style(fig, height=430).update_yaxes(title_text="Mt CO₂", title_font=dict(color=C["dim"]))

left, right = st.columns([3, 2], gap="medium")
with left:
    st.markdown("### Observed and forecast")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    note(f"The shaded band is the median error the model made on years it never saw "
         f"during testing - half of held-out forecasts fell inside it. The models start from "
         f"{ORIGIN} (the last year with GDP data); the path is then rescaled to pass through the "
         f"observed {anchor} value (factor {path.attrs.get('anchor_factor', 1):.3f}), so years "
         f"already known are not forecast.")

with right:
    end = path.iloc[-1]
    obs_last = cy[(cy.iso3 == iso)].dropna(subset=["co2_mt"]).iloc[-1]
    st.markdown("### Forecast summary")
    m1, m2 = st.columns(2)
    m1.metric(f"Forecast {int(end.year)}", fmt_mt(end.co2_mt))
    a_val = float(path.loc[path.year == anchor, "co2_mt"].iloc[0])
    m2.metric(f"vs {anchor}", f"{(end.co2_mt / a_val - 1) * 100:+.0f}%")
    m3, m4 = st.columns(2)
    m3.metric("Average annual change", f"{((end.co2_mt / a_val) ** (1 / max(end.year - anchor, 1)) - 1) * 100:+.2f}%")
    m4.metric(f"Latest observed ({int(obs_last.year)})", fmt_mt(obs_last.co2_mt))

    st.markdown("### How good is the model?")
    tbl = ev[["horizon", "medape_model", "medape_flat", "medape_trend", "direction_pct"]].copy()
    tbl.columns = ["Years ahead", "Model", "Flat", "Trend", "Direction right"]
    for c in ["Model", "Flat", "Trend", "Direction right"]:
        tbl[c] = tbl[c].map(lambda v: f"{v:.1f}%")
    st.dataframe(tbl, hide_index=True, width="stretch")
    note("Median % error on held-out years. <b>Flat</b> = emissions stay at today's level; "
         "<b>Trend</b> = last five years' growth continues. The model only beats both "
         "from about five years out - one-year-ahead emissions are mostly noise.")

st.markdown("### What drives this forecast")
contrib, _, h = fc.explain(iso, ORIGIN, horizon=10)
method = f"SHAP values for this country's {h}-year model"

top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(10)[::-1]
sf = go.Figure(go.Bar(
    x=top.values * 100,
    y=[FEAT_LABEL.get(i, i.replace("_", " ")) for i in top.index], orientation="h",
    marker_color=[C["warm"] if v > 0 else C["accent"] for v in top.values],
    hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
style(sf, height=360, legend=False).update_xaxes(
    title_text="Effect on forecast annual growth (percentage points)",
    title_font=dict(color=C["dim"]))
st.plotly_chart(sf, width="stretch", config={"displayModeBar": False})
note(f"Shown: {method}. Orange pushes the forecast up, blue pushes it down. "
     "This explains the model's behaviour; it is not evidence of cause and effect. "
     "<b>Era (calendar year)</b> captures the global shift toward slower emissions growth in "
     "recent decades; a tree model cannot extrapolate it, so future years are treated like the "
     "most recent era it saw. Removing it made held-out forecasts 0.3–1 point worse.")
