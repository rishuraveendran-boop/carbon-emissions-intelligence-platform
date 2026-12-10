import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (C, ORIGIN, Levers, country_year, engine, fmt_mt, forecaster, names,
                    note, pick_country, style)

st.title("Scenario Analysis")
st.caption("What could happen if the assumptions changed? Modelled outcomes, not policy predictions.")

fc, eng, cy = forecaster(), engine(), country_year()
ok = set(fc.countries()) & set(eng.countries())
opts = [i for i in cy[cy.year == ORIGIN].sort_values("co2_mt", ascending=False).iso3 if i in ok]

top_l, top_r = st.columns([2, 2])
with top_l:
    iso = pick_country("Country", opts, key="scen_pick")
to_year = top_r.select_slider("Scenario year", options=list(range(2030, 2041)), value=2035)

hist_rates, _ = eng.historical_rates(iso)
base_row = eng.base_row(iso)
lc0 = base_row.get("low_carbon_share_energy", np.nan)


def r1(v):
    return round(float(v) * 100, 1)


left, right = st.columns([1, 2], gap="large")

with left:
    st.markdown("### Assumptions")
    note(f"Each slider starts at {iso}'s own trend over the ten years to {int(base_row.year)}. "
         "Leave a slider there and that factor follows its trend, fading toward the global norm.")

    def lever(label, key, lo, hi, helptext):
        d = r1(hist_rates[key])
        d = min(max(d, lo), hi)
        v = st.slider(label, lo, hi, d, 0.1, format="%.1f%%", key=f"{key}_{iso}", help=helptext)
        return None if abs(v - d) < 1e-9 else v / 100, d

    aff, aff_d = lever("Economic growth (GDP per person, /yr)", "affluence", -3.0, 10.0,
                       "Growth in GDP per person each year.")
    pop, pop_d = lever("Population growth (/yr)", "population", -1.5, 4.0,
                       "Population change each year.")
    eff, eff_d = lever("Energy efficiency (energy per $ of GDP, /yr)", "energy_int", -8.0, 3.0,
                       "Negative = less energy needed for each dollar of output.")

    mode = st.radio("Decarbonisation lever", ["Low-carbon share target", "Carbon intensity rate"],
                    horizontal=True)
    lc_target, ci = None, None
    if mode == "Low-carbon share target" and pd.notna(lc0):
        start = round(float(lc0), 1)
        tgt = st.slider(f"Low-carbon share of energy by {to_year}", start, 95.0, start, 0.5,
                        format="%.1f%%", key=f"lc_{iso}",
                        help="Renewables plus nuclear, as a share of primary energy.")
        lc_target = None if abs(tgt - start) < 1e-9 else tgt / 100
        note(f"Starting share {start:.1f}% in {int(base_row.year)}.")
    else:
        if mode == "Low-carbon share target":
            st.warning("No energy-mix data for this country - use the carbon intensity rate.")
        ci, ci_d = lever("Carbon intensity (CO₂ per unit energy, /yr)", "carbon_int", -10.0, 4.0,
                         "Negative = cleaner energy supply.")

    levers = Levers(affluence=aff, population=pop, energy_int=eff, carbon_int=ci,
                    renewable_share_target=lc_target, label="scenario")
    changed = any(v is not None for v in (aff, pop, eff, ci, lc_target))

# ---- compute
base = fc.baseline(iso, origin=ORIGIN, to_year=to_year, anchor=True)
anchor = base.attrs.get("anchor_year", ORIGIN)
res = eng.apply_to_baseline(iso, to_year, levers, base[["year", "co2_mt"]])
# Years up to the anchor have already happened, so the levers start the year
# after it: renormalise the multiplier to 1 at the anchor year.
m_anchor = float(res.loc[res.year == anchor, "multiplier"].iloc[0])
res["multiplier"] = np.where(res.year <= anchor, 1.0, res.multiplier / m_anchor)
res["scenario_co2_mt"] = res.baseline_co2_mt * res.multiplier
s_res, b_res = eng.project(iso, to_year, levers), eng.project(iso, to_year)
hist = cy[(cy.iso3 == iso) & (cy.year >= 2000) & (cy.year <= anchor)]

bfin, sfin = res.baseline_co2_mt.iloc[-1], res.scenario_co2_mt.iloc[-1]
fut = res[res.year > anchor]
avoided = float((fut.baseline_co2_mt - fut.scenario_co2_mt).sum())

with right:
    k = st.columns(4)
    k[0].metric(f"Baseline {to_year}", fmt_mt(bfin))
    k[1].metric(f"Scenario {to_year}", fmt_mt(sfin),
                f"{(sfin / bfin - 1) * 100:+.1f}%" if changed else None,
                help="Change relative to the baseline in the same year.",
                delta_color="inverse")
    a_val = float(res.loc[res.year == anchor, "scenario_co2_mt"].iloc[0])
    k[2].metric(f"vs {anchor}", f"{(sfin / a_val - 1) * 100:+.0f}%")
    k[3].metric(f"Avoided {anchor + 1}–{to_year}",
                f"{avoided / 1000:,.2f} Gt" if abs(avoided) >= 1000 else fmt_mt(avoided))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.year, y=hist.co2_mt, name="Observed",
                             line=dict(color=C["observed"], width=2.3)))
    res = res[res.year >= anchor]
    fig.add_trace(go.Scatter(x=res.year, y=res.baseline_co2_mt, name="Baseline (ML forecast)", mode="lines",
                             line=dict(color=C["warm"], width=2.4, dash="dash")))
    fig.add_trace(go.Scatter(x=res.year, y=res.scenario_co2_mt, name="Scenario", mode="lines",
                             line=dict(color=C["accent"], width=2.8),
                             fill="tonexty" if changed else None,
                             fillcolor="rgba(56,189,248,0.10)"))
    fig.add_vline(x=anchor, line_dash="dot", line_color=C["dim"], line_width=1)
    style(fig, height=380).update_yaxes(title_text="Mt CO₂", title_font=dict(color=C["dim"]))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if not changed:
        st.info("Move a slider to create a scenario - right now it matches the baseline.")
    note(f"Your assumptions take effect from {anchor + 1}; earlier years are observed. "
         "Baseline = the trained forecasting model. Scenario = baseline × the effect of your "
         "assumptions, computed with the Kaya identity (CO₂ = population × GDP per person × "
         "energy per $ × CO₂ per energy).")

st.divider()
w_col, c_col = st.columns([3, 2], gap="large")

with w_col:
    st.markdown(f"### What makes up the difference in {to_year}")
    if not changed:
        st.info("Set at least one assumption to see how each factor contributes.")
    else:
        contrib = eng.lmdi(b_res, s_res, to_year)
        kaya_gap = contrib["total"]
        # LMDI splits the Kaya gap exactly; scale it to the anchored ML gap so the
        # bars add up to the numbers shown above
        scale = (sfin - bfin) / kaya_gap if abs(kaya_gap) > 1e-9 else 0.0
        labels = {"population": "Population", "affluence": "Economic growth",
                  "energy_int": "Energy efficiency", "carbon_int": "Decarbonisation"}
        vals = [contrib[f] * scale for f in labels]
        wf = go.Figure(go.Waterfall(
            x=["Baseline"] + list(labels.values()) + ["Scenario"],
            measure=["absolute"] + ["relative"] * 4 + ["total"],
            y=[bfin] + vals + [0],
            text=[fmt_mt(bfin)] + [f"{v:+,.0f}" for v in vals] + [fmt_mt(sfin)],
            textposition="outside", textfont=dict(color=C["muted"]),
            connector=dict(line=dict(color=C["border"])),
            increasing=dict(marker=dict(color=C["warm"])),
            decreasing=dict(marker=dict(color=C["accent"])),
            totals=dict(marker=dict(color=C["observed"]))))
        style(wf, height=340, legend=False).update_yaxes(title_text="Mt CO₂",
                                                         title_font=dict(color=C["dim"]))
        st.plotly_chart(wf, width="stretch", config={"displayModeBar": False})
        note("Split with LMDI (log-mean Divisia index), which divides the gap exactly between "
             "the four factors. Factors you did not change contribute nothing.")

with c_col:
    st.markdown("### Illustrative carbon cost")
    price = st.slider("Carbon price (US$ per tonne CO₂)", 0, 200, 50, 5)
    m1, m2 = st.columns(2)
    m1.metric(f"Baseline {to_year}", f"${bfin * price / 1e3:,.1f} bn")
    m2.metric(f"Scenario {to_year}", f"${sfin * price / 1e3:,.1f} bn")
    st.metric(f"Value of avoided emissions, {anchor + 1}–{to_year}", f"${avoided * price / 1e3:,.1f} bn")
    note("Emissions × price, for scale only. A real carbon tax depends on which activities a "
         "country taxes, exemptions and thresholds - this is not a tax-liability estimate.")

with st.expander("Assumptions and notes behind this run"):
    rows = []
    for f, lab in [("population", "Population"), ("affluence", "GDP per person"),
                   ("energy_int", "Energy per $ GDP"), ("carbon_int", "CO₂ per unit energy")]:
        rows.append({"Factor": lab, "Historical trend %/yr": r1(hist_rates[f]),
                     "Scenario %/yr": r1(s_res.rates[f]),
                     "Source": "your setting" if (getattr(levers, f) is not None or
                                                 (f == "carbon_int" and lc_target is not None))
                     else "trend, fading to global norm"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for n in s_res.notes:
        st.markdown(f"- {n}")
    st.markdown("- Levers act independently: no rebound effect, and GDP growth does not change "
                "the energy mix by itself.")
