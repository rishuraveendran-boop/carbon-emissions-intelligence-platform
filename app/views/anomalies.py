import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import C, annual_flags, country_year, fmt_mt, names, note, pick_country, style, weekly

st.title("Anomaly Detection")
st.caption("Is an emission pattern unusual relative to its own history?")

st.info("A flag means **unusual relative to the baseline**. It is not evidence of an incident, "
        "a data error or a policy effect - those need a person to check.", icon="ℹ️")

tab_a, tab_w, tab_l = st.tabs(["Annual · 1960–2024", "Weekly by sector · 2019–2026",
                               "Live air quality"])

SEV = {"High": C["high"], "Medium": C["medium"]}

# ------------------------------------------------------------------ annual
with tab_a:
    flags = annual_flags()
    cy = country_year()
    k = st.columns(4)
    k[0].metric("Flagged country-years", f"{len(flags):,}")
    k[1].metric("High severity", f"{(flags.severity == 'High').sum():,}")
    k[2].metric("Countries with a flag", f"{flags.iso3.nunique():,}")
    per_year = flags.groupby("year").size()
    k[3].metric("Busiest year", f"{per_year.idxmax()}", f"{per_year.max()} flags",
                delta_color="off")

    st.markdown("### Flags per year")
    fy = go.Figure(go.Bar(x=per_year.index, y=per_year.values, marker_color=C["warm"],
                          hovertemplate="%{x}: %{y} flags<extra></extra>"))
    for yr, label in [(1981, "early-80s recession"), (1991, "USSR collapse"), (2009, "financial crisis"),
                      (2020, "COVID-19")]:
        fy.add_annotation(x=yr, y=per_year.get(yr, 0), text=label, showarrow=True,
                          arrowcolor=C["dim"], font=dict(color=C["muted"], size=11), ay=-28)
    style(fy, height=240, legend=False)
    st.plotly_chart(fy, width="stretch", config={"displayModeBar": False})
    note("Global shocks show up as many countries flagged in the same year. The 1970 cluster "
         "likely reflects a change in how small-country fossil data were compiled, not a real event.")

    st.markdown("### A country's history")
    opts = flags.groupby("iso3").size().sort_values(ascending=False).index.tolist()
    big = cy[cy.year == cy.year.max()].nlargest(30, "co2_mt").iso3.tolist()
    opts = [i for i in big if i in opts] + [i for i in opts if i not in big]
    c1, _ = st.columns([2, 3])
    with c1:
        iso = pick_country("Country", opts, key="anom_pick")
    s = cy[(cy.iso3 == iso) & (cy.year >= 1960)]
    f = flags[flags.iso3 == iso]
    fig = go.Figure(go.Scatter(x=s.year, y=s.co2_mt, name="CO₂", mode="lines",
                               line=dict(color=C["observed"], width=2.2)))
    for sev, col in SEV.items():
        x = f[f.severity == sev]
        fig.add_trace(go.Scatter(
            x=x.year, y=x.co2_mt, mode="markers", name=f"{sev} flag",
            marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color=col, width=2.5)),
            customdata=x.growth * 100,
            hovertemplate="%{x}: %{y:,.1f} Mt<br>change %{customdata:+.1f}%<extra></extra>"))
    style(fig, height=330).update_yaxes(title_text="Mt CO₂", title_font=dict(color=C["dim"]))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    t = f[["year", "growth", "robust_z", "iforest_score", "severity", "direction"]].copy()
    t["growth"] = (t.growth * 100).round(1)
    t.columns = ["Year", "Change %", "Robust z", "Isolation score", "Severity", "Direction"]
    st.dataframe(t.sort_values("Year", ascending=False), hide_index=True,
                 width="stretch",
                 column_config={"Robust z": st.column_config.NumberColumn(format="%.1f"),
                                "Isolation score": st.column_config.NumberColumn(format="%.3f")})
    note("<b>Robust z</b>: distance from the median growth of the previous 15 years, in MAD units. "
         "<b>Isolation score</b>: how easily an Isolation Forest separates this year from all "
         "others. High = both methods agree; Medium = one of them.")

# ------------------------------------------------------------------ weekly
with tab_w:
    w, ev = weekly()
    LABEL = {"WORLD": "World", "ROW": "Rest of world", "EU27": "EU-27"}
    lead = ["WORLD", "China", "United States", "India", "EU27", "ROW"]
    countries = [c for c in lead if c in set(w.country)] + \
        sorted(c for c in w.country.unique() if c not in lead)
    sectors = sorted(w.sector.unique())
    c1, c2 = st.columns(2)
    country = c1.selectbox("Country / region", countries, index=0,
                           format_func=lambda c: LABEL.get(c, c))
    sector = c2.selectbox("Sector", sectors, index=sectors.index("Ground Transport"))

    s = w[(w.country == country) & (w.sector == sector)].sort_values("week_start")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.week_start, y=s.baseline, name="Expected (seasonal baseline)",
                             line=dict(color=C["dim"], width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=s.week_start, y=s.mtco2_week, name="Actual",
                             line=dict(color=C["observed"], width=1.8)))
    for sev, col in SEV.items():
        x = s[s.flag & (s.severity == sev)]
        fig.add_trace(go.Scatter(x=x.week_start, y=x.mtco2_week, mode="markers",
                                 name=f"{sev} flag", marker=dict(color=col, size=8),
                                 customdata=x.pct_vs_baseline,
                                 hovertemplate="%{x|%d %b %Y}<br>%{customdata:+.1f}% vs expected<extra></extra>"))
    cal = s[s.calendar_effect]
    fig.add_trace(go.Scatter(x=cal.week_start, y=cal.mtco2_week, mode="markers",
                             name="Holiday week (not scored)",
                             marker=dict(color=C["dim"], size=6, symbol="x")))
    style(fig, height=360).update_yaxes(title_text="Mt CO₂ per week",
                                        title_font=dict(color=C["dim"]))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    note("Expected = the same weeks in up to three prior years, adjusted for this year's level. "
         "The first year (2019) has nothing to compare against, so it is not scored. "
         "Christmas–New Year, and Lunar New Year for China, are labelled rather than flagged.")

    st.markdown("### Largest events")
    f1, f2, f3 = st.columns(3)
    scope = f1.radio("Scope", ["Countries", "World total"], horizontal=True)
    sev = f2.multiselect("Severity", ["High", "Medium"], default=["High", "Medium"])
    sec = f3.multiselect("Sector", sectors, default=sectors)
    e = ev[(ev.country == "WORLD") if scope == "World total" else (ev.country != "WORLD")]
    e = e[e.severity.isin(sev) & e.sector.isin(sec)].head(40)
    e = e.assign(country=e.country.map(lambda c: LABEL.get(c, c)))
    show = e[["country", "sector", "start", "end", "weeks", "excess_mt", "peak_pct",
              "direction", "severity"]].copy()
    show.columns = ["Where", "Sector", "From", "To", "Weeks", "Excess (Mt)", "Peak vs expected %",
                    "Direction", "Severity"]
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={
                     "From": st.column_config.DateColumn(format="D MMM YYYY"),
                     "To": st.column_config.DateColumn(format="D MMM YYYY"),
                     "Excess (Mt)": st.column_config.NumberColumn(format="%+.1f"),
                     "Peak vs expected %": st.column_config.NumberColumn(format="%+.0f%%")})
    note("Consecutive flagged weeks are merged into one event and ranked by excess emissions "
         "(actual minus expected, in Mt) - how much it matters, not just how unusual it is.")

# ------------------------------------------------------------------ live
def _us_aqi_band(v):
    if v is None or pd.isna(v):
        return "–", C["dim"]
    for hi, label, col in [(50, "Good", C["low"]), (100, "Moderate", C["medium"]),
                           (150, "Unhealthy for sensitive groups", "#FB923C"),
                           (200, "Unhealthy", C["high"]), (300, "Very unhealthy", "#C084FC")]:
        if v <= hi:
            return label, col
    return "Hazardous", "#9F1239"


def live_openmeteo(lat, lon, place):
    from openmeteo import ATTRIBUTION, OpenMeteoError, assess as om_assess, fetch, \
        store as om_store
    from db import engine as db_engine

    @st.cache_data(ttl=900, show_spinner="Fetching air quality from Open-Meteo...")
    def _fetch(lat, lon):
        return fetch(lat, lon, past_days=31)

    try:
        cur, hourly = _fetch(round(lat, 4), round(lon, 4))
    except OpenMeteoError as exc:
        st.error(str(exc))
        return
    if cur.empty:
        st.info("Open-Meteo returned no data for this point.")
        return
    res = om_assess(cur, hourly)

    if db_engine() is not None:
        try:                       # saving is a side job: never let it break the page
            n = om_store(res, lat, lon, f"{place} (Open-Meteo/CAMS grid)")
            if n:
                st.caption(f"Saved {n} new value(s) to the env_observations table.")
        except Exception as exc:
            st.caption(f"Not saved to the database ({exc.__class__.__name__}) - "
                       "the readings above are unaffected.")

    aqi = cur.attrs.get("us_aqi")
    band, col = _us_aqi_band(aqi)
    k = st.columns(4)
    k[0].metric("US AQI now", f"{aqi:.0f}" if aqi is not None else "–")
    k[0].markdown(f"<span class='pill' style='background:{col}22;color:{col}'>{band}</span>",
                  unsafe_allow_html=True)
    pm = res.set_index("parameter").get("mean_24h", pd.Series(dtype=float)).get("pm25")
    k[1].metric("PM2.5, last 24 h", f"{pm:.1f} µg/m³" if pm is not None and pd.notna(pm) else "–")
    k[2].metric("Unusual vs last 30 days", f"{(res.status == 'Unusual').sum()} of {len(res)}")
    worst = res.x_who_guideline.max()
    k[3].metric("Highest vs WHO 24-h guideline", f"{worst:.1f}×" if pd.notna(worst) else "–")

    when = res.observed_at_utc.iloc[0]
    tbl = res[["display", "value", "mean_24h", "units", "baseline_median", "robust_z",
               "status", "x_who_guideline"]].copy()
    tbl.columns = ["Pollutant", "Now", "Last 24 h mean", "Units", "30-day median",
                   "Robust z", "Status", "× WHO 24-h guideline"]
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "Now": st.column_config.NumberColumn(format="%.1f"),
        "Last 24 h mean": st.column_config.NumberColumn(format="%.1f"),
        "30-day median": st.column_config.NumberColumn(format="%.1f"),
        "Robust z": st.column_config.NumberColumn(format="%.1f"),
        "× WHO 24-h guideline": st.column_config.NumberColumn(format="%.1f×")})

    pick = st.selectbox("Last 30 days", list(res.display),
                        index=list(res.parameter).index("pm25") if "pm25" in set(res.parameter) else 0)
    r = res[res.display == pick].iloc[0]
    now = pd.Timestamp.now(tz="UTC")
    h = hourly[(hourly.parameter == r.parameter) & (hourly.time <= now)]
    fig = go.Figure(go.Scatter(x=h.time, y=h.value, mode="lines", name="Hourly (modelled)",
                               line=dict(color=C["observed"], width=1.4)))
    if pd.notna(r.baseline_median):
        fig.add_hline(y=r.baseline_median, line_dash="dot", line_color=C["muted"],
                      annotation_text="30-day median of daily means",
                      annotation_position="top left", annotation_font_color=C["muted"])
    who = {"pm25": 15, "pm10": 45, "no2": 25, "so2": 40, "o3": 100, "co": 4000}.get(r.parameter)
    if who:
        fig.add_hline(y=who, line_dash="dash", line_color=C["high"], line_width=1,
                      annotation_text="WHO 24-h guideline", annotation_position="bottom right",
                      annotation_font_color=C["high"])
    style(fig, height=300).update_yaxes(title_text=r.units, title_font=dict(color=C["dim"]))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    note(f"<b>Modelled, not measured.</b> Values are CAMS model estimates for the grid cell "
         f"around {cur.attrs.get('grid_lat', lat):.2f}, {cur.attrs.get('grid_lon', lon):.2f} "
         f"(about 45 km across outside Europe), last updated {when:%d %b %Y %H:%M} UTC - not a "
         f"reading from a sensor at that spot. Unusual = the last-24-hour mean is at least 3.5 "
         f"robust standard deviations from the previous 30 days' daily means. WHO comparison uses "
         f"the 2021 24-hour guidelines against the last-24-hour mean. {ATTRIBUTION}.")


def live_openaq(lat, lon, city, radius_km):
    from openaq import OpenAQ, OpenAQError, PARAMS_OF_INTEREST, assess, store
    from db import engine as db_engine

    @st.cache_data(ttl=900, show_spinner="Finding stations...")
    def _near(lat, lon, radius):
        return OpenAQ().locations_near(lat, lon, radius_m=radius)

    @st.cache_data(ttl=600, show_spinner="Fetching latest readings...")
    def _latest(location_id, sensors):
        return OpenAQ().latest(location_id, sensors)

    @st.cache_data(ttl=3600, show_spinner="Fetching 30-day baselines...")
    def _daily(sensor_id):
        return OpenAQ().daily(sensor_id, days=30)

    try:
        locs = _near(lat, lon, radius_km * 1000)
        if locs.empty:
            st.info(f"No OpenAQ stations within {radius_km} km of {city}. "
                    "Try a larger radius or a nearby city.")
        else:
            locs = locs[locs.parameters.map(lambda p: bool(set(p) & set(PARAMS_OF_INTEREST)))]
            fmt = (lambda i: f"{locs.loc[i, 'name']} · {', '.join(locs.loc[i, 'parameters'])}"
                   f" · last seen {locs.loc[i, 'last_seen_utc']:%d %b %Y %H:%M} UTC"
                   if pd.notna(locs.loc[i, "last_seen_utc"]) else locs.loc[i, "name"])
            pick = st.selectbox(f"{len(locs)} station{'s' if len(locs) != 1 else ''} found", locs.index, format_func=fmt)
            loc = locs.loc[pick]
            sensors = [s for s in loc.sensors if s["parameter"] in PARAMS_OF_INTEREST]
            latest = _latest(int(loc.location_id), sensors)
            latest = latest[latest.parameter.isin(PARAMS_OF_INTEREST)]
            base = {int(s): _daily(int(s)) for s in latest.sensor_id.dropna().unique()}
            res = assess(latest, base)

            if db_engine() is not None:
                try:
                    n = store(res, loc.to_dict())
                    if n:
                        st.caption(f"Saved {n} new reading(s) to the env_observations table.")
                except Exception as exc:
                    st.caption(f"Not saved to the database ({exc.__class__.__name__}).")

            k = st.columns(4)
            k[0].metric("Pollutants reported", f"{len(res)}")
            k[1].metric("Current readings", f"{(res.freshness == 'Current').sum()}")
            k[2].metric("Unusual for this station", f"{(res.status == 'Unusual').sum()}")
            worst = res.x_who_guideline.max()
            k[3].metric("Highest vs WHO 24-h guideline",
                        f"{worst:.1f}×" if pd.notna(worst) else "–")

            tbl = res.assign(observed=res.observed_at_utc.dt.strftime("%d %b %H:%M UTC"))
            tbl = tbl[["display", "value", "units", "observed", "age_hours", "freshness",
                       "baseline_median", "robust_z", "status", "x_who_guideline"]]
            tbl.columns = ["Pollutant", "Value", "Units", "Observed", "Age (h)", "Freshness",
                           "30-day median", "Robust z", "Status", "× WHO guideline"]
            st.dataframe(tbl, hide_index=True, width="stretch", column_config={
                "Value": st.column_config.NumberColumn(format="%.2f"),
                "Age (h)": st.column_config.NumberColumn(format="%.1f"),
                "30-day median": st.column_config.NumberColumn(format="%.2f"),
                "Robust z": st.column_config.NumberColumn(format="%.1f"),
                "× WHO guideline": st.column_config.NumberColumn(format="%.1f×")})

            opts = [r for r in res.itertuples() if len(base.get(int(r.sensor_id), [])) > 0]
            if opts:
                which = st.selectbox("Last 30 days", range(len(opts)),
                                     format_func=lambda i: f"{opts[i].display} ({opts[i].units})")
                r = opts[which]
                b = base[int(r.sensor_id)]
                fig = go.Figure(go.Bar(x=b.day, y=b.value, name="Daily mean",
                                       marker_color=C["dim"]))
                fig.add_trace(go.Scatter(x=[r.observed_at_utc], y=[r.value], mode="markers",
                                         name="Latest reading", marker=dict(
                                             size=12, color=C["high"] if r.status == "Unusual"
                                             else C["accent"])))
                if pd.notna(r.baseline_median):
                    fig.add_hline(y=r.baseline_median, line_dash="dot", line_color=C["muted"],
                                  annotation_text="30-day median",
                                  annotation_font_color=C["muted"])
                style(fig, height=300).update_yaxes(title_text=r.units,
                                                    title_font=dict(color=C["dim"]))
                st.plotly_chart(fig, width="stretch",
                                config={"displayModeBar": False})
            note("Unusual = the latest value is at least 3.5 robust standard deviations from "
                 "this station's own 30-day daily median. Stale = older than 6 hours; "
                 "readings are not assessed until they are current. WHO comparison uses the "
                 "2021 24-hour guidelines and only for readings reported in µg/m³.")
    except OpenAQError as exc:
        st.error(str(exc))


with tab_l:
    import os

    st.markdown("### Live air quality")
    note("Air quality describes local air, not national CO₂ emissions; the two are shown side by "
         "side but never combined.")

    CITIES = {"Vellore": (12.9165, 79.1325), "Chennai": (13.0827, 80.2707),
              "Bengaluru": (12.9716, 77.5946), "Delhi": (28.6139, 77.2090),
              "Mumbai": (19.0760, 72.8777), "Kolkata": (22.5726, 88.3639),
              "Hyderabad": (17.3850, 78.4867), "Beijing": (39.9042, 116.4074),
              "London": (51.5072, -0.1276), "New York": (40.7128, -74.0060),
              "Custom coordinates": None}
    has_openaq = bool(os.environ.get("OPENAQ_API_KEY", "").strip())
    sources = ["Open-Meteo (modelled, no key needed)"] + \
        (["OpenAQ (ground stations)"] if has_openaq else [])

    c1, c2, c3 = st.columns([2, 2, 2])
    city = c1.selectbox("Place", list(CITIES), index=0)
    if CITIES[city] is None:
        lat = c2.number_input("Latitude", -90.0, 90.0, 12.9165, format="%.4f")
        lon = c3.number_input("Longitude", -180.0, 180.0, 79.1325, format="%.4f")
    else:
        lat, lon = CITIES[city]
        c2.metric("Coordinates", f"{lat:.2f}, {lon:.2f}")
    if len(sources) > 1:
        source = c3.radio("Data source", sources, index=0)
    else:
        source = sources[0]
        c3.metric("Data source", "Open-Meteo", help="Modelled by CAMS (Copernicus). No API key "
                  "needed. Add OPENAQ_API_KEY to .env to also offer OpenAQ ground stations.")

    if source.startswith("Open-Meteo"):
        live_openmeteo(lat, lon, city)
    else:
        radius_km = st.slider("Station search radius (km)", 5, 25, 25)
        live_openaq(lat, lon, city, radius_km)
