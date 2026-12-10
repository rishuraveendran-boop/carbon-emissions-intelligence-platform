import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import C, country_year, names, note, pick_country, style
from footprint import Activity, compute

st.title("Carbon Footprint Calculator")
st.caption("An estimate of one person's yearly emissions from everyday activities.")

cy = country_year()
nm = names()
grid = cy.dropna(subset=["carbon_intensity_elec"]).sort_values("year").groupby("iso3").last()
opts = [i for i in cy[cy.year == cy.year.max()].sort_values("co2_mt", ascending=False).iso3
        if i in grid.index]

left, right = st.columns([2, 3], gap="large")

with left:
    iso = pick_country("Where you live (sets the electricity factor)", opts, key="fp_pick")
    g = grid.loc[iso]
    note(f"{nm.get(iso, iso)} grid: <b>{g.carbon_intensity_elec:.0f} g CO₂e per kWh</b> "
         f"({int(g.year)}).")

    st.markdown("### Home")
    hh = st.number_input("People in your household", 1, 20, 4,
                         help="Home electricity and cooking gas are split equally between them.")
    elec = st.number_input("Household electricity (kWh per month)", 0.0, 10_000.0, 200.0, 10.0,
                           help="On your electricity bill as 'units consumed'.")
    cyl = st.number_input("LPG cylinders per year", 0.0, 60.0, 8.0, 1.0)
    cyl_kg = st.number_input("Gas per cylinder (kg)", 1.0, 50.0, 14.2, 0.1,
                             help="A standard Indian domestic cylinder holds 14.2 kg.")

    st.markdown("### Getting around")
    c1, c2 = st.columns(2)
    car_km = c1.number_input("Car (km per week)", 0.0, 5_000.0, 0.0, 10.0)
    car_kmpl = c2.number_input("Car mileage (km/L)", 1.0, 50.0, 15.0, 0.5)
    car_fuel = st.radio("Car fuel", ["petrol", "diesel"], horizontal=True)
    c3, c4 = st.columns(2)
    bike_km = c3.number_input("Two-wheeler (km per week)", 0.0, 3_000.0, 70.0, 10.0)
    bike_kmpl = c4.number_input("Two-wheeler mileage (km/L)", 1.0, 120.0, 45.0, 1.0)

    st.markdown("### Flights per year")
    f1, f2, f3 = st.columns(3)
    dom = f1.number_input("Domestic trips", 0, 100, 1, help="Return trips")
    shr = f2.number_input("Short-haul int'l", 0, 100, 0, help="Return trips under 3,700 km")
    lng = f3.number_input("Long-haul int'l", 0, 100, 0, help="Return trips")
    with st.expander("Typical one-way distances used"):
        d_dom = st.number_input("Domestic (km)", 100, 4_000, 1_200, 50)
        d_shr = st.number_input("Short-haul (km)", 500, 3_700, 2_500, 100)
        d_lng = st.number_input("Long-haul (km)", 3_700, 16_000, 7_500, 100)

act = Activity(household_size=hh, electricity_kwh_month=elec, grid_g_per_kwh=float(g.carbon_intensity_elec),
               lpg_kg_year=cyl * cyl_kg, car_km_week=car_km, car_km_per_l=car_kmpl,
               car_fuel=car_fuel, bike_km_week=bike_km, bike_km_per_l=bike_kmpl,
               flights_domestic_km=dom * 2 * d_dom, flights_short_km=shr * 2 * d_shr,
               flights_long_km=lng * 2 * d_lng)
rows = pd.DataFrame(compute(act))
total_t = rows.kg_co2e.sum() / 1000 if len(rows) else 0.0

latest = cy[cy.iso3 == iso].dropna(subset=["co2_per_capita"]).iloc[-1]
yr = cy[cy.year == latest.year].dropna(subset=["co2_mt", "population"])
world_pc = yr.co2_mt.sum() * 1e6 / yr.population.sum()

with right:
    k = st.columns(3)
    k[0].metric("Your estimate (per year)", f"{total_t:.2f} t", help="Tonnes of CO₂e per year.")
    k[1].metric(f"{nm.get(iso, iso)} per person", f"{latest.co2_per_capita:.2f} t",
                help="National territorial CO₂ divided by population - includes industry, "
                     "power for businesses, freight. Not directly comparable.")
    k[2].metric("World per person", f"{world_pc:.2f} t")

    if len(rows):
        r = rows.sort_values("kg_co2e")
        fig = go.Figure(go.Bar(x=r.kg_co2e / 1000, y=r.category, orientation="h",
                               marker_color=C["warm"],
                               text=[f"{v / 1000:.2f} t" for v in r.kg_co2e],
                               textposition="outside", textfont=dict(color=C["muted"]),
                               cliponaxis=False))
        style(fig, height=60 + 48 * len(r), legend=False)
        fig.update_xaxes(title_text="t CO₂e per year", title_font=dict(color=C["dim"]),
                         range=[0, r.kg_co2e.max() / 1000 * 1.25])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.markdown("### How it was calculated")
        show = rows.assign(t=rows.kg_co2e / 1000)[
            ["category", "quantity", "unit", "factor", "factor_unit", "t", "source"]]
        show.columns = ["Activity", "Amount", "Unit", "Factor", "Factor unit", "t CO₂e", "Source"]
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "Amount": st.column_config.NumberColumn(format="%,.0f"),
            "Factor": st.column_config.NumberColumn(format="%.4f"),
            "t CO₂e": st.column_config.NumberColumn(format="%.3f")})
    else:
        st.info("Enter at least one activity.")

    st.markdown("### What it would cost at a carbon price")
    price = st.slider("Carbon price (US$ per tonne CO₂e)", 0, 200, 50, 5, key="fp_price")
    st.metric("Illustrative yearly cost", f"${total_t * price:,.0f}")
    note("Covers the activities above only - not food, shopping, or the share of national "
         "infrastructure every resident uses - so it is not a complete footprint. Flight factors "
         "include non-CO₂ effects (contrails, high-altitude NOx); vehicle factors are tailpipe "
         "CO₂ only. The carbon cost is for scale, not a tax estimate.")
