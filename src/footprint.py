"""
footprint.py - Personal carbon footprint: activity x documented emission factor.

    Footprint = sum_i  Activity_i x EmissionFactor_i

Every factor carries its source, unit and scope. Electricity uses the selected
country's grid carbon intensity from the project's own data (OWID, from Ember),
so it differs by country instead of using one global number.
"""

from dataclasses import dataclass

GALLON_L = 3.785411784

FACTORS = {
    # key: (kg CO2e per unit, unit, source)
    "petrol_l": (8.887 / GALLON_L, "kg CO2 per litre",
                 "US EPA, Greenhouse Gas Emissions from a Typical Passenger Vehicle "
                 "(8,887 g CO2 per gallon of gasoline)"),
    "diesel_l": (10.180 / GALLON_L, "kg CO2 per litre",
                 "US EPA, same source (10,180 g CO2 per gallon of diesel)"),
    "lpg_kg": (2.939, "kg CO2e per kg",
               "UK Government GHG Conversion Factors (DESNZ), fuels: LPG, mass basis"),
    "flight_domestic_pkm": (0.27257, "kg CO2e per passenger-km",
                            "UK Government GHG Conversion Factors 2024, domestic flight, "
                            "average passenger, incl. non-CO2 effects"),
    "flight_short_pkm": (0.18592, "kg CO2e per passenger-km",
                         "UK Government GHG Conversion Factors 2024, short-haul (<3,700 km), "
                         "average passenger, incl. non-CO2 effects"),
    "flight_long_pkm": (0.26128, "kg CO2e per passenger-km",
                        "UK Government GHG Conversion Factors 2024, long-haul, "
                        "average passenger, incl. non-CO2 effects"),
}


@dataclass
class Activity:
    electricity_kwh_month: float = 0.0
    grid_g_per_kwh: float = 0.0          # from country_year.carbon_intensity_elec
    lpg_kg_year: float = 0.0
    car_km_week: float = 0.0
    car_km_per_l: float = 15.0
    car_fuel: str = "petrol"             # petrol | diesel
    bike_km_week: float = 0.0
    bike_km_per_l: float = 45.0
    flights_domestic_km: float = 0.0     # total flown per year, one-way legs summed
    flights_short_km: float = 0.0
    flights_long_km: float = 0.0
    household_size: int = 1              # home electricity and LPG are shared


def compute(a: Activity):
    """Return {category: kg CO2e per year} plus the arithmetic shown to the user."""
    rows = []
    share = 1 / max(int(a.household_size), 1)

    def add(cat, qty, unit, factor, factor_unit, source):
        rows.append({"category": cat, "quantity": qty, "unit": unit,
                     "factor": factor, "factor_unit": factor_unit, "source": source,
                     "kg_co2e": qty * factor})

    if a.electricity_kwh_month > 0:
        add("Electricity (your share)", a.electricity_kwh_month * 12 * share, "kWh / year",
            a.grid_g_per_kwh / 1000, "kg CO2e per kWh",
            "Country grid carbon intensity (lifecycle), OWID energy data from Ember")
    if a.lpg_kg_year > 0:
        f = FACTORS["lpg_kg"]
        add("Cooking gas (your share)", a.lpg_kg_year * share, "kg / year", f[0], f[1], f[2])
    if a.car_km_week > 0 and a.car_km_per_l > 0:
        f = FACTORS["diesel_l" if a.car_fuel == "diesel" else "petrol_l"]
        add(f"Car ({a.car_fuel})", a.car_km_week * 52 / a.car_km_per_l, "litres / year",
            f[0], f[1], f[2])
    if a.bike_km_week > 0 and a.bike_km_per_l > 0:
        f = FACTORS["petrol_l"]
        add("Two-wheeler (petrol)", a.bike_km_week * 52 / a.bike_km_per_l, "litres / year",
            f[0], f[1], f[2])
    for key, label, km in [("flight_domestic_pkm", "Flights: domestic", a.flights_domestic_km),
                           ("flight_short_pkm", "Flights: short-haul", a.flights_short_km),
                           ("flight_long_pkm", "Flights: long-haul", a.flights_long_km)]:
        if km > 0:
            f = FACTORS[key]
            add(label, km, "passenger-km / year", f[0], f[1], f[2])
    return rows
