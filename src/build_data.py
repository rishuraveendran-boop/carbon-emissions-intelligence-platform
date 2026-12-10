"""
build_data.py - Rebuild every file in processed/ from the raw downloads.

    python src/build_data.py "D:\\carbon_emi_project"

Looks for these files in the project folder (or its raw/ or data/raw/ subfolder):

  required  owid-co2-data.csv                        -> country_year.csv
  optional  owid-energy-data.csv                     -> energy-mix columns
  optional  carbonmonitor-global_datas_*.csv         -> daily_sector.csv,
                                                        carbonmonitor_annual.csv
  optional  National_Fossil_Carbon_Emissions_*.xlsx  -> gcb_territorial.csv

Every step that the project relied on is here, in order, with the checks that
caught real problems: aggregates mixed in with countries, duplicate keys, the
Global Carbon Budget being in tonnes of CARBON, and dates Excel rewrote.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ISO3 = re.compile(r"^[A-Z]{3}$")

OWID_COLS = ["iso_code", "country", "year", "population", "gdp",
             "co2", "co2_per_capita", "co2_growth_prct", "co2_including_luc",
             "coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2",
             "consumption_co2", "share_global_co2", "co2_per_gdp",
             "energy_per_capita", "primary_energy_consumption", "energy_per_gdp",
             "methane", "nitrous_oxide", "total_ghg"]

ENERGY_COLS = ["renewables_share_energy", "fossil_share_energy", "low_carbon_share_energy",
               "coal_share_energy", "oil_share_energy", "gas_share_energy",
               "nuclear_share_energy", "solar_share_energy", "wind_share_energy",
               "hydro_share_energy", "renewables_share_elec", "fossil_share_elec",
               "low_carbon_share_elec", "electricity_generation", "carbon_intensity_elec"]


def find(root, pattern):
    for d in (root, root / "raw", root / "data" / "raw"):
        hits = sorted(d.glob(pattern))
        if hits:
            return hits[-1]
    return None


def countries_only(df, code="iso_code"):
    """OWID mixes 'World', continents and income groups in with countries.
    Their iso_code is blank or starts with OWID_. Leaving them in roughly
    doubles every global total."""
    keep = df[code].notna() & df[code].astype(str).str.match(ISO3)
    return df[keep]


def parse_dates(s):
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        out = pd.to_datetime(s, format=fmt, errors="coerce")
        if out.notna().mean() > 0.99:
            return out
    raise ValueError(f"unrecognised date format, e.g. {s.iloc[0]!r}")


def build_country_year(root, out):
    src = find(root, "owid-co2-data.csv")
    if src is None:
        raise SystemExit("owid-co2-data.csv not found - it is required.")
    raw = pd.read_csv(src, low_memory=False)
    o = countries_only(raw)
    print(f"  OWID CO2: {len(raw):,} rows -> {len(o):,} after removing aggregates")

    cy = (o[[c for c in OWID_COLS if c in o.columns]]
          .rename(columns={"iso_code": "iso3", "co2": "co2_mt",
                           "primary_energy_consumption": "energy_twh"}))
    cy = cy[cy.year.between(1950, 2100)].dropna(subset=["co2_mt"])

    e_src = find(root, "owid-energy-data.csv")
    if e_src is not None:
        e = countries_only(pd.read_csv(e_src, low_memory=False))
        cols = [c for c in ENERGY_COLS if c in e.columns]
        before = len(cy)
        cy = cy.merge(e[["iso_code", "year"] + cols].rename(columns={"iso_code": "iso3"}),
                      on=["iso3", "year"], how="left", validate="one_to_one")
        assert len(cy) == before, "energy merge changed the row count"
        print(f"  + energy mix: {len(cols)} columns")
    else:
        print("  ! owid-energy-data.csv not found - energy-mix columns skipped")

    assert not cy.duplicated(["iso3", "year"]).any(), "duplicate (iso3, year)"
    cy = cy.sort_values(["iso3", "year"]).reset_index(drop=True)
    cy.to_csv(out / "country_year.csv", index=False)
    print(f"  -> country_year.csv: {len(cy):,} rows, {cy.iso3.nunique()} countries, "
          f"{int(cy.year.min())}-{int(cy.year.max())}")


def build_carbon_monitor(root, out):
    src = find(root, "carbonmonitor-global*.csv")
    if src is None:
        print("  ! Carbon Monitor file not found - daily_sector.csv skipped")
        return
    cm = pd.read_csv(src, low_memory=False)
    cm = cm.drop(columns=[c for c in cm.columns if str(c).startswith("Unnamed")])
    cm["date"] = parse_dates(cm["date"])
    cm["value"] = pd.to_numeric(cm["value"], errors="coerce")
    cm = cm.dropna(subset=["date", "value"]).rename(columns={"value": "mtco2_per_day"})
    assert not cm.duplicated(["country", "date", "sector"]).any(), "duplicate daily keys"
    cm = cm[["country", "date", "sector", "mtco2_per_day"]]
    cm.to_csv(out / "daily_sector.csv", index=False, date_format="%Y-%m-%d")
    ann = (cm.groupby([cm.country, cm.date.dt.year]).mtco2_per_day.sum()
             .reset_index().rename(columns={"date": "year", "mtco2_per_day": "co2_mt_year"}))
    ann.to_csv(out / "carbonmonitor_annual.csv", index=False)
    print(f"  -> daily_sector.csv: {len(cm):,} rows, {cm.country.nunique()} entities, "
          f"{cm.date.min().date()}..{cm.date.max().date()}  (last year may be partial)")


def build_gcb(root, out):
    src = find(root, "National_Fossil_Carbon_Emissions*.xlsx")
    if src is None:
        print("  ! Global Carbon Budget file not found - gcb_territorial.csv skipped")
        return
    t = pd.read_excel(src, sheet_name="Territorial Emissions", header=11)
    t = t.rename(columns={t.columns[0]: "year"})
    t["year"] = pd.to_numeric(t["year"], errors="coerce")
    t = t.dropna(subset=["year"]).astype({"year": int})
    long = t.melt(id_vars="year", var_name="country", value_name="mtc")
    long = long[~long.country.astype(str).str.startswith("Unnamed")]
    long["mtc"] = pd.to_numeric(long["mtc"], errors="coerce")
    long = long.dropna(subset=["mtc"])
    long["gcb_co2_mt"] = long["mtc"] * 44 / 12          # tonnes of CARBON -> CO2
    long[["country", "year", "gcb_co2_mt"]].to_csv(out / "gcb_territorial.csv", index=False)
    print(f"  -> gcb_territorial.csv: {len(long):,} rows (converted MtC -> MtCO2 x 44/12)")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    root = Path(sys.argv[1]).expanduser().resolve()
    out = root / "processed"
    out.mkdir(exist_ok=True)
    print("Building processed data")
    build_country_year(root, out)
    build_carbon_monitor(root, out)
    build_gcb(root, out)
    print("done")


if __name__ == "__main__":
    main()
