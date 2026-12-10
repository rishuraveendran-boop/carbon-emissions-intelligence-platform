"""
forecast.py - Load trained models and produce a year-by-year baseline path.

    from forecast import Forecaster
    fc = Forecaster(r"D:\\carbon_emi_project")
    path = fc.baseline("IND", origin=2022, to_year=2040)   # year, co2_mt

Each trained model gives the annualised growth rate to one horizon
(1, 2, 3, 5, 7, 10, 15 years). For years in between, the annualised rate is
interpolated linearly; beyond the longest horizon it is held constant and the
path is flagged as extrapolated.

This is the baseline that scenario.ScenarioEngine.apply_to_baseline() scales.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

from train import MIN_CO2, MIN_YEARS, build_features


FEATURE_LABELS = {
    "co2_mt": "Current emissions", "cagr1": "Last year's growth", "cagr3": "3-yr emissions growth",
    "cagr5": "5-yr emissions growth", "gdp_pc": "GDP per person", "population": "Population",
    "gdp": "GDP", "energy_twh": "Primary energy use", "coal_co2": "Coal CO2", "oil_co2": "Oil CO2",
    "gas_co2": "Gas CO2", "co2_per_capita": "CO2 per person", "energy_per_capita": "Energy per person",
    "coal_share_co2": "Coal share of CO2", "gas_share_co2": "Gas share of CO2",
    "co2_lag1": "CO2 last year", "co2_lag2": "CO2 2 yrs ago", "co2_lag3": "CO2 3 yrs ago",
    "co2_lag5": "CO2 5 yrs ago", "co2_roll3": "CO2 3-yr average", "co2_roll5": "CO2 5-yr average",
    "population_g5": "Population growth", "gdp_g5": "GDP growth", "energy_twh_g5": "Energy-use growth",
    "coal_co2_g5": "Coal CO2 growth", "oil_co2_g5": "Oil CO2 growth", "gas_co2_g5": "Gas CO2 growth",
    "co2_per_capita_g5": "CO2 per person growth", "energy_per_capita_g5": "Energy per person growth",
    "renewables_share_energy": "Renewables share", "fossil_share_energy": "Fossil share of energy",
    "low_carbon_share_energy": "Low-carbon energy share", "renewables_share_elec":
    "Renewables share of electricity", "fossil_share_elec": "Fossil share of electricity",
    "carbon_intensity_elec": "Grid carbon intensity",
    "renewables_share_energy_d5": "Change in renewables share (5 yrs)",
    "fossil_share_energy_d5": "Change in fossil share (5 yrs)",
    "low_carbon_share_energy_d5": "Change in low-carbon share (5 yrs)",
    "renewables_share_elec_d5": "Change in renewable electricity (5 yrs)",
    "fossil_share_elec_d5": "Change in fossil electricity (5 yrs)",
    "carbon_intensity_elec_d5": "Change in grid carbon intensity (5 yrs)",
    "year": "Era (calendar year)",
}


class Forecaster:
    def __init__(self, project_root):
        root = Path(project_root)
        mdir = root / "models"
        self.meta = json.loads((mdir / "metadata.json").read_text())
        trained_with = self.meta["versions"]["xgboost"]
        if trained_with != xgboost.__version__:
            warnings.warn(f"models trained with xgboost {trained_with}, "
                          f"running {xgboost.__version__} - retrain if results look off")

        self.horizons = self.meta["horizons"]
        self.features = self.meta["features"]
        self.models = {}
        for h in self.horizons:
            m = XGBRegressor()
            m.load_model(mdir / f"xgb_h{h}.json")
            self.models[h] = m

        from db import read_table
        raw = read_table("country_year")
        n = raw.groupby("iso3")["year"].transform("size")
        last = raw.groupby("iso3")["co2_mt"].transform("last")
        self.df = build_features(raw[(n >= MIN_YEARS) & (last >= MIN_CO2)])

    def countries(self):
        return sorted(self.df.iso3.unique())

    def growth_by_horizon(self, iso3, origin):
        row = self.df[(self.df.iso3 == iso3) & (self.df.year == origin)]
        if row.empty:
            raise ValueError(f"{iso3}: no data at origin year {origin}")
        X = row[self.features]
        return row.iloc[0]["co2_mt"], {
            h: float(m.predict(X)[0]) for h, m in self.models.items()}

    def explain(self, iso3, origin, horizon=10):
        """
        Exact per-feature contributions (SHAP values) to this country's
        predicted annual growth, from XGBoost's built-in TreeSHAP - no extra
        package needed. Units: fraction of annual growth.
        """
        import xgboost as xgb
        h = horizon if horizon in self.models else max(self.models)
        row = self.df[(self.df.iso3 == iso3) & (self.df.year == origin)][self.features]
        if row.empty:
            raise ValueError(f"{iso3}: no data at {origin}")
        contrib = self.models[h].get_booster().predict(
            xgb.DMatrix(row, feature_names=self.features), pred_contribs=True)[0]
        s = pd.Series(contrib[:-1], index=self.features)       # last value is the bias
        return s.reindex(s.abs().sort_values(ascending=False).index), float(contrib[-1]), h

    def baseline(self, iso3, origin, to_year, smooth=True, anchor=True):
        """
        smooth=True reconciles the separate horizon models into one path.
        Each model is trained independently, so their answers need not agree
        (China: up to 2030, down by 2035, up again). We fit cumulative log
        growth L(h) = a*h + b*h^2 through the per-horizon predictions - a curve
        that allows one turning point but no wobble. At the trained horizons
        it moves levels by a median 1-2.5%, far inside the models' own error.
        Beyond the longest horizon the final annual rate is held constant.
        """
        co2_0, g = self.growth_by_horizon(iso3, origin)
        hs = np.array(sorted(g), dtype=float)
        rates = np.array([g[int(h)] for h in hs])
        validated = set(self.meta["validated_horizons"])
        hmax = hs.max()

        if smooth:
            L = hs * np.log1p(rates)
            a, b = np.linalg.lstsq(np.c_[hs, hs ** 2], L, rcond=None)[0]
            slope_end = a + 2 * b * hmax

            def cum(k):
                if k <= hmax:
                    return a * k + b * k ** 2
                return a * hmax + b * hmax ** 2 + slope_end * (k - hmax)
        else:
            def cum(k):
                return k * np.log1p(np.interp(k, hs, rates))

        rows = [{"year": origin, "co2_mt": co2_0, "status": "observed"}]
        for k in range(1, to_year - origin + 1):
            if k > hmax:
                status = "extrapolated"
            elif k > max(validated):
                status = "unvalidated"
            else:
                status = "forecast"
            rows.append({"year": origin + k, "co2_mt": co2_0 * np.exp(cum(k)),
                         "status": status})
        out = pd.DataFrame(rows)

        if anchor:
            # Intercept correction: the models start from `origin` (the last
            # year with GDP), but CO2 is observed for later years too. Keep
            # the model's growth shape, rescale it to pass through the latest
            # observed value, and show the known years as observed.
            obs = self.df[(self.df.iso3 == iso3) & (self.df.year > origin)
                          & (self.df.year <= to_year)].dropna(subset=["co2_mt"])
            if len(obs):
                ay, av = int(obs.year.max()), float(obs.co2_mt.iloc[-1])
                model_at_anchor = float(out.loc[out.year == ay, "co2_mt"].iloc[0])
                factor = av / model_at_anchor
                later = out.year > ay
                out.loc[later, "co2_mt"] *= factor
                known = obs.set_index("year").co2_mt
                mask = out.year.isin(known.index)
                out.loc[mask, "co2_mt"] = out.loc[mask, "year"].map(known)
                out.loc[mask, "status"] = "observed"
                out.attrs.update(anchor_year=ay, anchor_factor=factor)

        out["annual_rate"] = out["co2_mt"].pct_change()
        out["iso3"] = iso3
        return out
