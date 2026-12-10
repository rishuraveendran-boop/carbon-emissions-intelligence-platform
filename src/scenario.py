"""
scenario.py - Kaya-identity scenario engine for the Carbon Intelligence Platform.

    CO2 = Population x (GDP/Population) x (Energy/GDP) x (CO2/Energy)
        = P        x  affluence       x  energy_int   x  carbon_int

Why this and not the ML forecaster: a gradient-boosted model will not respond
sensibly to a feature you nudge by hand - it was never trained on counterfactual
inputs, and the sliders would do almost nothing. The Kaya identity is an exact
accounting identity, so every lever has an unambiguous physical meaning and the
result is decomposable. This is the standard framing in emissions scenario work.

Differences between scenarios are attributed to factors with LMDI
(log-mean Divisia index), which is exact and additive.

Nothing here is a causal claim about policy. It answers:
"if these four quantities followed these paths, what would emissions be?"
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

FACTORS = ["population", "affluence", "energy_int", "carbon_int"]

# Plausibility guards on annual factor growth (fraction per year).
BOUNDS = {
    "population": (-0.03, 0.05),
    "affluence": (-0.08, 0.12),
    "energy_int": (-0.08, 0.06),
    "carbon_int": (-0.10, 0.06),
}


@dataclass
class Levers:
    """Annual rates of change. None = keep the country's historical trend."""
    population: Optional[float] = None
    affluence: Optional[float] = None       # GDP per capita growth
    energy_int: Optional[float] = None      # energy per unit GDP (negative = efficiency)
    carbon_int: Optional[float] = None      # CO2 per unit energy (negative = decarbonising)
    # convenience lever: low-carbon share of energy at the final year
    renewable_share_target: Optional[float] = None
    renewable_share_base: Optional[float] = None
    label: str = "scenario"


@dataclass
class Result:
    iso3: str
    base_year: int
    path: pd.DataFrame
    rates: dict
    notes: list = field(default_factory=list)


class ScenarioEngine:
    """
    `tau` controls mean reversion of factor growth rates. A country's recent
    rate decays toward the cross-country long-run rate with that timescale:

        rate(t) = long_run + (rate_0 - long_run) * exp(-t / tau)

    Without it, projection is naive trend extrapolation, which compounds a
    boom decade for 20 years and is badly wrong (China 2012->2022: +99%).
    tau = None restores the undamped behaviour for comparison.
    """

    def __init__(self, country_year, trend_window: int = 10,
                 tau: Optional[float] = 6.0):
        # accepts a DataFrame (from the database) or a path to the CSV
        df = (country_year.copy() if isinstance(country_year, pd.DataFrame)
              else pd.read_csv(country_year))
        need = ["co2_mt", "population", "gdp", "energy_twh"]
        df = df.dropna(subset=need)
        df = df[(df[need] > 0).all(axis=1)]

        df["affluence"] = df["gdp"] / df["population"]
        df["energy_int"] = df["energy_twh"] / df["gdp"]
        df["carbon_int"] = df["co2_mt"] / df["energy_twh"]
        self.df = df.sort_values(["iso3", "year"])
        self.window = trend_window
        self.tau = tau
        self.long_run = self._long_run()

    def _long_run(self):
        """Cross-country median annual rate per factor, over the trend window."""
        out = {}
        last = self.df.groupby("iso3").tail(1).set_index("iso3")
        rates = {f: [] for f in FACTORS}
        for iso3, end in last.iterrows():
            d = self.df[self.df.iso3 == iso3]
            start = d[d.year >= end.year - self.window]
            if len(start) < 4:
                continue
            s = start.iloc[0]
            n = end.year - s.year
            for f in FACTORS:
                if s[f] > 0 and end[f] > 0:
                    rates[f].append((end[f] / s[f]) ** (1 / n) - 1)
        for f in FACTORS:
            out[f] = float(np.median(rates[f])) if rates[f] else 0.0
        return out

    # ---------- helpers ----------
    def countries(self):
        return sorted(self.df.iso3.unique())

    def base_row(self, iso3):
        d = self.df[self.df.iso3 == iso3]
        if d.empty:
            raise ValueError(f"{iso3}: no rows with complete Kaya inputs")
        return d.iloc[-1]

    def historical_rates(self, iso3):
        """Annualised growth of each factor over the trend window."""
        d = self.df[self.df.iso3 == iso3]
        end = d.iloc[-1]
        start = d[d.year >= end.year - self.window].iloc[0]
        n = end.year - start.year
        if n < 3:
            raise ValueError(f"{iso3}: only {n} years of history at base")
        out = {}
        for f in FACTORS:
            out[f] = float((end[f] / start[f]) ** (1 / n) - 1)
        return out, int(n)

    @staticmethod
    def _clip(rates, notes):
        out = {}
        for f, v in rates.items():
            lo, hi = BOUNDS[f]
            c = float(np.clip(v, lo, hi))
            if abs(c - v) > 1e-9:
                notes.append(f"{f} rate {v:+.2%}/yr clipped to {c:+.2%}/yr")
            out[f] = c
        return out

    # ---------- projection ----------
    def project(self, iso3: str, to_year: int, levers: Optional[Levers] = None) -> Result:
        levers = levers or Levers(label="baseline")
        base = self.base_row(iso3)
        hist, nyears = self.historical_rates(iso3)
        notes = [f"trend measured over {nyears} years to {int(base.year)}"]

        rates = dict(hist)
        for f in FACTORS:
            v = getattr(levers, f)
            if v is not None:
                rates[f] = float(v)

        # renewable-share lever -> carbon intensity
        if levers.renewable_share_target is not None:
            r0 = levers.renewable_share_base
            if r0 is None:
                # read it from the data: low-carbon = renewables + nuclear,
                # which is what carbon intensity of energy actually depends on
                v = base.get("low_carbon_share_energy", np.nan)
                if pd.isna(v):
                    raise ValueError(
                        f"{iso3}: no energy-mix data at {int(base.year)}; "
                        "pass renewable_share_base explicitly")
                r0 = float(v) / 100
                notes.append(f"starting low-carbon share {r0:.1%} read from data "
                             f"({int(base.year)})")
            r1 = levers.renewable_share_target
            if not (0 <= r0 < 1 and 0 <= r1 < 1):
                raise ValueError("renewable shares must be in [0, 1)")
            horizon = to_year - int(base.year)
            # carbon intensity scales with the fossil share, holding the carbon
            # content of fossil energy fixed - an approximation, stated as such.
            total = (1 - r1) / (1 - r0)
            rates["carbon_int"] = float(total ** (1 / horizon) - 1)
            notes.append(
                f"low-carbon share {r0:.0%} -> {r1:.0%} by {to_year} implies "
                f"carbon intensity {rates['carbon_int']:+.2%}/yr "
                "(assumes fossil carbon content unchanged)")

        rates = self._clip(rates, notes)

        years = np.arange(int(base.year), to_year + 1)
        vals = {f: [float(base[f])] for f in FACTORS}
        explicit = {f for f in FACTORS if getattr(levers, f) is not None}
        if levers.renewable_share_target is not None:
            explicit.add("carbon_int")

        for step in range(1, len(years)):
            for f in FACTORS:
                if self.tau and f not in explicit:
                    # mean-revert the trend; a lever the user set stays fixed
                    lr = self.long_run[f]
                    r = lr + (rates[f] - lr) * np.exp(-(step - 1) / self.tau)
                else:
                    r = rates[f]
                vals[f].append(vals[f][-1] * (1 + r))

        path = pd.DataFrame({"year": years, **vals})
        path["co2_mt"] = (path.population * path.affluence
                          * path.energy_int * path.carbon_int)
        path["iso3"] = iso3
        path["scenario"] = levers.label

        # sanity: identity must reproduce the base year
        err = abs(path.co2_mt.iloc[0] - base.co2_mt) / base.co2_mt
        assert err < 1e-6, f"Kaya identity broken at base year ({err:.2e})"

        return Result(iso3, int(base.year), path, rates, notes)

    # ---------- recommended interface ----------
    def multiplier(self, iso3: str, to_year: int, levers: Levers) -> pd.DataFrame:
        """
        Scenario effect expressed as a RATIO to the baseline, year by year.

        This is the number to trust. The Kaya baseline is naive trend
        extrapolation and is a poor absolute forecaster (~23% median error at
        10 years, against ~14% for the ML model). But the baseline and the
        scenario share every factor the user did not touch, so those errors
        largely cancel in the ratio.

        Use it as:   scenario_co2 = ml_baseline_co2 * multiplier
        """
        b = self.project(iso3, to_year)
        s = self.project(iso3, to_year, levers)
        out = b.path[["year"]].copy()
        out["baseline_kaya_mt"] = b.path.co2_mt.values
        out["scenario_kaya_mt"] = s.path.co2_mt.values
        out["multiplier"] = s.path.co2_mt.values / b.path.co2_mt.values
        out["pct_change"] = (out.multiplier - 1) * 100
        return out

    def apply_to_baseline(self, iso3: str, to_year: int, levers: Levers,
                          baseline_path: pd.DataFrame) -> pd.DataFrame:
        """
        Combine a trusted baseline (e.g. from the ML forecaster) with the
        Kaya scenario multiplier. `baseline_path` needs columns year, co2_mt.
        """
        m = self.multiplier(iso3, to_year, levers)
        out = baseline_path.merge(m[["year", "multiplier", "pct_change"]],
                                  on="year", how="inner", validate="one_to_one")
        out["scenario_co2_mt"] = out.co2_mt * out.multiplier
        return out.rename(columns={"co2_mt": "baseline_co2_mt"})

    # ---------- attribution ----------
    @staticmethod
    def lmdi(base: Result, scen: Result, year: int) -> pd.Series:
        """
        Exact additive attribution of the CO2 gap at `year` to the four factors.
        Uses the log-mean Divisia index; contributions sum to the total gap.
        """
        b = base.path[base.path.year == year].iloc[0]
        s = scen.path[scen.path.year == year].iloc[0]

        def logmean(a, c):
            if a <= 0 or c <= 0:
                return 0.0
            if abs(a - c) < 1e-12:
                return a
            return (a - c) / np.log(a / c)

        L = logmean(s.co2_mt, b.co2_mt)
        out = {f: L * np.log(s[f] / b[f]) for f in FACTORS}
        out["total"] = s.co2_mt - b.co2_mt
        out["residual"] = out["total"] - sum(out[f] for f in FACTORS)
        return pd.Series(out)

    # ---------- validation ----------
    def backtest(self, iso3: str, origin: int, horizon: int):
        """Fit trends up to `origin`, project `horizon` years, compare to truth."""
        d = self.df[(self.df.iso3 == iso3) & (self.df.year <= origin)]
        target_year = origin + horizon
        truth_row = self.df[(self.df.iso3 == iso3) & (self.df.year == target_year)]
        if len(d) < self.window + 1 or truth_row.empty:
            return None
        sub = ScenarioEngine.__new__(ScenarioEngine)
        sub.df, sub.window = d, self.window
        sub.tau, sub.long_run = self.tau, self.long_run
        try:
            r = sub.project(iso3, target_year)
        except ValueError:
            return None
        pred = float(r.path.co2_mt.iloc[-1])
        truth = float(truth_row.iloc[0].co2_mt)
        return {"iso3": iso3, "origin": origin, "target": target_year,
                "pred_mt": pred, "truth_mt": truth,
                "ape_%": abs(pred - truth) / truth * 100}
