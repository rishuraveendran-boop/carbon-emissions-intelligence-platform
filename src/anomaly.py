"""
anomaly.py - Flag unusual emission changes, relative to each series' own past.

Two detectors, matching the two data paths in the blueprint:

annual_anomalies(country_year)
    Year-on-year CO2 growth per country, scored two independent ways:
      robust z   - distance from the median growth of the previous 15 years,
                   in units of MAD (resistant to the outliers being hunted)
      isolation  - Isolation Forest over growth, its change, and per-capita
                   change, pooled across countries
    severity: high = both agree, medium = one of them.

daily_anomalies(daily_sector)
    Carbon Monitor daily MtCO2 per country and sector. Each day is compared
    with the same weekday over the previous 8 weeks, which removes the weekly
    cycle (power and transport differ sharply between weekdays and weekends).

A flag means "unusual relative to the baseline". It is not evidence of an
incident, a data error, or a policy effect - those need a human to check.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MAD_SCALE = 1.4826   # makes MAD comparable to a standard deviation for normal data
LOW_BASE = 0.10      # weeks whose baseline is under 10% of the series median are not scored

# Lunar New Year moves by up to ~3 weeks, so a same-week-last-year baseline
# cannot anticipate it. China's industry and power drop sharply around it.
LUNAR_NEW_YEAR = pd.to_datetime([
    "2018-02-16", "2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01",
    "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17", "2027-02-06"])
LNY_COUNTRIES = {"China"}


def _lny_mask(index):
    """True for weeks from 1 week before to 3 weeks after Lunar New Year."""
    m = np.zeros(len(index), dtype=bool)
    for d in LUNAR_NEW_YEAR:
        m |= (index >= d - pd.Timedelta(days=13)) & (index <= d + pd.Timedelta(days=21))
    return m


def _robust_z(x, window, min_periods):
    """z of each point against the PRIOR window only - no peeking at itself."""
    prior = x.shift(1)
    med = prior.rolling(window, min_periods=min_periods).median()
    mad = (prior - med).abs().rolling(window, min_periods=min_periods).median()
    return (x - med) / (MAD_SCALE * mad.replace(0, np.nan))


def annual_anomalies(cy, z_threshold=3.5, contamination=0.02, min_co2=1.0,
                     from_year=1960, seed=0):
    d = cy[["iso3", "country", "year", "co2_mt", "co2_per_capita"]].copy()
    d = d.sort_values(["iso3", "year"])
    g = d.groupby("iso3", sort=False)
    d["growth"] = g["co2_mt"].pct_change()
    d["growth_change"] = d["growth"] - g["growth"].shift(1)
    d["pc_change"] = g["co2_per_capita"].pct_change()
    d["robust_z"] = g["growth"].transform(lambda s: _robust_z(s, 15, 8))

    d = d[(d.year >= from_year) & (d.co2_mt >= min_co2)]
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["growth", "growth_change", "robust_z"])

    X = d[["growth", "growth_change", "pc_change"]].fillna(0).clip(-2, 2)
    iso = IsolationForest(n_estimators=300, contamination=contamination,
                          random_state=seed).fit(X)
    d["iforest_score"] = -iso.score_samples(X)           # higher = more unusual
    d["iforest_flag"] = iso.predict(X) == -1
    d["z_flag"] = d["robust_z"].abs() >= z_threshold

    both, either = d.iforest_flag & d.z_flag, d.iforest_flag | d.z_flag
    d["severity"] = np.where(both, "High", np.where(either, "Medium", ""))
    d["direction"] = np.where(d.growth > 0, "spike", "drop")
    out = d[either].copy()
    out["observed_mt"] = out["co2_mt"]
    out["baseline_mt"] = out["co2_mt"] / (1 + out["growth"])
    return out.sort_values(["severity", "iforest_score"], ascending=[True, False])


def parse_dates(s):
    """ISO, or day-first with - or / (what Excel writes back in India/UK locales)."""
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        out = pd.to_datetime(s, format=fmt, errors="coerce")
        if out.notna().mean() > 0.99:
            return out
    raise ValueError(f"unrecognised date format, e.g. {s.iloc[0]!r}")


def _nanmedian_stack(frames):
    return pd.DataFrame(np.nanmedian(np.stack([f.to_numpy() for f in frames]), axis=0),
                        index=frames[0].index, columns=frames[0].columns)


def daily_anomalies(daily, z_threshold=4.0, min_pct=10.0, scale_floor=0.02):
    """
    Anomalies in Carbon Monitor sector emissions, scored on WEEKLY totals.

    Daily values for small grids swing 30%+ with weather and imports on about
    a quarter of all days, so daily scoring floods with alerts. Weekly sums
    remove the weekday cycle and most of that noise.

    Baseline for each country-sector-week:
        S = median of the same week +/-2 weeks in up to three prior years
        R = last 8 weeks / the same 8 weeks in those prior years (level shift)
        baseline = S * R
    Two passes: extreme weeks found in pass 1 are removed before the baseline
    is rebuilt, so a shock (spring 2020) does not distort the following years.
    A week is flagged when it is both statistically extreme (robust z) and
    practically large (>= min_pct away from baseline).
    Year-end holiday weeks, and Lunar New Year for China, are labelled as
    calendar effects rather than flagged. Note the Wuhan lockdown began two
    days before Lunar New Year 2020, so its first weeks cannot be separated
    from the holiday at weekly resolution; the weeks after it are scored.
    """
    d = daily.copy()
    d["date"] = parse_dates(d["date"])
    wide = (d.pivot_table(index="date", columns=["country", "sector"],
                          values="mtco2_per_day", aggfunc="first")
             .resample("W-MON", label="left", closed="left").sum(min_count=7))

    def score(src):
        windows, prior = [], []
        for yr in (1, 2, 3):
            past = src.shift(52 * yr)
            windows += [past.shift(k) for k in range(-2, 3)]
            prior += [past.shift(i) for i in range(1, 9)]
        seasonal = _nanmedian_stack(windows)
        recent = _nanmedian_stack([src.shift(i) for i in range(1, 9)])
        base = seasonal * (recent / _nanmedian_stack(prior))
        # a near-zero baseline (summer heating, say) turns noise into
        # million-percent "spikes"; leave those weeks unscored
        base = base.mask(base < LOW_BASE * wide.median())
        ratio = wide / base - 1
        mad = (ratio - ratio.median()).abs().median().clip(lower=scale_floor)
        return base, ratio, ratio / (MAD_SCALE * mad)

    lny = pd.DataFrame(False, index=wide.index, columns=wide.columns)
    cols = [c for c in wide.columns if c[0] in LNY_COUNTRIES]
    lny.loc[_lny_mask(wide.index), cols] = True
    clean = wide.mask(lny)                       # keep LNY out of every baseline

    _, _, z1 = score(clean)
    _, _, z1 = score(clean.mask(z1.abs() >= z_threshold))
    base, ratio, z = score(clean.mask(z1.abs() >= z_threshold))

    def long(frame, name):
        return frame.stack(["country", "sector"], future_stack=True).rename(name)

    out = pd.concat([long(wide, "mtco2_week"), long(base, "baseline"),
                     long(ratio * 100, "pct_vs_baseline"), long(z, "robust_z")],
                    axis=1).reset_index().rename(columns={"date": "week_start"})
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["mtco2_week"])
    wk = out.week_start.dt.isocalendar().week.astype(int)
    lny_rows = out.country.isin(LNY_COUNTRIES) & _lny_mask(pd.DatetimeIndex(out.week_start))
    out["calendar_effect"] = (wk >= 52) | (wk <= 1) | lny_rows
    out["low_baseline"] = out.baseline.isna() & out.mtco2_week.notna()
    out["flag"] = ((out.robust_z.abs() >= z_threshold)
                   & (out.pct_vs_baseline.abs() >= min_pct)
                   & ~out.calendar_effect)
    out["severity"] = np.where(out.flag & (out.robust_z.abs() >= 2 * z_threshold),
                               "High", np.where(out.flag, "Medium", ""))
    return out


def events(scored, gap_weeks=1):
    """Collapse consecutive flagged weeks into one event per country-sector."""
    f = scored[scored.flag].sort_values(["country", "sector", "week_start"]).copy()
    if f.empty:
        return f
    g = f.groupby(["country", "sector"], sort=False)
    gap = g.week_start.diff().dt.days.fillna(10_000) > 7 * gap_weeks
    f["event_id"] = gap.cumsum()
    f["excess"] = f["mtco2_week"] - f["baseline"]
    ev = f.groupby("event_id").agg(
        excess_mt=("excess", "sum"),
        country=("country", "first"), sector=("sector", "first"),
        start=("week_start", "min"), end=("week_start", "max"),
        weeks=("week_start", "size"),
        peak_pct=("pct_vs_baseline", lambda s: s.loc[s.abs().idxmax()]),
        peak_z=("robust_z", lambda s: s.loc[s.abs().idxmax()]),
        severity=("severity", lambda s: "High" if (s == "High").any() else "Medium"))
    ev["end"] = ev["end"] + pd.Timedelta(days=6)
    ev["direction"] = np.where(ev.peak_pct > 0, "spike", "drop")
    # rank by how much it matters (Mt), not how statistically odd it is:
    # a 900% swing in Luxembourg aviation is less important than -18% globally
    return ev.sort_values("excess_mt", key=lambda s: -s.abs()).reset_index(drop=True)
