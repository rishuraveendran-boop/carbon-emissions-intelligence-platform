"""
openmeteo.py - Live air quality from Open-Meteo. No API key, no sign-up.

    from openmeteo import fetch, assess
    cur, hourly = fetch(12.9165, 79.1325)
    table = assess(cur, hourly)

The values are MODELLED by the Copernicus Atmosphere Monitoring Service (CAMS):
about 45 km grid globally (11 km over Europe), refreshed every 12 hours. They are
not readings from a sensor at that spot - the dashboard says so.

Free for non-commercial use; attribution "Open-Meteo.com, CAMS (Copernicus)".
API: https://open-meteo.com/en/docs/air-quality-api
"""

import os
from datetime import timedelta

import numpy as np
import pandas as pd

URL = os.environ.get("OPENMETEO_AQ_URL",
                     "https://air-quality-api.open-meteo.com/v1/air-quality")

# Open-Meteo variable -> (short code used across the platform, display name)
VARS = {
    "pm2_5": ("pm25", "PM2.5"),
    "pm10": ("pm10", "PM10"),
    "nitrogen_dioxide": ("no2", "NO₂"),
    "ozone": ("o3", "O₃"),
    "sulphur_dioxide": ("so2", "SO₂"),
    "carbon_monoxide": ("co", "CO"),
}

# WHO 2021 air quality guidelines, 24-hour (O3: 8-hour), all in ug/m3
WHO_24H_UGM3 = {"pm25": 15, "pm10": 45, "no2": 25, "so2": 40, "o3": 100, "co": 4000}

ATTRIBUTION = "Air quality: Open-Meteo.com, modelled by CAMS (Copernicus Atmosphere Monitoring Service)"


class OpenMeteoError(RuntimeError):
    pass


def fetch(lat, lon, past_days=31, timeout=20):
    """Current values plus hourly history for one point. Returns (current, hourly)."""
    import requests
    params = {
        "latitude": round(float(lat), 4), "longitude": round(float(lon), 4),
        "current": ",".join(list(VARS) + ["us_aqi", "european_aqi"]),
        "hourly": ",".join(VARS),
        "past_days": int(min(max(past_days, 1), 92)), "forecast_days": 1,
        "timeformat": "unixtime",      # integers in UTC: no date-format ambiguity
        "timezone": "GMT",
    }
    try:
        r = requests.get(URL, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise OpenMeteoError(f"Could not reach Open-Meteo: {exc.__class__.__name__}") from exc
    if r.status_code == 429:
        raise OpenMeteoError("Open-Meteo rate limit reached - wait a minute and try again.")
    try:
        js = r.json()
    except ValueError:
        raise OpenMeteoError(f"Open-Meteo returned HTTP {r.status_code} without JSON.")
    if not r.ok or js.get("error"):
        raise OpenMeteoError(f"Open-Meteo: {js.get('reason', f'HTTP {r.status_code}')}")
    return parse(js)


def parse(js):
    cur_js, cu = js.get("current") or {}, js.get("current_units") or {}
    t = pd.to_datetime(cur_js.get("time"), unit="s", utc=True) if "time" in cur_js else pd.NaT
    rows = [{"parameter": code, "display": disp, "units": cu.get(var),
             "value": cur_js.get(var), "observed_at_utc": t}
            for var, (code, disp) in VARS.items() if var in cur_js]
    cur = pd.DataFrame(rows)
    cur.attrs.update(us_aqi=cur_js.get("us_aqi"), european_aqi=cur_js.get("european_aqi"),
                     grid_lat=js.get("latitude"), grid_lon=js.get("longitude"),
                     elevation=js.get("elevation"))

    h, hu = js.get("hourly") or {}, js.get("hourly_units") or {}
    times = pd.to_datetime(h.get("time", []), unit="s", utc=True)
    frames = [pd.DataFrame({"time": times, "parameter": code, "units": hu.get(var),
                            "value": pd.to_numeric(pd.Series(h[var]), errors="coerce").values})
              for var, (code, _) in VARS.items() if var in h]
    hourly = pd.concat(frames, ignore_index=True) if frames else \
        pd.DataFrame(columns=["time", "parameter", "units", "value"])
    return cur, hourly


def daily_means(hourly, now=None):
    """Daily means from past hours only (the response also contains forecast hours)."""
    now = now or pd.Timestamp.now(tz="UTC")
    past = hourly[(hourly.time <= now)].dropna(subset=["value"])
    d = past.assign(day=past.time.dt.floor("D"))
    return d.groupby(["parameter", "day"], as_index=False).value.mean()


def assess(cur, hourly, now=None, z_threshold=3.5, min_days=7):
    """
    For each pollutant compare the mean of the LAST 24 HOURS with the daily means
    of the previous 30 days (robust z, as elsewhere in the platform), and with the
    WHO 24-hour guideline. Comparing a 24-h mean with daily means and a 24-h
    guideline keeps like with like; a single hourly value would not.
    """
    now = now or pd.Timestamp.now(tz="UTC")
    past = hourly[(hourly.time <= now) & (hourly.time > now - timedelta(hours=24))]
    last24 = past.groupby("parameter").value.mean()
    days = daily_means(hourly[hourly.time <= now - timedelta(hours=24)], now)

    out = cur.copy()
    out["mean_24h"] = out.parameter.map(last24)
    med, n, z = [], [], []
    for p, v in zip(out.parameter, out.mean_24h):
        vals = days.loc[days.parameter == p, "value"].to_numpy()
        n.append(len(vals))
        if len(vals) >= min_days and pd.notna(v):
            m = float(np.median(vals))
            mad = float(np.median(np.abs(vals - m)))
            med.append(m)
            z.append((v - m) / (1.4826 * mad) if mad > 0 else np.nan)
        else:
            med.append(np.nan)
            z.append(np.nan)
    out["baseline_median"], out["baseline_days"], out["robust_z"] = med, n, z
    out["status"] = np.select(
        [out.baseline_days < min_days, out.robust_z.abs() >= z_threshold],
        ["No baseline yet", "Unusual"], "Typical")
    out["x_who_guideline"] = [
        v / WHO_24H_UGM3[p] if p in WHO_24H_UGM3 and pd.notna(v) and u in ("μg/m³", "µg/m³")
        else np.nan for p, v, u in zip(out.parameter, out.mean_24h, out.units)]
    return out


def store(table, lat, lon, label):
    """Save the current values to env_observations (Postgres). Duplicates ignored."""
    from db import engine, ensure_schema
    eng = engine()
    if eng is None or table.empty:
        return 0
    from sqlalchemy import text
    ensure_schema()
    # Open-Meteo has no station ids: derive a stable id from the grid point
    loc_id = int(round(lat * 1000)) * 1_000_000 + int(round(lon * 1000))
    rows = [{"location_id": loc_id, "location_name": label, "latitude": lat, "longitude": lon,
             "sensor_id": loc_id * 10 + i, "parameter": r.parameter, "units": r.units,
             "value": None if pd.isna(r.value) else float(r.value),
             "observed_at_utc": r.observed_at_utc.to_pydatetime(), "source": "open-meteo/cams"}
            for i, r in enumerate(table.itertuples()) if pd.notna(r.observed_at_utc)]
    with eng.begin() as c:
        res = c.execute(text("""
            INSERT INTO env_observations (location_id, location_name, latitude, longitude,
                sensor_id, parameter, units, value, observed_at_utc, source)
            VALUES (:location_id, :location_name, :latitude, :longitude, :sensor_id,
                :parameter, :units, :value, :observed_at_utc, :source)
            ON CONFLICT (sensor_id, observed_at_utc) DO NOTHING"""), rows)
    return res.rowcount
