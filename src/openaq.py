"""
openaq.py - Live air-quality readings from the OpenAQ v3 API.

    export OPENAQ_API_KEY=...        (free key from https://explore.openaq.org)
    from openaq import OpenAQ, assess
    oa = OpenAQ()
    locs = oa.locations_near(13.08, 80.27, radius_m=25000)
    latest = oa.latest(locs.location_id.iloc[0], locs.sensors.iloc[0])
    baseline = oa.daily(sensor_id, days=30)

Design rules from the blueprint:
  - the key lives in the environment (.env), never in the code or the browser
  - original units and timestamps are kept; nothing is converted silently
  - stale readings are labelled stale, not shown as current
  - air quality is local air, not national CO2 - never combined with it
Free tier: 60 requests/minute, 2,000/hour. Calls are cached by the app.
"""

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

BASE = os.environ.get("OPENAQ_BASE_URL", "https://api.openaq.org/v3")  # override only for testing
PARAMS_OF_INTEREST = ["pm25", "pm10", "no2", "o3", "so2", "co"]

# WHO 2021 air quality guidelines, 24-hour levels (8-hour for O3), in ug/m3.
# Shown only when OpenAQ reports the reading in ug/m3 - no unit conversion.
WHO_24H_UGM3 = {"pm25": 15, "pm10": 45, "no2": 25, "so2": 40, "o3": 100}

STALE_AFTER = timedelta(hours=6)
INACTIVE_AFTER = timedelta(days=7)


class OpenAQError(RuntimeError):
    pass


class OpenAQ:
    def __init__(self, api_key=None, timeout=20):
        self.key = (api_key or os.environ.get("OPENAQ_API_KEY", "")).strip()
        self.timeout = timeout
        self._session = None

    @property
    def configured(self):
        return bool(self.key)

    def _get(self, path, params=None):
        if not self.configured:
            raise OpenAQError("No OpenAQ API key. Add OPENAQ_API_KEY to your .env file.")
        import requests
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({"X-API-Key": self.key, "Accept": "application/json"})
        try:
            r = self._session.get(f"{BASE}{path}", params=params or {}, timeout=self.timeout)
        except requests.RequestException as exc:
            raise OpenAQError(f"Could not reach OpenAQ: {exc.__class__.__name__}") from exc
        if r.status_code == 401:
            raise OpenAQError("OpenAQ rejected the API key (401). Check OPENAQ_API_KEY.")
        if r.status_code == 429:
            reset = r.headers.get("x-ratelimit-reset", "shortly")
            raise OpenAQError(f"OpenAQ rate limit reached (60/min, 2,000/hour). Resets {reset}.")
        if r.status_code == 422:
            raise OpenAQError(f"OpenAQ rejected the request parameters: {r.text[:200]}")
        if not r.ok:
            raise OpenAQError(f"OpenAQ returned HTTP {r.status_code}.")
        return r.json()

    # ------------------------------------------------------------ endpoints
    def locations_near(self, lat, lon, radius_m=25_000, limit=50):
        radius_m = int(min(max(radius_m, 1), 25_000))          # API maximum 25 km
        js = self._get("/locations", {"coordinates": f"{lat:.5f},{lon:.5f}",
                                      "radius": radius_m, "limit": limit})
        return parse_locations(js)

    def latest(self, location_id, sensors):
        js = self._get(f"/locations/{int(location_id)}/latest", {"limit": 100})
        return parse_latest(js, sensors)

    def daily(self, sensor_id, days=30, today=None):
        today = today or datetime.now(timezone.utc).date()
        js = self._get(f"/sensors/{int(sensor_id)}/days",
                       {"date_from": (today - timedelta(days=days)).isoformat(),
                        "date_to": today.isoformat(), "limit": days + 5})
        return parse_days(js)


# ---------------------------------------------------------------- parsing
def _utc(obj):
    if not obj:
        return pd.NaT
    v = obj.get("utc") if isinstance(obj, dict) else obj
    return pd.to_datetime(v, utc=True, errors="coerce")


def parse_locations(js):
    rows = []
    for loc in js.get("results", []):
        sensors = [{"sensor_id": s["id"],
                    "parameter": (s.get("parameter") or {}).get("name"),
                    "units": (s.get("parameter") or {}).get("units"),
                    "display": (s.get("parameter") or {}).get("displayName")
                    or (s.get("parameter") or {}).get("name")}
                   for s in loc.get("sensors", [])]
        coords = loc.get("coordinates") or {}
        rows.append({
            "location_id": loc["id"],
            "name": loc.get("name") or f"Location {loc['id']}",
            "locality": loc.get("locality"),
            "country_code": (loc.get("country") or {}).get("code"),
            "latitude": coords.get("latitude"), "longitude": coords.get("longitude"),
            "last_seen_utc": _utc(loc.get("datetimeLast")),
            "parameters": sorted({s["parameter"] for s in sensors if s["parameter"]}),
            "sensors": sensors,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("last_seen_utc", ascending=False, na_position="last").reset_index(drop=True)


def parse_latest(js, sensors):
    meta = {s["sensor_id"]: s for s in sensors}
    rows = []
    for r in js.get("results", []):
        s = meta.get(r.get("sensorsId"), {})
        rows.append({"sensor_id": r.get("sensorsId"), "location_id": r.get("locationsId"),
                     "parameter": s.get("parameter"), "display": s.get("display"),
                     "units": s.get("units"), "value": r.get("value"),
                     "observed_at_utc": _utc(r.get("datetime"))})
    return pd.DataFrame(rows)


def parse_days(js):
    rows = [{"day": _utc((r.get("period") or {}).get("datetimeFrom")),
             "value": r.get("value"),
             "units": (r.get("parameter") or {}).get("units")}
            for r in js.get("results", [])]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- assessment
def assess(latest, baselines, now=None, z_threshold=3.5):
    """
    Add freshness and an unusual-reading flag to each latest value.

    baselines: {sensor_id: DataFrame from daily()} - the station's own recent
    daily means. Robust z = (value - median) / (1.4826 * MAD), as elsewhere in
    the platform. Needs at least 7 days of baseline, otherwise 'no baseline'.
    """
    now = now or pd.Timestamp.now(tz="UTC")
    out = latest.copy()
    age = now - out["observed_at_utc"]
    out["age_hours"] = age.dt.total_seconds() / 3600
    out["freshness"] = np.select(
        [age > INACTIVE_AFTER, age > STALE_AFTER], ["Inactive", "Stale"], "Current")

    med, mad, z, n = [], [], [], []
    for _, r in out.iterrows():
        b = baselines.get(r.sensor_id)
        vals = b["value"].dropna().to_numpy() if b is not None and len(b) else np.array([])
        n.append(len(vals))
        if len(vals) >= 7 and pd.notna(r.value):
            m = float(np.median(vals))
            d = float(np.median(np.abs(vals - m)))
            med.append(m)
            mad.append(d)
            z.append((r.value - m) / (1.4826 * d) if d > 0 else np.nan)
        else:
            med.append(np.nan)
            mad.append(np.nan)
            z.append(np.nan)
    out["baseline_median"] = med
    out["baseline_days"] = n
    out["robust_z"] = z
    out.loc[out.freshness != "Current", "robust_z"] = np.nan    # not assessed when stale
    out["status"] = np.select(
        [out.freshness != "Current", out.baseline_days < 7,
         out.robust_z.abs() >= z_threshold],
        ["Not assessed (stale)", "No baseline yet", "Unusual"], "Typical")

    def who(r):
        g = WHO_24H_UGM3.get(r.parameter)
        if g is None or r.units not in ("µg/m³", "ug/m3", "μg/m³"):
            return np.nan
        return r.value / g
    out["x_who_guideline"] = out.apply(who, axis=1)
    return out


def store(observations, location):
    """Save readings to env_observations (Postgres). Duplicates are ignored."""
    from db import engine, ensure_schema
    eng = engine()
    if eng is None or observations.empty:
        return 0
    from sqlalchemy import text
    ensure_schema()
    rows = [{"location_id": int(location["location_id"]), "location_name": location["name"],
             "country_code": location.get("country_code"),
             "latitude": location.get("latitude"), "longitude": location.get("longitude"),
             "sensor_id": int(r.sensor_id), "parameter": r.parameter, "units": r.units,
             "value": None if pd.isna(r.value) else float(r.value),
             "observed_at_utc": r.observed_at_utc.to_pydatetime(), "source": "openaq"}
            for r in observations.itertuples() if pd.notna(r.observed_at_utc)]
    with eng.begin() as c:
        res = c.execute(text("""
            INSERT INTO env_observations (location_id, location_name, country_code, latitude,
                longitude, sensor_id, parameter, units, value, observed_at_utc, source)
            VALUES (:location_id, :location_name, :country_code, :latitude, :longitude,
                :sensor_id, :parameter, :units, :value, :observed_at_utc, :source)
            ON CONFLICT (sensor_id, observed_at_utc) DO NOTHING"""), rows)
    return res.rowcount
