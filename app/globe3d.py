"""
3D globe for the Global Overview: globe.gl (three.js) with a NASA Blue Marble or
night-lights texture, countries raised and coloured by the chosen metric.

The JavaScript is in globe3d.js; the library, textures and country shapes are in
app/static/globe/ and are served by Streamlit's static file server (offline-safe).
Clicking a country calls `on_select(iso3)`.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st

HERE = Path(__file__).resolve().parent
GEOJSON = HERE / "static" / "globe" / "countries.geojson"

CSS = """
.ci-globe { position: relative; width: 100%; overflow: hidden; border-radius: 14px;
  background: radial-gradient(ellipse at 50% 45%, #0E1D33 0%, #070B13 62%); }
.ci-globe-status { position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; color: #93A3BA; font-size: 0.85rem; padding: 0 2rem; text-align: center; }
.ci-globe-legend { position: absolute; left: 16px; bottom: 14px; width: 210px;
  font: 11px 'IBM Plex Sans', sans-serif; color: #93A3BA; pointer-events: none; }
.ci-legend-title { margin-bottom: 5px; color: #C7D6E8; }
.ci-legend-bar { height: 8px; border-radius: 4px; }
.ci-legend-ticks { display: flex; justify-content: space-between; margin-top: 3px; color: #6F819A; }
.ci-globe-hint { position: absolute; right: 16px; bottom: 14px; color: #6F819A;
  font: 11px 'IBM Plex Sans', sans-serif; pointer-events: none; }
.float-tooltip-kap { background: none !important; padding: 0 !important; }
.ci-tip { background: rgba(12, 19, 32, 0.94); border: 1px solid #1B2840; border-radius: 8px;
  padding: 8px 11px; font: 12px/1.45 'IBM Plex Sans', sans-serif; color: #E6EDF7; }
.ci-tip span { color: #93A3BA; }
.ci-tip .v { font-family: 'IBM Plex Mono', monospace; color: #E6EDF7; }
"""

_component = st.components.v2.component(
    "ci_globe3d", js=(HERE / "globe3d.js").read_text(encoding="utf-8"), css=CSS,
    isolate_styles=False)


@lru_cache(maxsize=1)
def centroids():
    """iso3 -> (lat, lng) of each country's largest polygon (for 'fly to')."""
    out = {}
    for f in json.loads(GEOJSON.read_text(encoding="utf-8"))["features"]:
        g = f["geometry"]
        rings = [g["coordinates"][0]] if g["type"] == "Polygon" else [p[0] for p in g["coordinates"]]
        ring = np.array(max(rings, key=len))
        out.setdefault(f["properties"]["iso3"], (float(ring[:, 1].mean()), float(ring[:, 0].mean())))
    return out


def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def ramp(stops, t, alpha):
    """Colour at position t (0-1) along `stops` [(pos, hex)], as rgba with `alpha`."""
    t = float(np.clip(t, 0, 1))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if t <= p1:
            w = 0 if p1 == p0 else (t - p0) / (p1 - p0)
            r, g, b = _hex(c0) * (1 - w) + _hex(c1) * w
            return f"rgba({r:.0f},{g:.0f},{b:.0f},{alpha:.2f})"
    r, g, b = _hex(stops[-1][1])
    return f"rgba({r:.0f},{g:.0f},{b:.0f},{alpha:.2f})"


def globe(values, *, selected, region, style, legend, height=560, on_select=None, key="globe3d"):
    """values: {iso3: {"c": colour, "a": altitude, "t": tooltip html}}."""
    focus = None
    if selected and selected in centroids():
        lat, lng = centroids()[selected]
        focus = {"key": selected, "lat": lat, "lng": lng}

    def _clicked():
        state = st.session_state.get(key)
        try:
            iso = state["country"] if state is not None else None
        except (KeyError, TypeError):
            iso = getattr(state, "country", None)
        if iso and on_select:
            on_select(iso)

    return _component(
        key=key, height=height, on_country_change=_clicked,
        data={"values": values, "selected": selected, "region": region, "focus": focus,
              "style": style, "legend": legend, "height": height})
