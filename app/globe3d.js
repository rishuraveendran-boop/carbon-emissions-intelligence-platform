// Carbon Intelligence - 3D globe (globe.gl / three.js) as a Streamlit v2 component.
//
// Everything is served from app/static/globe/, so it works offline and in Docker.
// The globe is built once per page visit; later reruns only recolour it, so the
// camera, rotation and zoom are kept while the user changes metric or year.
//
// data from Python:
//   values   {iso3: {c: css colour, a: altitude, t: tooltip html}}
//   selected iso3 to outline, or null
//   region   {key, lat, lng, altitude}  - camera target when the region changes
//   focus    {key, lat, lng}            - camera target when the selection changes
//   style    "satellite" | "night"
//   legend   {title, stops: [css colours], ticks: [labels]}
//   height   pixels

const BASE = new URL("app/static/globe/", document.baseURI).href;
const TEXTURE = { satellite: "earth-blue-marble.jpg", night: "earth-night.jpg" };
const OUTLINE = "rgba(230, 237, 247, 0.22)";
const SELECTED = "#38BDF8";
const HOVER_CAP = "rgba(56, 189, 248, 0.85)";

// Older Streamlit versions (and some Windows setups) serve app/static/*.js as
// text/plain with "nosniff", so a plain <script src> is refused by the browser.
// Download the file as text and run it from an in-memory Blob instead - that
// works whatever Content-Type the server sends.
function loadLibrary() {
  if (window.Globe) return Promise.resolve(window.Globe);
  if (!window.__ciGlobeLib) {
    window.__ciGlobeLib = fetch(BASE + "globe.gl.min.js")
      .then((r) => {
        if (!r.ok) throw new Error(`globe.gl.min.js: HTTP ${r.status} - is app/static/globe/ there?`);
        return r.text();
      })
      .then((code) => new Promise((resolve, reject) => {
        const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
        const s = document.createElement("script");
        s.src = url;
        s.onload = () => {
          URL.revokeObjectURL(url);
          window.Globe ? resolve(window.Globe) : reject(new Error("globe.gl loaded but did not start"));
        };
        s.onerror = () => reject(new Error("the browser refused to run globe.gl"));
        document.head.appendChild(s);
      }))
      .catch((e) => { window.__ciGlobeLib = null; throw e; });
  }
  return window.__ciGlobeLib;
}

function loadCountries() {
  if (!window.__ciGlobeGeo) {
    window.__ciGlobeGeo = fetch(BASE + "countries.geojson").then((r) => {
      if (!r.ok) throw new Error(`countries.geojson: HTTP ${r.status}`);
      return r.json();
    }).catch((e) => { window.__ciGlobeGeo = null; throw e; });
  }
  return window.__ciGlobeGeo;
}

function webglAvailable() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch (e) {
    return false;
  }
}

function build(root, Globe, geo) {
  const s = root.__ci;
  const el = root.querySelector(".ci-globe-canvas");
  const iso = (f) => f.properties.iso3;

  const g = new Globe(el, { animateIn: true })
    .backgroundColor("rgba(0,0,0,0)")
    .bumpImageUrl(BASE + "earth-topology.png")
    .showAtmosphere(true)
    .atmosphereColor("#6CB8F2")
    .atmosphereAltitude(0.17)
    .polygonsData(geo.features.filter((f) => iso(f) !== "ATA"))
    .polygonSideColor(() => "rgba(8, 16, 30, 0.45)")
    .polygonsTransitionDuration(350)
    .polygonLabel((f) => {
      const v = s.data.values[iso(f)];
      return v ? v.t : `<div class="ci-tip"><b>${f.properties.name}</b><br><span>No data for this year</span></div>`;
    })
    .onPolygonHover((f) => {
      s.hover = f || null;
      el.style.cursor = f && s.data.values[iso(f)] ? "pointer" : "grab";
      paint(root);
    })
    .onPolygonClick((f) => {
      if (s.data.values[iso(f)]) s.setTrigger("country", iso(f));
    });

  const controls = g.controls();
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.3;
  controls.enableDamping = true;
  // stop spinning as soon as the user takes over
  controls.addEventListener("start", () => { controls.autoRotate = false; });

  const resize = () => g.width(root.clientWidth).height(s.data.height);
  s.observer = new ResizeObserver(resize);
  s.observer.observe(root);
  resize();

  s.globe = g;
  root.querySelector(".ci-globe-status").remove();
}

function paint(root) {
  const s = root.__ci;
  const g = s.globe;
  const d = s.data;
  const iso = (f) => f.properties.iso3;
  g.polygonCapColor((f) => (f === s.hover && d.values[iso(f)] ? HOVER_CAP : (d.values[iso(f)] || {}).c || "rgba(0,0,0,0)"))
    .polygonAltitude((f) => {
      const a = (d.values[iso(f)] || {}).a || 0.004;
      return f === s.hover ? a + 0.025 : a;
    })
    .polygonStrokeColor((f) => (iso(f) === d.selected ? SELECTED : OUTLINE));
}

function update(root) {
  const s = root.__ci;
  const g = s.globe;
  const d = s.data;

  if (s.style !== d.style) {
    g.globeImageUrl(BASE + (TEXTURE[d.style] || TEXTURE.satellite));
    s.style = d.style;
  }
  paint(root);

  const first = s.regionKey === undefined;
  if (d.region && d.region.key !== s.regionKey) {
    g.pointOfView({ lat: d.region.lat, lng: d.region.lng, altitude: d.region.altitude }, first ? 0 : 1200);
    s.regionKey = d.region.key;
    if (!first) g.controls().autoRotate = false;
  }
  // fly to a newly selected country (not on first load - the region view wins there)
  if (d.focus && d.focus.key !== s.focusKey) {
    if (s.focusKey !== undefined) {
      g.controls().autoRotate = false;
      g.pointOfView({ lat: d.focus.lat, lng: d.focus.lng, altitude: 1.9 }, 1100);
    }
    s.focusKey = d.focus.key;
  }

  const lg = d.legend;
  root.querySelector(".ci-globe-legend").innerHTML = lg ? `
    <div class="ci-legend-title">${lg.title}</div>
    <div class="ci-legend-bar" style="background: linear-gradient(90deg, ${lg.stops.join(", ")})"></div>
    <div class="ci-legend-ticks">${lg.ticks.map((t) => `<span>${t}</span>`).join("")}</div>` : "";
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let root = parentElement.querySelector(".ci-globe");
  if (!root) {
    root = document.createElement("div");
    root.className = "ci-globe";
    root.innerHTML = `
      <div class="ci-globe-canvas"></div>
      <div class="ci-globe-status">Loading 3D globe…</div>
      <div class="ci-globe-legend"></div>
      <div class="ci-globe-hint">Drag to rotate · scroll to zoom · click a country</div>`;
    parentElement.appendChild(root);
    root.__ci = {};
  }
  const s = root.__ci;
  s.data = data;
  s.setTrigger = setTriggerValue;
  root.style.height = data.height + "px";

  if (!s.ready) {
    s.ready = webglAvailable()
      ? Promise.all([loadLibrary(), loadCountries()]).then(([Globe, geo]) => build(root, Globe, geo))
      : Promise.reject(new Error("this browser has WebGL turned off"));
    s.ready.catch((e) => {
      const st = root.querySelector(".ci-globe-status");
      if (st) st.textContent = "The 3D globe could not load (" + e.message + "). The table and charts still work.";
    });
  }
  s.ready.then(() => update(root)).catch(() => {});

  return () => {
    // the page was left: free the WebGL context
    if (s.observer) s.observer.disconnect();
    if (s.globe) {
      s.globe.pauseAnimation();
      if (s.globe._destructor) s.globe._destructor();
    }
    root.remove();
  };
}
