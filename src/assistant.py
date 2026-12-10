"""
assistant.py - A rule-based assistant that answers questions from the platform's
own data and models. No language model, no internet, no invented numbers.

How it works:
  1. Find the countries, years, percentages and prices mentioned.
  2. Match the question to one intent with keyword rules.
  3. Call the same analytics the dashboards use and phrase the result,
     labelling each figure as measured, forecast or scenario.
  4. If the question does not match, or data is missing, say so and suggest
     questions it can answer - never guess.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

ALIASES = {
    "us": "USA", "usa": "USA", "u.s.": "USA", "america": "USA", "united states": "USA",
    "uk": "GBR", "u.k.": "GBR", "britain": "GBR", "great britain": "GBR", "england": "GBR",
    "russia": "RUS", "south korea": "KOR", "korea": "KOR", "north korea": "PRK",
    "uae": "ARE", "emirates": "ARE", "iran": "IRN", "vietnam": "VNM", "turkey": "TUR",
    "turkiye": "TUR", "czechia": "CZE", "czech republic": "CZE", "holland": "NLD",
    "bharat": "IND", "prc": "CHN", "saudi": "SAU",
}

EXAMPLES = [
    "Which countries emit the most?",
    "Top 10 emitters per person in 2023",
    "How do India's emissions compare with the world?",
    "Compare China and the United States",
    "How have Germany's emissions changed since 1990?",
    "What is the forecast for India in 2035?",
    "Why does the model forecast that for China?",
    "Why was Kuwait flagged in 1991?",
    "What if India reaches 50% low-carbon energy by 2035?",
    "What would 3,000 Mt cost at $50 per tonne?",
    "How accurate is the model?",
]


@dataclass
class Answer:
    text: str
    table: Optional[pd.DataFrame] = None
    intent: str = "unknown"
    figures: list = field(default_factory=list)       # (label, value, kind)


class Assistant:
    def __init__(self, country_year, forecaster=None, engine=None, annual_flags=None,
                 origin=2022):
        self.cy = country_year
        self.fc = forecaster
        self.eng = engine
        self.flags = annual_flags
        self.origin = origin
        self.latest_year = int(country_year.dropna(subset=["co2_mt"]).year.max())
        self.names = country_year.drop_duplicates("iso3").set_index("iso3").country.to_dict()
        lookup = {n.lower(): i for i, n in self.names.items()}
        lookup.update(ALIASES)
        # longest names first so "south africa" wins over "africa"
        self.lookup = sorted(lookup.items(), key=lambda kv: -len(kv[0]))

    # ------------------------------------------------------------ parsing
    def countries(self, q):
        found, ql = [], f" {q.lower()} "
        for name, iso in self.lookup:
            for m in re.finditer(rf"(?<![a-z]){re.escape(name)}(?![a-z])", ql):
                if iso not in [f[1] for f in found]:
                    found.append((m.start(), iso))
                ql = ql[:m.start()] + " " * len(name) + ql[m.end():]
        for m in re.finditer(r"\b[A-Z]{3}\b", q):
            if m.group() in self.names and m.group() not in [f[1] for f in found]:
                found.append((m.start(), m.group()))
        return [iso for _, iso in sorted(found)]

    @staticmethod
    def years(q):
        return [int(y) for y in re.findall(r"\b(19[5-9]\d|20\d\d|2100)\b", q)]

    @staticmethod
    def percents(q):
        return [float(p) for p in re.findall(r"(\d+(?:\.\d+)?)\s*%", q)]

    @staticmethod
    def price(q):
        m = re.search(r"\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:usd|dollars?)\b", q, re.I)
        return float(m.group(1) or m.group(2)) if m else None

    @staticmethod
    def quantity_mt(q):
        m = re.search(r"([\d,]+(?:\.\d+)?)\s*(mt|gt|million tonnes?|tonnes?|t)\b", q, re.I)
        if not m:
            return None
        v = float(m.group(1).replace(",", ""))
        unit = m.group(2).lower()
        return v * 1000 if unit == "gt" else v / 1e6 if unit in ("t", "tonne", "tonnes") else v

    # ------------------------------------------------------------ helpers
    def nm(self, iso):
        return self.names.get(iso, iso)

    def row(self, iso, year=None):
        d = self.cy[(self.cy.iso3 == iso)].dropna(subset=["co2_mt"])
        if year is not None:
            d = d[d.year == year]
        return d.iloc[-1] if len(d) else None

    def world(self, year, col="co2_mt"):
        y = self.cy[self.cy.year == year]
        if col == "per_capita":
            y = y.dropna(subset=["co2_mt", "population"])
            return y.co2_mt.sum() * 1e6 / y.population.sum()
        return y[col].sum()

    # ------------------------------------------------------------ routing
    def answer(self, q):
        ql = q.lower().strip()
        isos, yrs = self.countries(q), self.years(q)
        try:
            if not ql or ql in ("help", "?") or "what can you" in ql:
                return self.help()
            if re.search(r"accura|how good|reliab|error|baseline.*model|trust", ql):
                return self.accuracy()
            if re.search(r"\bcost|price|tax\b", ql) and (self.price(q) or self.quantity_mt(q)):
                return self.cost(q, isos, yrs)
            if re.search(r"what if|scenario|reach(es)?|renewable|low.carbon|efficien", ql) and isos:
                return self.scenario(q, isos[0], yrs)
            if re.search(r"why .*(flag|anomal|unusual)|anomal|flagged|unusual", ql):
                return self.anomaly(isos, yrs)
            if re.search(r"why|driv|explain|reason|factor", ql) and isos and \
                    re.search(r"forecast|predict|model|expect", ql):
                return self.drivers(isos[0])
            if re.search(r"forecast|predict|future|will .*emit|expect|outlook", ql) and isos:
                return self.forecast(isos[0], yrs)
            if re.search(r"\btop\b|highest|largest|biggest|most|rank|lowest|least|smallest", ql):
                return self.ranking(q, yrs)
            if len(isos) >= 2:
                return self.compare(isos[:2], yrs)
            if isos and re.search(r"world|global|average", ql):
                return self.vs_world(isos[0], yrs)
            if isos and re.search(r"chang|since|trend|grow|increas|decreas|fell|rose", ql):
                return self.change(isos[0], yrs)
            if isos:
                return self.profile(isos[0], yrs)
        except Exception as exc:                          # never crash the chat
            return Answer(f"I couldn't compute that ({exc.__class__.__name__}: {exc}). "
                          "Try rephrasing, or ask one of the example questions.", intent="error")
        return self.help(unmatched=True)

    # ------------------------------------------------------------ intents
    def help(self, unmatched=False):
        head = ("I didn't understand that question. " if unmatched else "") + \
            "I answer from this platform's data and models only. You can ask, for example:"
        return Answer(head + "\n\n" + "\n".join(f"- {e}" for e in EXAMPLES), intent="help")

    def profile(self, iso, yrs):
        year = yrs[0] if yrs else self.latest_year
        r = self.row(iso, year)
        if r is None:
            return Answer(f"I have no CO₂ figure for {self.nm(iso)} in {year}.", intent="profile")
        w = self.world(year)
        txt = (f"**{self.nm(iso)}, {year}** (measured, OWID)\n\n"
               f"- Total CO₂: **{r.co2_mt:,.1f} Mt** - {r.co2_mt / w * 100:.1f}% of the world total\n"
               f"- Per person: **{r.co2_per_capita:.2f} t** (world {self.world(year, 'per_capita'):.2f} t)")
        if pd.notna(r.get("co2_growth_prct")):
            txt += f"\n- Change from {year - 1}: **{r.co2_growth_prct:+.1f}%**"
        if pd.notna(r.get("low_carbon_share_energy")):
            txt += f"\n- Low-carbon share of energy: **{r.low_carbon_share_energy:.1f}%**"
        return Answer(txt, intent="profile")

    def ranking(self, q, yrs):
        ql = q.lower()
        year = yrs[0] if yrs else self.latest_year
        m = (re.search(r"\b(?:top|bottom|lowest|highest|largest|biggest|smallest)\s*(\d{1,2})\b", ql)
             or re.search(r"\b(\d{1,2})\s+(?:countries|emitters|nations)\b", ql))
        n = min(int(m.group(1)), 50) if m else 10
        per_cap = bool(re.search(r"per (person|capita|head)", ql))
        col, unit = ("co2_per_capita", "t per person") if per_cap else ("co2_mt", "Mt")
        lowest = bool(re.search(r"lowest|least|smallest|bottom", ql))
        y = self.cy[self.cy.year == year].dropna(subset=[col])
        if per_cap:
            y = y[y.population >= 1e6]                        # skip micro-states
        y = y.nsmallest(n, col) if lowest else y.nlargest(n, col)
        tbl = pd.DataFrame({"Country": y.country.values,
                            unit: y[col].round(2 if per_cap else 1).values})
        tbl.index = range(1, len(tbl) + 1)
        what = "per person" if per_cap else "total"
        txt = (f"**{'Lowest' if lowest else 'Highest'} {n} emitters ({what}), {year}** "
               f"(measured, OWID).")
        if per_cap:
            txt += " Countries under 1 million people are left out."
        else:
            share = y.co2_mt.sum() / self.world(year) * 100
            txt += f" Together they account for **{share:.0f}%** of world CO₂."
        return Answer(txt, table=tbl, intent="ranking")

    def vs_world(self, iso, yrs):
        year = yrs[0] if yrs else self.latest_year
        r = self.row(iso, year)
        if r is None:
            return Answer(f"No data for {self.nm(iso)} in {year}.", intent="vs_world")
        wpc = self.world(year, "per_capita")
        ratio = r.co2_per_capita / wpc
        txt = (f"In {year}, a person in **{self.nm(iso)}** was responsible for "
               f"**{r.co2_per_capita:.2f} t** of CO₂, against a world average of **{wpc:.2f} t** - "
               f"**{ratio:.2f}×** the average. In total {self.nm(iso)} emitted "
               f"{r.co2_mt:,.0f} Mt, {r.co2_mt / self.world(year) * 100:.1f}% of the world. "
               "(Measured, OWID. Territorial emissions: what is burned inside the country.)")
        return Answer(txt, intent="vs_world")

    def compare(self, isos, yrs):
        year = yrs[0] if yrs else self.latest_year
        rows = []
        for iso in isos:
            r = self.row(iso, year)
            if r is None:
                return Answer(f"No data for {self.nm(iso)} in {year}.", intent="compare")
            rows.append({"Country": self.nm(iso), "Total CO₂ (Mt)": round(r.co2_mt, 1),
                         "Per person (t)": round(r.co2_per_capita, 2),
                         "Change vs previous year (%)": round(r.get("co2_growth_prct", np.nan), 1),
                         "Low-carbon energy (%)": round(r.get("low_carbon_share_energy", np.nan), 1)})
        a, b = rows
        bigger = a if a["Total CO₂ (Mt)"] >= b["Total CO₂ (Mt)"] else b
        smaller = b if bigger is a else a
        txt = (f"**{a['Country']} vs {b['Country']}, {year}** (measured, OWID). "
               f"{bigger['Country']} emits **{bigger['Total CO₂ (Mt)'] / smaller['Total CO₂ (Mt)']:.1f}×** "
               f"as much CO₂ in total; per person the ratio is "
               f"**{a['Per person (t)'] / b['Per person (t)']:.2f}** ({a['Country']} ÷ {b['Country']}).")
        return Answer(txt, table=pd.DataFrame(rows).set_index("Country"), intent="compare")

    def change(self, iso, yrs):
        start = yrs[0] if yrs else 1990
        end = yrs[1] if len(yrs) > 1 else self.latest_year
        a, b = self.row(iso, start), self.row(iso, end)
        if a is None or b is None:
            return Answer(f"I need CO₂ data for {self.nm(iso)} in both {start} and {end}.",
                          intent="change")
        n = end - start
        cagr = (b.co2_mt / a.co2_mt) ** (1 / n) - 1 if n > 0 else np.nan
        pc = (b.co2_per_capita / a.co2_per_capita - 1) * 100
        txt = (f"**{self.nm(iso)}, {start} → {end}** (measured, OWID)\n\n"
               f"- Total CO₂: {a.co2_mt:,.0f} → **{b.co2_mt:,.0f} Mt** "
               f"({(b.co2_mt / a.co2_mt - 1) * 100:+.0f}%, {cagr * 100:+.2f}% a year)\n"
               f"- Per person: {a.co2_per_capita:.2f} → **{b.co2_per_capita:.2f} t** ({pc:+.0f}%)")
        if pd.notna(a.get("population")) and pd.notna(b.get("population")):
            txt += f"\n- Population: {(b.population / a.population - 1) * 100:+.0f}%"
        return Answer(txt, intent="change")

    def forecast(self, iso, yrs):
        if self.fc is None:
            return Answer("The forecasting models aren't loaded - run the training step first.",
                          intent="forecast")
        if iso not in set(self.fc.countries()):
            return Answer(f"{self.nm(iso)} isn't in the forecasting cohort (it needs 30+ years of "
                          "data and at least 1 Mt of emissions).", intent="forecast")
        target = max([y for y in yrs if y > self.latest_year], default=2035)
        target = min(target, 2045)
        path = self.fc.baseline(iso, self.origin, target)
        anchor = path.attrs.get("anchor_year", self.origin)
        a = float(path.loc[path.year == anchor, "co2_mt"].iloc[0])
        v = float(path.co2_mt.iloc[-1])
        status = path.status.iloc[-1]
        k = target - anchor
        ev = pd.DataFrame(self.fc.meta["evaluation"])
        err = float(np.interp(min(k, ev.horizon.max()), ev.horizon, ev.medape_model))
        caveat = {"forecast": f"Typical error at this range in testing: about ±{err:.0f}%.",
                  "unvalidated": "This is beyond the 10-year range the model was tested on - "
                                 "treat it as indicative.",
                  "extrapolated": "This is beyond the longest trained horizon (15 years); "
                                  "the final growth rate is simply held constant."}[status]
        txt = (f"**Baseline forecast for {self.nm(iso)}, {target}: {v:,.0f} Mt CO₂** "
               f"(model forecast, no new policy assumed).\n\n"
               f"That is {(v / a - 1) * 100:+.0f}% compared with {anchor} ({a:,.0f} Mt, measured), "
               f"or {((v / a) ** (1 / max(k, 1)) - 1) * 100:+.2f}% a year. {caveat}")
        return Answer(txt, intent="forecast")

    def drivers(self, iso):
        if self.fc is None:
            return Answer("The forecasting models aren't loaded.", intent="drivers")
        from forecast import FEATURE_LABELS
        contrib, bias, h = self.fc.explain(iso, self.origin)
        top = contrib.head(5)
        lines = [f"- {FEATURE_LABELS.get(f, f)}: **{v * 100:+.2f}** points "
                 f"({'pushes up' if v > 0 else 'pushes down'})" for f, v in top.items()]
        pred = (contrib.sum() + bias) * 100
        txt = (f"**What drives the {h}-year forecast for {self.nm(iso)}** (SHAP values from the "
               f"trained model). The model predicts **{pred:+.2f}% a year**: its average across all "
               f"training data ({bias * 100:+.2f}%), adjusted by these factors:\n\n"
               + "\n".join(lines) +
               "\n\nThis explains how the model reached its number. It is not evidence that "
               "these factors *cause* the change.")
        return Answer(txt, intent="drivers")

    def anomaly(self, isos, yrs):
        if self.flags is None:
            return Answer("Anomaly results aren't loaded.", intent="anomaly")
        f = self.flags
        if isos:
            f = f[f.iso3 == isos[0]]
        if yrs:
            f = f[f.year.isin(yrs)]
        who = self.nm(isos[0]) if isos else "any country"
        when = f" in {', '.join(map(str, yrs))}" if yrs else ""
        if f.empty:
            return Answer(f"No annual anomaly was flagged for {who}{when}. Flags need the year's "
                          "change to be far outside that country's previous 15 years "
                          "(robust z ≥ 3.5) or isolated by the Isolation Forest.", intent="anomaly")
        lines = []
        for r in f.sort_values("year").head(8).itertuples():
            lines.append(f"- **{r.country} {r.year}**: emissions {r.growth * 100:+.1f}% "
                         f"(≈{r.baseline_mt:,.1f} → {r.observed_mt:,.1f} Mt). Robust z "
                         f"{r.robust_z:+.1f}; severity {r.severity} "
                         f"({'both methods agree' if r.severity == 'High' else 'one method'}).")
        txt = (f"**Flagged years for {who}{when}:**\n\n" + "\n".join(lines) +
               "\n\nA flag means the change was unusual compared with that country's own history. "
               "It doesn't tell us the cause - check the year against known events "
               "(recessions, conflicts, data revisions).")
        return Answer(txt, intent="anomaly")

    def scenario(self, q, iso, yrs):
        if self.eng is None or self.fc is None:
            return Answer("The scenario engine isn't loaded.", intent="scenario")
        from scenario import Levers
        ql = q.lower()
        target = max([y for y in yrs if y > self.latest_year], default=2035)
        target = min(max(target, 2026), 2040)
        pcts = self.percents(q)
        lv = Levers(label="assistant")
        said = []
        if re.search(r"renewable|low.carbon|clean", ql) and pcts:
            lv.renewable_share_target = pcts[0] / 100
            said.append(f"low-carbon energy reaches {pcts[0]:.0f}% by {target}")
        if re.search(r"efficien", ql):
            rate = next((p for p in pcts if p < 15 and f"{p:.0f}%" not in " ".join(said)), 3.0)
            lv.energy_int = -abs(rate) / 100
            said.append(f"energy use per $ of GDP falls {abs(rate):.1f}% a year")
        if not said:
            return Answer("Tell me what changes - for example *'What if India reaches 50% "
                          "low-carbon energy by 2035?'* or *'What if China improves efficiency "
                          "4% a year?'*", intent="scenario")
        base = self.fc.baseline(iso, self.origin, target)
        anchor = base.attrs.get("anchor_year", self.origin)
        res = self.eng.apply_to_baseline(iso, target, lv, base[["year", "co2_mt"]])
        m_a = float(res.loc[res.year == anchor, "multiplier"].iloc[0])
        b = float(res.baseline_co2_mt.iloc[-1])
        s = b * float(res.multiplier.iloc[-1]) / m_a
        notes = self.eng.project(iso, target, lv).notes[1:]
        txt = (f"**Scenario for {self.nm(iso)}, {target}:** if {' and '.join(said)}, emissions "
               f"would be about **{s:,.0f} Mt**, against **{b:,.0f} Mt** in the baseline "
               f"(**{(s / b - 1) * 100:+.0f}%**).\n\n"
               "Baseline = model forecast; scenario = baseline × the Kaya-identity effect of "
               f"your assumptions, applied from {anchor + 1}. This is a modelled outcome, "
               "not a prediction of what a policy would achieve.")
        if notes:
            txt += "\n\n" + "\n".join(f"- {n}" for n in notes)
        return Answer(txt, intent="scenario")

    def cost(self, q, isos, yrs):
        price = self.price(q) or 50.0
        qty = self.quantity_mt(q)
        src = "the amount you gave"
        if qty is None and isos:
            year = yrs[0] if yrs else self.latest_year
            r = self.row(isos[0], year)
            if r is None:
                return Answer(f"No emissions figure for {self.nm(isos[0])} in {year}.",
                              intent="cost")
            qty, src = float(r.co2_mt), f"{self.nm(isos[0])}'s measured {year} emissions"
        if qty is None:
            return Answer("Give me an amount (e.g. '3,000 Mt') or a country, and a price "
                          "(e.g. '$50 per tonne').", intent="cost")
        usd = qty * 1e6 * price
        txt = (f"**{qty:,.1f} Mt CO₂ × ${price:,.0f}/t = ${usd / 1e9:,.1f} billion** "
               f"(using {src}).\n\nThis is for scale only. A real carbon tax depends on which "
               "activities are covered, exemptions and thresholds.")
        return Answer(txt, intent="cost")

    def accuracy(self):
        if self.fc is None:
            return Answer("The forecasting models aren't loaded.", intent="accuracy")
        ev = pd.DataFrame(self.fc.meta["evaluation"])
        tbl = ev[["horizon", "medape_model", "medape_flat", "medape_trend", "direction_pct"]]
        tbl = tbl.rename(columns={"horizon": "Years ahead", "medape_model": "Model error %",
                                  "medape_flat": "Flat error %", "medape_trend": "Trend error %",
                                  "direction_pct": "Direction right %"}).round(1)
        r10 = ev[ev.horizon == ev.horizon.max()].iloc[0]
        txt = ("**Tested on years the model never saw** (median % error on the emission level):\n\n"
               f"At {int(r10.horizon)} years ahead the model's median error is "
               f"**{r10.medape_model:.1f}%**, against {r10.medape_flat:.1f}% for assuming no change "
               f"and {r10.medape_trend:.1f}% for continuing the recent trend, and it gets the "
               f"direction right {r10.direction_pct:.0f}% of the time. At one or two years ahead "
               "it does **not** beat assuming no change - year-to-year emissions are mostly noise, "
               "so the platform focuses on 5–15-year horizons.")
        return Answer(txt, table=tbl.set_index("Years ahead"), intent="accuracy")
