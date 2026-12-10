"""End-to-end: trained ML baseline x Kaya scenario multiplier."""
import sys, pandas as pd
from forecast import Forecaster
from scenario import ScenarioEngine, Levers
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/proj"
fc = Forecaster(ROOT)
eng = ScenarioEngine(f"{ROOT}/processed/country_year.csv")

for iso, target in [("IND", 0.50), ("CHN", 0.60), ("USA", 0.70)]:
    base = fc.baseline(iso, origin=2022, to_year=2040)
    lv = Levers(energy_int=-0.03, renewable_share_target=target, label="policy")
    s = eng.project(iso, 2040, lv)
    out = eng.apply_to_baseline(iso, 2040, lv, base[["year", "co2_mt"]])
    out = out.merge(base[["year", "status"]], on="year")
    print(f"\n=== {iso}: efficiency -3%/yr + low-carbon share -> {target:.0%} by 2040 ===")
    for n in s.notes[1:]: print("  note:", n)
    print(out[out.year.isin([2022, 2025, 2030, 2035, 2040])]
          .to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
