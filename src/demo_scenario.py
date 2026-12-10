import numpy as np, pandas as pd
from scenario import ScenarioEngine, Levers
SRC="/mnt/user-data/uploads/carbon_emi_project/processed/country_year.csv"
eng=ScenarioEngine(SRC)
print(f"countries available: {len(eng.countries())}")
b=eng.base_row('IND'); print(f"India base year {int(b.year)}: {b.co2_mt:,.0f} Mt\n")

# ---- VALIDATION FIRST: can the Kaya baseline hit a known future?
print("="*78); print("BACKTEST  fit trends to 2012 -> project 10y -> compare with 2022")
print("="*78)
rows=[r for c in eng.countries() if (r:=eng.backtest(c,2012,10))]
bt=pd.DataFrame(rows)
print(f"  {len(bt)} countries | median APE {bt['ape_%'].median():.2f}%  "
      f"mean {bt['ape_%'].mean():.2f}%  within 10% : {(bt['ape_%']<10).mean()*100:.0f}%")
print("\n  major emitters:")
print(bt[bt.iso3.isin(['CHN','USA','IND','RUS','JPN','DEU','BRA','ZAF'])]
        .to_string(index=False,float_format=lambda v:f"{v:,.2f}"))

# ---- SCENARIOS
print("\n"+"="*78); print("SCENARIOS FOR INDIA TO 2040"); print("="*78)
base=eng.project('IND',2040)
print("baseline annual rates:", {k:f"{v:+.2%}" for k,v in base.rates.items()})
for n in base.notes: print("  note:",n)

scen={
 "Efficiency push  (energy intensity -4%/yr)": Levers(energy_int=-0.04,label="efficiency"),
 "Decarbonise grid (carbon intensity -3%/yr)": Levers(carbon_int=-0.03,label="decarb"),
 "Renewables 20%->60% by 2040":               Levers(renewable_share_base=0.20,
                                                     renewable_share_target=0.60,
                                                     label="renew60"),
 "Combined (efficiency + renewables)":        Levers(energy_int=-0.04,
                                                     renewable_share_base=0.20,
                                                     renewable_share_target=0.60,
                                                     label="combined"),
}
bl=float(base.path.co2_mt.iloc[-1]); b0=float(base.path.co2_mt.iloc[0])
print(f"\n{'scenario':<44}{'2040 Mt':>10}{'vs base':>10}{'vs 2022':>10}")
print(f"{'Baseline (trend continues)':<44}{bl:>10,.0f}{'-':>10}{bl/b0-1:>9.0%}")
res={}
for name,lv in scen.items():
    r=eng.project('IND',2040,lv); res[name]=r
    v=float(r.path.co2_mt.iloc[-1])
    print(f"{name:<44}{v:>10,.0f}{v-bl:>+10,.0f}{v/b0-1:>9.0%}")

# ---- ATTRIBUTION
print("\n"+"="*78); print("LMDI ATTRIBUTION - combined scenario vs baseline, 2040 (Mt)")
print("="*78)
d=eng.lmdi(base,res["Combined (efficiency + renewables)"],2040)
for k in ['population','affluence','energy_int','carbon_int']:
    print(f"  {k:<14}{d[k]:>+12,.1f}")
print(f"  {'-'*26}")
print(f"  {'total':<14}{d['total']:>+12,.1f}   residual {d['residual']:+.2e}")
