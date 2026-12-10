"""Does the model have SKILL, or is it just riding persistence?
Score on the growth rate itself, where persistence = predicting zero change."""
import numpy as np, pandas as pd
import importlib.util as iu, sys
spec = iu.spec_from_file_location("m", "/home/claude/03_model.py")
m = iu.module_from_spec(spec); spec.loader.exec_module(m)

df = pd.read_csv(m.SRC)
n = df.groupby("iso3")["year"].transform("size")
last = df.groupby("iso3")["co2_mt"].transform("last")
df = df[(n >= m.MIN_YEARS) & (last >= m.MIN_CO2)]
df = m.build(df).dropna(subset=["co2_lag1","co2_lag2","co2_lag3",
                                "target_level","target_growth"])
df = df[np.isfinite(df.target_growth)]
tr, te = df[df.year <= m.SPLIT_YEAR], df[df.year > m.SPLIT_YEAR]
Xtr, Xte = tr[m.FEATURES], te[m.FEATURES]
gt = te.target_growth.to_numpy()

def sc(p, label):
    ok = np.isfinite(p) & np.isfinite(gt)
    t, q = gt[ok], p[ok]
    ss = np.sum((t - t.mean())**2)
    return {"model": label,
            "MAE_growth_pp": np.mean(np.abs(t-q))*100,
            "RMSE_growth_pp": np.sqrt(np.mean((t-q)**2))*100,
            "R2_growth": 1 - np.sum((t-q)**2)/ss,
            "dir_acc_%": np.mean(np.sign(q) == np.sign(t))*100}

rows = [sc(np.zeros_like(gt), "Zero-growth baseline"),
        sc(np.full_like(gt, tr.target_growth.mean()), "Train-mean growth"),
        sc(te.growth_lag1.to_numpy(), "Last year's growth")]
for name, mod in m.models().items():
    mod.fit(Xtr, tr.target_growth)
    rows.append(sc(mod.predict(Xte), name))

r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("="*84)
print("SKILL TEST - predicting the GROWTH RATE, 2015-2024 (pp = percentage points)")
print("="*84)
print(r.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
print(f"\nactual growth: mean {gt.mean()*100:+.2f} pp, sd {gt.std()*100:.2f} pp")
