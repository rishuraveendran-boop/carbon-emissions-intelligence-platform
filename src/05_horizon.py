"""
05_horizon.py - Does forecasting skill appear at longer horizons?

At origin year t (everything up to and including t is known) predict
co2 at t+h for h in 1, 3, 5, 10.

Two baselines, both honest:
  persistence  - co2 stays flat for h years
  trend        - recent 5-year CAGR compounded forward h years
A model only has skill if it beats TREND, which is the hard one.

Training targets are kept strictly before the test target window.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SRC = "/mnt/user-data/uploads/carbon_emi_project/processed/country_year.csv"
HORIZONS = [1, 3, 5, 10]
N_TEST_ORIGINS = 5
MIN_YEARS = 30
MIN_CO2 = 1.0

BASE = ["co2_mt", "population", "gdp", "energy_twh", "coal_co2", "oil_co2",
        "gas_co2", "co2_per_capita", "energy_per_capita"]


def features(df):
    df = df.sort_values(["iso3", "year"]).copy()
    g = df.groupby("iso3", sort=False)

    for k in (1, 2, 3, 5):
        df[f"co2_lag{k}"] = g["co2_mt"].shift(k)
    df["co2_roll3"] = g["co2_mt"].rolling(3).mean().reset_index(0, drop=True)
    df["co2_roll5"] = g["co2_mt"].rolling(5).mean().reset_index(0, drop=True)

    # compound growth over the last 1, 3, 5 years (known at t)
    df["cagr1"] = df["co2_mt"] / df["co2_lag1"] - 1
    df["cagr3"] = (df["co2_mt"] / df["co2_lag3"]) ** (1 / 3) - 1
    df["cagr5"] = (df["co2_mt"] / df["co2_lag5"]) ** (1 / 5) - 1

    for c in BASE[1:]:
        if c in df.columns:
            df[f"{c}_g5"] = (df[c] / g[c].shift(5)) ** (1 / 5) - 1

    df["gdp_pc"] = df["gdp"] / df["population"]
    df["coal_share"] = df["coal_co2"] / df["co2_mt"]
    df["gas_share"] = df["gas_co2"] / df["co2_mt"]

    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


FEATS = (["co2_mt", "co2_lag1", "co2_lag2", "co2_lag3", "co2_lag5",
          "co2_roll3", "co2_roll5", "cagr1", "cagr3", "cagr5",
          "population", "gdp", "energy_twh", "coal_co2", "oil_co2", "gas_co2",
          "co2_per_capita", "energy_per_capita", "gdp_pc",
          "coal_share", "gas_share", "year"]
         + [f"{c}_g5" for c in BASE[1:]])


def models():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"),
                               StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=400, min_samples_leaf=5,
                                  random_state=0, n_jobs=-1)),
        "XGBoost": XGBRegressor(n_estimators=500, learning_rate=0.05,
                                max_depth=4, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=5,
                                random_state=0, tree_method="hist", n_jobs=-1),
    }


def metrics(truth_lvl, pred_lvl, truth_g, pred_g, label):
    ok = np.isfinite(pred_lvl) & np.isfinite(truth_lvl)
    t, p = truth_lvl[ok], pred_lvl[ok]
    ss = np.sum((t - t.mean()) ** 2)
    tg, pg = truth_g[ok], pred_g[ok]
    ssg = np.sum((tg - tg.mean()) ** 2)
    return {
        "model": label,
        "MAE_Mt": np.mean(np.abs(t - p)),
        "MedAPE_%": np.median(np.abs((t - p) / t)) * 100,
        "R2_level": 1 - np.sum((t - p) ** 2) / ss,
        "R2_growth": 1 - np.sum((tg - pg) ** 2) / ssg,
        "dir_%": np.mean(np.sign(pg) == np.sign(tg)) * 100,
    }


def run(df, h):
    d = df.copy()
    g = d.groupby("iso3", sort=False)
    d["future"] = g["co2_mt"].shift(-h)
    d["target_g"] = (d["future"] / d["co2_mt"]) ** (1 / h) - 1   # annualised
    d = d.dropna(subset=["future", "co2_mt", "co2_lag3", "cagr3"])
    d = d[np.isfinite(d["target_g"])]

    origins = np.sort(d.year.unique())
    test_origins = origins[-N_TEST_ORIGINS:]
    test_target_min = test_origins.min() + h
    tr = d[d.year + h < test_target_min]
    te = d[d.year.isin(test_origins)]
    if len(te) == 0 or len(tr) < 500:
        return None, None

    Xtr, Xte = tr[FEATS], te[FEATS]
    lvl = te["future"].to_numpy()
    cur = te["co2_mt"].to_numpy()
    tg = te["target_g"].to_numpy()

    rows = []
    # baseline 1: flat
    rows.append(metrics(lvl, cur, tg, np.zeros_like(tg), "Persistence (flat)"))
    # baseline 2: compound the recent 5y CAGR
    tcagr = te["cagr5"].fillna(te["cagr3"]).fillna(0).to_numpy()
    tcagr = np.clip(tcagr, -0.25, 0.25)
    rows.append(metrics(lvl, cur * (1 + tcagr) ** h, tg, tcagr,
                        "Trend (5y CAGR)"))

    for name, m in models().items():
        m.fit(Xtr, tr["target_g"])
        pg = m.predict(Xte)
        rows.append(metrics(lvl, cur * (1 + pg) ** h, tg, pg, name))

    info = (f"h={h:>2}y | train {len(tr):,} rows (targets <= {test_target_min-1}) "
            f"| test {len(te):,} rows, origins {test_origins.min()}-{test_origins.max()}"
            f" -> targets {test_origins.min()+h}-{test_origins.max()+h}")
    return pd.DataFrame(rows), info


def main():
    df = pd.read_csv(SRC)
    n = df.groupby("iso3")["year"].transform("size")
    last = df.groupby("iso3")["co2_mt"].transform("last")
    df = features(df[(n >= MIN_YEARS) & (last >= MIN_CO2)])

    pd.set_option("display.width", 220)
    summary = []
    for h in HORIZONS:
        res, info = run(df, h)
        if res is None:
            print(f"\nh={h}: not enough data")
            continue
        print("\n" + "=" * 96)
        print(info)
        print("=" * 96)
        print(res.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

        trend = res[res.model == "Trend (5y CAGR)"].iloc[0]
        best = res[~res.model.str.contains("Persistence|Trend")] \
                  .sort_values("MedAPE_%").iloc[0]
        verdict = "BEATS trend" if best["MedAPE_%"] < trend["MedAPE_%"] else "loses to trend"
        print(f"  -> best model {best['model']}: MedAPE {best['MedAPE_%']:.2f}% "
              f"vs trend {trend['MedAPE_%']:.2f}%  ({verdict})")
        summary.append({"horizon_y": h, "best_model": best["model"],
                        "best_MedAPE": best["MedAPE_%"],
                        "trend_MedAPE": trend["MedAPE_%"],
                        "flat_MedAPE": res.iloc[0]["MedAPE_%"],
                        "best_R2_growth": best["R2_growth"],
                        "best_dir_%": best["dir_%"], "verdict": verdict})

    s = pd.DataFrame(summary)
    print("\n" + "=" * 96)
    print("SUMMARY ACROSS HORIZONS")
    print("=" * 96)
    print(s.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    s.to_csv("/home/claude/horizon_summary.csv", index=False)


if __name__ == "__main__":
    main()
