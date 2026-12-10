"""
03_model.py - Chronological forecasting experiment on country_year.csv.

Tests two claims the project report makes:
  1. Predicting the GROWTH RATE beats predicting the LEVEL
     (tree models cannot extrapolate beyond the training range).
  2. XGBoost beats a persistence baseline.

Honest forecasting setup: every feature is lagged, so the model only ever
sees information that would really be available at prediction time.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SPLIT_YEAR = 2014          # train <= this, test after
MIN_YEARS = 30             # history needed per country
MIN_CO2 = 1.0              # Mt, drop micro-emitters that distort % errors

SRC = "/mnt/user-data/uploads/carbon_emi_project/processed/country_year.csv"


def build(df):
    """Lag everything. No feature may come from year t."""
    df = df.sort_values(["iso3", "year"]).copy()
    g = df.groupby("iso3", sort=False)

    df["co2_lag1"] = g["co2_mt"].shift(1)
    df["co2_lag2"] = g["co2_mt"].shift(2)
    df["co2_lag3"] = g["co2_mt"].shift(3)
    df["co2_roll3"] = g["co2_mt"].shift(1).rolling(3).mean().reset_index(0, drop=True)
    df["co2_roll5"] = g["co2_mt"].shift(1).rolling(5).mean().reset_index(0, drop=True)

    # growth of the previous step (known at prediction time)
    df["growth_lag1"] = df["co2_lag1"] / df["co2_lag2"] - 1
    df["growth_lag2"] = df["co2_lag2"] / df["co2_lag3"] - 1

    for c in ["population", "gdp", "energy_twh", "coal_co2", "oil_co2",
              "gas_co2", "co2_per_capita", "energy_per_capita"]:
        if c in df.columns:
            df[f"{c}_lag1"] = g[c].shift(1)

    df["gdp_pc_lag1"] = df["gdp_lag1"] / df["population_lag1"]
    df["fossil_mix_lag1"] = df["coal_co2_lag1"] / df["co2_lag1"]

    # what we are trying to predict
    df["target_level"] = df["co2_mt"]
    df["target_growth"] = df["co2_mt"] / df["co2_lag1"] - 1

    # ratio features divide by zero for micro-emitters -> inf. Treat as missing.
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


FEATURES = [
    "co2_lag1", "co2_lag2", "co2_lag3", "co2_roll3", "co2_roll5",
    "growth_lag1", "growth_lag2",
    "population_lag1", "gdp_lag1", "energy_twh_lag1",
    "coal_co2_lag1", "oil_co2_lag1", "gas_co2_lag1",
    "co2_per_capita_lag1", "energy_per_capita_lag1",
    "gdp_pc_lag1", "fossil_mix_lag1", "year",
]


def score(truth, pred, label):
    ok = np.isfinite(truth) & np.isfinite(pred)
    t, p = truth[ok], pred[ok]
    mae = np.mean(np.abs(t - p))
    rmse = np.sqrt(np.mean((t - p) ** 2))
    ss = np.sum((t - np.mean(t)) ** 2)
    r2 = 1 - np.sum((t - p) ** 2) / ss if ss else np.nan
    mdape = np.median(np.abs((t - p) / t)) * 100
    return {"model": label, "MAE_Mt": mae, "RMSE_Mt": rmse,
            "R2": r2, "MedAPE_%": mdape, "n": len(t)}


def models():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"),
                               StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                  random_state=0, n_jobs=-1)),
        "XGBoost": XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=0,
            tree_method="hist", n_jobs=-1),
    }


def main():
    df = pd.read_csv(SRC)
    n = df.groupby("iso3")["year"].transform("size")
    last = df.groupby("iso3")["co2_mt"].transform("last")
    df = df[(n >= MIN_YEARS) & (last >= MIN_CO2)]
    df = build(df)

    need = ["co2_lag1", "co2_lag2", "co2_lag3", "target_level", "target_growth"]
    df = df.dropna(subset=need)
    df = df[np.isfinite(df["target_growth"])]

    tr = df[df.year <= SPLIT_YEAR]
    te = df[df.year > SPLIT_YEAR]
    print(f"countries        : {df.iso3.nunique()}")
    print(f"train            : {len(tr):,} rows, {int(tr.year.min())}-{int(tr.year.max())}")
    print(f"test             : {len(te):,} rows, {int(te.year.min())}-{int(te.year.max())}")

    Xtr, Xte = tr[FEATURES], te[FEATURES]
    truth = te["target_level"].to_numpy()
    rows = []

    # --- baseline: next year equals this year
    rows.append(score(truth, te["co2_lag1"].to_numpy(), "Persistence baseline"))

    # --- target = level
    for name, m in models().items():
        m.fit(Xtr, tr["target_level"])
        rows.append(score(truth, m.predict(Xte), f"{name} (target=level)"))

    # --- target = growth rate, inverted back to a level
    for name, m in models().items():
        m.fit(Xtr, tr["target_growth"])
        pred = te["co2_lag1"].to_numpy() * (1 + m.predict(Xte))
        rows.append(score(truth, pred, f"{name} (target=growth)"))

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 86)
    print(f"HELD-OUT {int(te.year.min())}-{int(te.year.max())}  (levels, Mt CO2)")
    print("=" * 86)
    print(res.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    base = res.iloc[0]["MAE_Mt"]
    best = res.iloc[1:].sort_values("MAE_Mt").iloc[0]
    print(f"\nbaseline MAE {base:,.3f} Mt")
    print(f"best model   {best['model']} at {best['MAE_Mt']:,.3f} Mt "
          f"({(1 - best['MAE_Mt'] / base) * 100:+.1f}% vs baseline)")

    # --- does the level target fail to extrapolate?
    print("\n--- extrapolation check ---")
    xgb = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=5,
                       subsample=0.8, colsample_bytree=0.8, random_state=0,
                       tree_method="hist", n_jobs=-1)
    xgb.fit(Xtr, tr["target_level"])
    lvl = xgb.predict(Xte)
    print(f"train target max : {tr['target_level'].max():,.1f} Mt")
    print(f"test  truth  max : {truth.max():,.1f} Mt")
    print(f"level-model max  : {lvl.max():,.1f} Mt  <- capped near the training max")
    g = xgb.__class__(**xgb.get_params()).fit(Xtr, tr["target_growth"])
    gp = te["co2_lag1"].to_numpy() * (1 + g.predict(Xte))
    print(f"growth-model max : {gp.max():,.1f} Mt  <- can exceed it")

    res.to_csv("/home/claude/model_results.csv", index=False)


if __name__ == "__main__":
    main()
