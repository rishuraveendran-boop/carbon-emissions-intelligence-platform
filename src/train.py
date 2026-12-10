"""
train.py - Train the emission forecasting models used by the dashboard.

    python train.py "D:\\carbon_emi_project"

Two phases:
  1. EVALUATE  each horizon on a held-out window the model never saw,
               against persistence and trend baselines.
  2. FIT       a final model per horizon on all available data and save it.

Writes to <project>/models/:
  xgb_h{h}.json      one XGBoost model per horizon (portable native format)
  metadata.json      features, horizons, held-out scores, library versions

Each model predicts the ANNUALISED growth rate from origin year t to t+h.
That target lets trees extrapolate beyond the training range (a level target
cannot - see 03_model.py). forecast.py turns these into a year-by-year path.
"""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from xgboost import XGBRegressor

HORIZONS = [1, 2, 3, 5, 7, 10, 15]
VALIDATE_UP_TO = 10          # beyond this there is no clean held-out window
N_TEST_ORIGINS = 5
MIN_YEARS = 30
MIN_CO2 = 1.0                # Mt; drop micro-emitters
SEED = 0

PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=4,
              subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
              tree_method="hist", random_state=SEED, n_jobs=-1)

LEVEL = ["population", "gdp", "energy_twh", "coal_co2", "oil_co2", "gas_co2",
         "co2_per_capita", "energy_per_capita"]
MIX = ["renewables_share_energy", "fossil_share_energy", "low_carbon_share_energy",
       "renewables_share_elec", "fossil_share_elec", "carbon_intensity_elec"]


def build_features(df):
    """Everything here is known at origin year t. Nothing from t+1 onward."""
    df = df.sort_values(["iso3", "year"]).copy()
    g = df.groupby("iso3", sort=False)

    for k in (1, 2, 3, 5):
        df[f"co2_lag{k}"] = g["co2_mt"].shift(k)
    df["co2_roll3"] = g["co2_mt"].rolling(3).mean().reset_index(0, drop=True)
    df["co2_roll5"] = g["co2_mt"].rolling(5).mean().reset_index(0, drop=True)
    df["cagr1"] = df["co2_mt"] / df["co2_lag1"] - 1
    df["cagr3"] = (df["co2_mt"] / df["co2_lag3"]) ** (1 / 3) - 1
    df["cagr5"] = (df["co2_mt"] / df["co2_lag5"]) ** (1 / 5) - 1

    for c in LEVEL:
        if c in df.columns:
            df[f"{c}_g5"] = (df[c] / g[c].shift(5)) ** (1 / 5) - 1
    for c in MIX:
        if c in df.columns:
            df[f"{c}_d5"] = df[c] - g[c].shift(5)      # change in share, pp

    df["gdp_pc"] = df["gdp"] / df["population"]
    df["coal_share_co2"] = df["coal_co2"] / df["co2_mt"]
    df["gas_share_co2"] = df["gas_co2"] / df["co2_mt"]

    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


def feature_list(df):
    base = ["co2_mt", "co2_lag1", "co2_lag2", "co2_lag3", "co2_lag5",
            "co2_roll3", "co2_roll5", "cagr1", "cagr3", "cagr5",
            "gdp_pc", "coal_share_co2", "gas_share_co2", "year"]
    base += [c for c in LEVEL if c in df.columns]
    base += [f"{c}_g5" for c in LEVEL if f"{c}_g5" in df.columns]
    base += [c for c in MIX if c in df.columns]
    base += [f"{c}_d5" for c in MIX if f"{c}_d5" in df.columns]
    return base


def with_target(df, h):
    d = df.copy()
    d["future"] = d.groupby("iso3", sort=False)["co2_mt"].shift(-h)
    d["target"] = (d["future"] / d["co2_mt"]) ** (1 / h) - 1
    d = d.dropna(subset=["future", "co2_mt", "co2_lag3", "cagr3"])
    return d[np.isfinite(d["target"])]


def evaluate(df, feats, h):
    d = with_target(df, h)
    origins = np.sort(d.year.unique())
    test_origins = origins[-N_TEST_ORIGINS:]
    cut = test_origins.min() + h
    tr, te = d[d.year + h < cut], d[d.year.isin(test_origins)]

    m = XGBRegressor(**PARAMS).fit(tr[feats], tr["target"])
    cur, truth = te["co2_mt"].to_numpy(), te["future"].to_numpy()
    tg = te["target"].to_numpy()
    pg = m.predict(te[feats])
    trend = np.clip(te["cagr5"].fillna(te["cagr3"]).fillna(0).to_numpy(), -.25, .25)

    def medape(p):
        return float(np.median(np.abs(p - truth) / truth) * 100)

    ss = np.sum((tg - tg.mean()) ** 2)
    return {
        "horizon": h,
        "test_origins": f"{int(test_origins.min())}-{int(test_origins.max())}",
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "medape_model": medape(cur * (1 + pg) ** h),
        "medape_flat": medape(cur),
        "medape_trend": medape(cur * (1 + trend) ** h),
        "r2_growth": float(1 - np.sum((tg - pg) ** 2) / ss),
        "direction_pct": float(np.mean(np.sign(pg) == np.sign(tg)) * 100),
    }


def main():
    root = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
    root = root.expanduser().resolve()
    from db import read_table, source_label
    out = root / "models"
    out.mkdir(exist_ok=True)

    from db import database_url, engine as db_engine
    if database_url():
        db_engine(strict=True)          # stop now rather than silently train on CSVs
    raw = read_table("country_year")
    print(f"data source: {source_label()}")
    n = raw.groupby("iso3")["year"].transform("size")
    last = raw.groupby("iso3")["co2_mt"].transform("last")
    df = build_features(raw[(n >= MIN_YEARS) & (last >= MIN_CO2)])
    feats = feature_list(df)
    print(f"{df.iso3.nunique()} countries, {len(df):,} rows, {len(feats)} features")

    # ---- 1. evaluate
    print("\nHELD-OUT EVALUATION (median absolute % error on CO2 level)")
    print(f"{'h':>3} {'test origins':>13} {'model':>7} {'flat':>7} {'trend':>7} "
          f"{'R2 growth':>10} {'direction':>10}")
    scores = []
    for h in HORIZONS:
        if h > VALIDATE_UP_TO:
            continue
        s = evaluate(df, feats, h)
        scores.append(s)
        print(f"{h:>3} {s['test_origins']:>13} {s['medape_model']:>6.2f}% "
              f"{s['medape_flat']:>6.2f}% {s['medape_trend']:>6.2f}% "
              f"{s['r2_growth']:>10.3f} {s['direction_pct']:>9.1f}%")

    # ---- 2. final fit on everything
    print("\nFITTING FINAL MODELS")
    for h in HORIZONS:
        d = with_target(df, h)
        m = XGBRegressor(**PARAMS).fit(d[feats], d["target"])
        path = out / f"xgb_h{h}.json"
        m.save_model(path)
        tag = "" if h <= VALIDATE_UP_TO else "  (not validated: no clean test window)"
        print(f"  h={h:>2}: {len(d):,} rows -> {path.name}{tag}")

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source_label(),
        "data_md5": hashlib.md5(pd.util.hash_pandas_object(
            raw.sort_values(["iso3", "year"]), index=False).values.tobytes()).hexdigest(),
        "target": "annualised CO2 growth rate from origin year t to t+h",
        "horizons": HORIZONS,
        "validated_horizons": [h for h in HORIZONS if h <= VALIDATE_UP_TO],
        "features": feats,
        "params": PARAMS,
        "cohort": {"min_years": MIN_YEARS, "min_co2_mt": MIN_CO2,
                   "countries": int(df.iso3.nunique())},
        "evaluation": scores,
        "versions": {"python": platform.python_version(),
                     "xgboost": xgboost.__version__,
                     "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {out / 'metadata.json'}")

    from db import engine, ensure_schema
    if engine() is not None:
        from sqlalchemy import text
        ensure_schema()
        with engine().begin() as c:
            c.execute(text("INSERT INTO model_runs (trained_at, data_md5, horizons, metadata) "
                           "VALUES (:t, :m, :h, CAST(:j AS JSONB))"),
                      {"t": meta["trained_at"], "m": meta["data_md5"],
                       "h": ",".join(map(str, HORIZONS)), "j": json.dumps(meta)})
        print("recorded this run in the model_runs table")


if __name__ == "__main__":
    main()
