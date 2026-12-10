"""
db.py - One place that decides where data comes from.

If DATABASE_URL is set (it is inside Docker) everything is read from and
written to PostgreSQL. If not, the processed CSVs are used, so the app and the
training script still run on a laptop without a database.

    from db import read_table
    cy = read_table("country_year")
"""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed"

# Pick up DATABASE_URL from .env when scripts run outside Docker (train.py, load_db.py).
# Inside Docker, compose passes it as a real environment variable, which wins.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass

# table name -> (csv file, primary key, date columns)
TABLES = {
    "country_year": ("country_year.csv", ["iso3", "year"], []),
    "daily_sector": ("daily_sector.csv", ["country", "sector", "date"], ["date"]),
    "carbonmonitor_annual": ("carbonmonitor_annual.csv", ["country", "year"], []),
    "gcb_territorial": ("gcb_territorial.csv", ["country", "year"], []),
}

ENV_OBS_DDL = """
CREATE TABLE IF NOT EXISTS env_observations (
    location_id      BIGINT       NOT NULL,
    location_name    TEXT,
    country_code     TEXT,
    latitude         DOUBLE PRECISION,
    longitude        DOUBLE PRECISION,
    sensor_id        BIGINT       NOT NULL,
    parameter        TEXT         NOT NULL,
    units            TEXT,
    value            DOUBLE PRECISION,
    observed_at_utc  TIMESTAMPTZ  NOT NULL,
    source           TEXT,
    fetched_at_utc   TIMESTAMPTZ  NOT NULL DEFAULT now(),
    PRIMARY KEY (sensor_id, observed_at_utc)
)"""

MODEL_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS model_runs (
    run_id       SERIAL PRIMARY KEY,
    trained_at   TIMESTAMPTZ NOT NULL,
    data_md5     TEXT,
    horizons     TEXT,
    metadata     JSONB
)"""

LOADS_DDL = """
CREATE TABLE IF NOT EXISTS table_loads (
    table_name  TEXT PRIMARY KEY,
    source_md5  TEXT NOT NULL,
    rows        BIGINT NOT NULL,
    loaded_at   TIMESTAMPTZ NOT NULL DEFAULT now()
)"""

_engine = None
_db_error = None


def database_url():
    return os.environ.get("DATABASE_URL", "").strip() or None


def _short_reason(exc):
    """'password authentication failed for user "carbon"' instead of 80 lines of traceback."""
    msg = str(getattr(exc, "orig", None) or exc)
    if "FATAL:" in msg:
        msg = msg.split("FATAL:", 1)[1]
    return " ".join(msg.split())[:160]


def engine(strict=False):
    """
    SQLAlchemy engine, or None when no database is configured.

    If DATABASE_URL is set but the database cannot be reached, the dashboard
    falls back to the CSV files and shows why (db_error()); scripts that pass
    strict=True stop with the reason instead, so a bad setup is never silent.
    """
    global _engine, _db_error
    url = database_url()
    if not url:
        return None
    if _engine is None and _db_error is None:
        from sqlalchemy import create_engine, text
        eng = create_engine(url, pool_pre_ping=True)
        try:
            with eng.connect() as c:
                c.execute(text("SELECT 1"))
            _engine = eng
        except Exception as exc:
            _db_error = _short_reason(exc)
    if _engine is None and strict:
        raise SystemExit(f"Cannot connect to the database: {_db_error}\n"
                         "Check DATABASE_URL in .env (user, password, host, port, database name).")
    return _engine


def db_error():
    return _db_error


def ensure_schema():
    eng = engine()
    if eng is None:
        return
    from sqlalchemy import text
    with eng.begin() as c:
        for ddl in (ENV_OBS_DDL, MODEL_RUNS_DDL, LOADS_DDL):
            c.execute(text(ddl))
        # tables created by an earlier version lack this column
        c.execute(text("ALTER TABLE env_observations ADD COLUMN IF NOT EXISTS source TEXT"))


def read_table(name):
    eng = engine()
    csv, _, dates = TABLES[name]
    if eng is not None:
        from sqlalchemy import inspect
        if inspect(eng).has_table(name):
            df = pd.read_sql_table(name, eng)
            for d in dates:
                df[d] = pd.to_datetime(df[d])
            return df
    path = PROC / csv
    if not path.exists():
        raise FileNotFoundError(f"{name}: no database table and no {path}")
    df = pd.read_csv(path, low_memory=False)
    for d in dates:
        from anomaly import parse_dates
        df[d] = parse_dates(df[d])
    return df


def source_label():
    url = database_url()
    if not url:
        return "CSV files in processed/"
    if engine() is None:
        return "CSV files (database unreachable)"
    host = url.split("@")[-1].split("/")[0] if "@" in url else "database"
    return f"PostgreSQL ({host})"
