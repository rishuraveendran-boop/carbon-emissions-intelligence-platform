"""
load_db.py - Load processed/ CSVs into PostgreSQL.

    DATABASE_URL=postgresql+psycopg://user:pass@host:5432/carbon python src/load_db.py

Idempotent: a table is reloaded only when its CSV has changed (checked by MD5),
so the Docker container can run this on every start at no cost.
Primary keys are enforced, so a duplicate (iso3, year) can never get in.
"""

import hashlib
import sys

import pandas as pd
from sqlalchemy import text

from db import PROC, TABLES, engine, ensure_schema


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from db import database_url
    if not database_url():
        sys.exit("DATABASE_URL is not set - nothing to load into.")
    eng = engine(strict=True)
    ensure_schema()

    from anomaly import parse_dates
    for name, (csv, pk, dates) in TABLES.items():
        path = PROC / csv
        if not path.exists():
            print(f"  skip {name}: {csv} not found")
            continue
        digest = md5(path)
        with eng.connect() as c:
            row = c.execute(text("SELECT source_md5 FROM table_loads WHERE table_name = :n"),
                            {"n": name}).fetchone()
        if row and row[0] == digest:
            print(f"  {name}: unchanged, skipped")
            continue

        df = pd.read_csv(path, low_memory=False)
        for d in dates:
            df[d] = parse_dates(df[d])
        dup = df.duplicated(pk).sum()
        if dup:
            sys.exit(f"{name}: {dup} duplicate keys on {pk} - fix the data first")

        with eng.begin() as c:
            c.execute(text(f'DROP TABLE IF EXISTS "{name}"'))
        # Postgres allows at most 65,535 bound values per statement
        rows_per_batch = max(1, 60_000 // len(df.columns))
        df.to_sql(name, eng, index=False, chunksize=rows_per_batch, method="multi")
        cols = ", ".join(f'"{k}"' for k in pk)
        with eng.begin() as c:
            c.execute(text(f'ALTER TABLE "{name}" ADD PRIMARY KEY ({cols})'))
            c.execute(text("""
                INSERT INTO table_loads (table_name, source_md5, rows, loaded_at)
                VALUES (:n, :m, :r, now())
                ON CONFLICT (table_name) DO UPDATE
                SET source_md5 = EXCLUDED.source_md5, rows = EXCLUDED.rows,
                    loaded_at = now()"""), {"n": name, "m": digest, "r": len(df)})
        print(f"  {name}: loaded {len(df):,} rows, primary key ({', '.join(pk)})")


if __name__ == "__main__":
    main()
