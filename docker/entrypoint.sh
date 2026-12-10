#!/bin/sh
# Container start-up: wait for Postgres -> load data -> train if needed -> run the app.
set -e
cd /app

echo "== waiting for the database"
python - <<'PY'
import os, sys, time
from sqlalchemy import create_engine, text
url = os.environ.get("DATABASE_URL")
if not url:
    print("DATABASE_URL not set - running on CSV files only")
    sys.exit(0)
eng = create_engine(url, pool_pre_ping=True)
for i in range(60):
    try:
        with eng.connect() as c:
            c.execute(text("select 1"))
        print("database is up")
        sys.exit(0)
    except Exception as exc:
        print(f"  not ready ({exc.__class__.__name__}), retrying..."); time.sleep(2)
sys.exit("database never became ready")
PY

if [ "${BUILD_DATA:-0}" = "1" ]; then
  echo "== rebuilding processed/ from raw files in /app/raw"
  python src/build_data.py /app
fi

if [ -n "$DATABASE_URL" ]; then
  echo "== loading data into PostgreSQL (unchanged tables are skipped)"
  python src/load_db.py
fi

if [ "${RETRAIN:-0}" = "1" ] || [ ! -f models/metadata.json ]; then
  echo "== training forecasting models"
  python src/train.py /app
else
  echo "== models found in models/ - skipping training (set RETRAIN=1 to retrain)"
fi

echo "== starting the dashboard on port 8501"
exec streamlit run app/app.py \
  --server.port 8501 --server.address 0.0.0.0 \
  --server.headless true --server.runOnSave false
