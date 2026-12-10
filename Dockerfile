FROM python:3.13-slim

# xgboost needs the OpenMP runtime; slim images do not ship it
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.lock .
RUN pip install -r requirements.lock

COPY .streamlit/ .streamlit/
COPY src/ src/
COPY app/ app/
COPY processed/ processed/
COPY docker/entrypoint.sh /entrypoint.sh
# strip Windows line endings in case the script was saved on Windows (CRLF breaks sh)
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh && mkdir -p /app/models

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

ENTRYPOINT ["/entrypoint.sh"]
