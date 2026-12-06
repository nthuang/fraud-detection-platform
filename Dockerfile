# syntax=docker/dockerfile:1
FROM python:3.13-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app
COPY docker/constraints.txt /tmp/constraints.txt

FROM base AS backend
# XGBoost and numerical wheels may require the GNU OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY docker/requirements-api.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps .
COPY scripts ./scripts
COPY sql ./sql
COPY configs ./configs
COPY tests ./tests
USER app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM base AS dashboard
COPY docker/requirements-dashboard.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt
COPY dashboard ./dashboard
COPY .streamlit/config.toml ./.streamlit/config.toml
USER app
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

FROM base AS tracking
COPY docker/requirements-mlflow.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt && mkdir -p /mlflow/artifacts && chown -R app:app /mlflow
USER app
EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "1", "--backend-store-uri", "sqlite:////mlflow/mlflow.db", "--serve-artifacts", "--artifacts-destination", "/mlflow/artifacts", "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:5000"]
