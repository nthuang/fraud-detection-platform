# Financial Fraud Detection & Risk Intelligence Platform

[![CI](https://github.com/nthuang/fraud-detection-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/nthuang/fraud-detection-platform/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-16803C)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED)

An end-to-end fraud risk decision-support system that combines leakage-aware machine learning, calibrated risk scoring, chronological transaction replay, explainable predictions, capacity-constrained investigation queues, and drift monitoring. Includes a FastAPI service, PostgreSQL persistence, interactive Streamlit dashboard, reproducible candidate training, MLflow tracking, and automated CI.

**Research highlights:** 6.36 million PaySim transactions · 0.6746 held-out average precision · 93.98% of labeled fraud amount flagged at a 1.52% alert rate · 98.9% lower measured high-risk pagination query time.

> Educational simulation using synthetic financial data. Results do not demonstrate real-world fraud prevention or realized financial savings. This is a local/private application, not an authenticated public banking service.

## Quick start — no dataset required

Install Docker with Compose v2 and ensure it is running. Internet access is needed for the initial image builds.

```bash
git clone https://github.com/nthuang/fraud-detection-platform.git
cd fraud-detection-platform
docker compose -f compose.demo.yaml up -d --build
```

| Interface | URL |
| --- | --- |
| Streamlit dashboard | http://localhost:8502 |
| FastAPI / Swagger | http://localhost:8001/docs |
| Model readiness | http://localhost:8001/ready |

Select `replay-synthetic-demo-v1` in the dashboard. The one-shot `seed` service generates 13,440 artificial transactions, trains and calibrates a separate model, initializes the database, replays 5,760 held-out transactions, creates both investigation queues, and computes monitoring reports. No Kaggle download, host Python environment, or research model is required. The first startup must finish initialization before the dashboard is available.

```bash
docker compose -f compose.demo.yaml ps -a
docker compose -f compose.demo.yaml logs --tail=30 seed
```

The seed service should exit with status 0; the database, API and dashboard should become healthy. To stop the demo while retaining its volumes:

```bash
docker compose -f compose.demo.yaml down
```

The demo uses a separate database, artifact volume, network, and ports. It does not modify the original PaySim artifacts. Demo results and its illustrative 10% investigation capacity are not comparable to the research evaluation.

Review findings and current verification: [Final engineering review](docs/FINAL_REVIEW.md).

## System architecture

```mermaid
flowchart LR
    subgraph Research[Offline research and training]
        A[PaySim or generated demo data] --> B[Chronological feature engineering]
        B --> C[XGBoost training and calibration]
        C --> D[Decision policy and monitoring reference]
        C -. Candidate experiments .-> M[MLflow]
    end
    subgraph Serving[Serving and decision support]
        R[Chronological replay or raw scoring request] --> S[Point-in-time recipient state]
        S --> P[Calibrated risk scoring]
        D --> P
        P --> T[(PostgreSQL transactions and outcomes)]
        T --> Q[Investigation queues and audit history]
        T --> V[Monitoring snapshots]
        T --> F[FastAPI]
        Q --> F
        V --> F
        P --> E[TreeSHAP explanations]
        E --> F
        F --> U[Streamlit dashboard]
    end
```

- **Research:** nine notebooks compare supervised models, anomaly detection, calibration, financial trade-offs, explainability, and temporal drift.
- **Serving:** FastAPI exposes single and batch scoring, raw transaction scoring, explanations, and read/write investigation endpoints.
- **State and replay:** PostgreSQL maintains recipient history and idempotent transaction records; replay checkpoints support interruption and resumption.
- **Decision support:** two ranking strategies allocate bounded investigation capacity; case transitions use optimistic version checks and persistent audit events.
- **Monitoring:** fixed and rolling windows measure discrimination, calibration, missingness, feature and score PSI, and workload violations.
- **Operations:** Docker Compose isolates services and persistent volumes; GitHub Actions builds images and runs synthetic tests without research binaries.

## Machine learning methodology

### Dataset and leakage prevention

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) contains 6,362,620 synthetic mobile-money transactions and 8,213 labeled frauds (0.129%). The model uses 12 engineered features, including amount, log amount, transaction type, cyclical hour encoding, merchant status, prior recipient counts and amounts, time since last receipt, recipient novelty, and amount relative to prior recipient mean.

All four balance fields are excluded because the simulator can encode outcome-dependent information. Fraud flags and labels are not predictors; raw account identifiers serve only as state keys. Recipient history uses strictly earlier simulation hours, with no within-hour leakage.

| Partition | Simulation hours | Transactions |
| --- | --- | ---: |
| Training | 1–445 | 6,010,937 |
| Calibration | 446–519 | 68,033 |
| Policy selection / reference | 520–594 | 160,070 |
| Held-out test | 595–743 | 123,580 |

**Research limitation:** the original classifier used the full validation period (446–594) for early stopping and model selection before that period was split for calibration and policy fitting. Those subsets are therefore not independent of classifier selection. Initial EDA also examined the full dataset. The final test period was excluded from fitting and threshold selection, but these results should not be described as a fully blind, nested validation experiment. Future model development needs fresh temporal tuning and evaluation partitions.

```mermaid
flowchart LR
    A[Train 1–445] --> B[Calibrate 446–519]
    B --> C[Freeze policy and reference 520–594]
    C --> D[Held-out evaluation 595–743]
```

The selected shallow XGBoost model uses all positive training examples and a 10% sample of legitimate examples with population weighting. Sigmoid-logit calibration and capacity-constrained cost minimization determine the frozen decision policy before the final test. Research notebooks compare logistic regression, gradient boosting, anomaly detection and hybrid approaches; model selection is based on development data, not final holdout metrics.

### Held-out PaySim results

| Metric | Result |
| --- | ---: |
| Test transactions | 123,580 |
| Labeled fraudulent transactions | 1,654 |
| Average precision (PR summary) | 0.6746 |
| ROC-AUC | 0.9664 |
| Precision | 55.03% |
| Recall | 62.45% |
| F1 | 0.5851 |
| Alert rate | 1.519% |
| Labeled fraud amount flagged | 93.98% |

The frozen policy generated 1,877 alerts (1,033 true positives and 844 false positives). The threshold was selected under a 1% development alert-rate constraint, but the held-out alert rate rose above that constraint; the investigation queue applies a separate capacity limit. Fraud amount flagged is the fraction of labeled fraudulent transaction value associated with selected transactions, not money actually recovered.

Source: [frozen evaluation metadata](models/final_evaluation_metadata.json) and [decision policy](models/decision_policy.json). Replay verification reproduced the full held-out feature, prediction, label and metric results.

### Investigation strategy comparison

The queue ranks eligible alerts within fixed 24-hour windows and applies a separate 1% capacity rule. Expected-value ranking incorporates calibrated fraud probability, transaction amount, a hypothetical preventable fraction of 10%, and a hypothetical investigation cost of 100 currency units. It is a decision-support heuristic, not a validated loss model.

| Held-out strategy | Selected cases | Precision | Recall | Fraud amount flagged |
| --- | ---: | ---: | ---: | ---: |
| Probability | 1,216 | 58.63% | 43.11% | 74.23% |
| Expected value | 1,216 | 57.73% | 42.44% | 83.71% |

At equal workload, expected-value ranking flagged **9.48 percentage points more labeled fraud amount**. It trades some count-based precision and recall for greater amount coverage. It does not imply actual prevented losses.

### Explainability and monitoring

Native XGBoost TreeSHAP contributions explain predictions in raw log-odds units, not calibrated probability points. Contributions can be inspected on demand for individual transactions. The held-out monitoring run produced seven fixed windows, 22 rolling windows and 44 alerts; these are retrospective checks with known labels, not a live production monitoring service.

| Global feature importance | Temporal drift |
| --- | --- |
| ![Global SHAP feature importance](reports/figures/shap_global_importance.png) | ![Temporal PSI heatmap](reports/figures/temporal_psi_heatmap.png) |

[More research figures](reports/figures/) · [Research result tables](reports/results/) · [Notebooks](notebooks/)

## Dashboard

| Page | Capabilities |
| --- | --- |
| Executive Overview | Risk and evaluation KPIs, workload and financial exposure |
| Transaction Explorer | Filter, paginate, inspect and score transactions |
| Investigation Center | Review queues, update cases, inspect audit events and compare ranking strategies |
| Model Explainability | On-demand feature contributions and transaction-level explanations |
| Model Monitoring | Temporal metrics, PSI, calibration, missingness and alerts |
| Model Management | Serving metadata, candidate manifests and optional MLflow link |

The dashboard communicates with FastAPI over HTTP rather than loading its own model or directly querying PostgreSQL. Snapshot caching and on-demand explanations reduce avoidable page-rerun work.

## Performance engineering

PostgreSQL composite and JSONB expression indexes match the chronological and risk-filtered transaction queries. The following local measurements use the same held-out replay stream (123,580 scored rows) before and after indexing.

| Query | Before | After | Time reduction |
| --- | ---: | ---: | ---: |
| Transaction count | 11.873 ms | 10.556 ms | 11.1% |
| Transaction pagination | 4.818 ms | 0.071 ms | 98.5% |
| High-risk count | 46.281 ms | 0.664 ms | 98.6% |
| High-risk pagination | 6.366 ms | 0.070 ms | 98.9% |

High-risk API p95 latency fell from 58.45 to 33.94 ms (41.9% reduction), and throughput increased from 21.29 to 42.89 requests/s with one concurrent client. The baseline and indexed API measurements used 30 requests per scenario at concurrency levels 1 and 4. These are local benchmark samples, not production latency guarantees.

In a separate 100-request-per-scenario experiment using four concurrent clients and batches of 128, two Uvicorn server workers achieved 6,414 scored transactions/s versus 3,917 with one worker (63.8% higher). Sequential and database workloads did not consistently benefit from more workers, so the deployment default remains configurable and set to one worker. The benchmarks are separate experiments, not cumulative speedups.

[Benchmark reports](reports/benchmarks/) · [Index comparison](reports/benchmarks/comparison/query_comparison.csv) · [API comparison](reports/benchmarks/comparison/api_comparison.csv)

## Full PaySim research setup

The original research stack requires local data and model artifacts that are intentionally excluded from Git. For the easiest runnable demonstration, use the synthetic quick start instead.

1. Set up Python 3.13 and install the repository requirements. Install the package in editable mode for development.
2. Download PaySim from its source and place `PS_20174392719_1491204439457_log.csv` in `data/raw/`.
3. Run notebooks `00` through `08` in numerical order from the `notebooks/` directory using the project environment. They generate Parquet features, the trained serving artifact, policy and evaluation metadata, and monitoring reference. Large data and model binaries remain local.
4. Initialize the research database volume and configure Compose. Use the local development password matching the existing database if reusing a volume.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c docker/constraints.txt -r requirements.txt
python -m pip install -e . --no-deps
# Run notebooks 00–08 before starting the research service.
cp -n .env.example .env
docker volume create fraud_pgdata
docker compose up -d --build
```

For a **new** research database, populate replay, queues and monitoring from the host environment after generating the notebook artifacts:

```bash
export FRAUD_DATABASE_URL='postgresql://fraud:fraud_local_dev@127.0.0.1:5433/fraud'
python scripts/replay_transactions.py --stream replay-test-v1
python scripts/build_investigation_queue.py --stream replay-test-v1 --strategy both
python scripts/run_monitoring.py --stream replay-test-v1
```

The URL uses the example local password; substitute the configured password if changed. Do not use a real credential in source control. The research dashboard is at http://localhost:8501 and Swagger at http://localhost:8000/docs. Existing completed replay data persists in the external volume; do not run two PostgreSQL containers against the same volume.

### Candidate training and optional tracking

```bash
python scripts/train_candidate.py
python scripts/verify_candidate.py <candidate_id>
docker compose --profile tracking up -d --build mlflow
python scripts/verify_candidate.py <candidate_id> --tracking-uri http://127.0.0.1:5000
```

Replace `<candidate_id>` with the printed run ID. The candidate pipeline uses fixed-round training, separate calibration and policy data, checksummed artifacts, dependency versions and a manifest. It does not read the held-out test set or automatically promote candidates. The serving model remains unchanged. MLflow runs at http://localhost:5000 with its own storage.

## API overview

| Method and path | Purpose |
| --- | --- |
| `GET /health`, `GET /ready` | Service and model readiness |
| `GET /database/ready` | Database readiness |
| `GET /model/info` | Model metadata and thresholds |
| `POST /predict`, `POST /predict/batch` | Engineered feature scoring |
| `POST /explain` | TreeSHAP explanation |
| `POST /transactions/score` | Stateful raw transaction scoring |
| `GET /dashboard/streams` | Available replay streams |
| `GET /dashboard/{stream}/transactions` | Paginated transaction retrieval |
| `GET /investigations/{stream}/{strategy}/cases` | Investigation queue |
| `GET /monitoring/{stream}/summary` | Monitoring summary |
| `GET /dashboard/candidates` | Candidate model metadata |

Use Swagger for complete request schemas, validation rules, and additional endpoints. The API supports single and batch scoring with a maximum batch size of 1,000.

## Testing and continuous integration

The final review ran **132 backend unit tests and all nine integration tests successfully**, including the two tests requiring original research artifacts. The separate Streamlit suite passed **five tests** covering all six pages and key interactions. Read-only live checks passed against the research and synthetic APIs and all six dashboard pages. CI selects the 139 backend tests that do not require original research artifacts, plus the five Streamlit tests; the badge links to actual workflow status. See the [final review](docs/FINAL_REVIEW.md) for evidence and verification limits.

```bash
docker compose -f compose.demo.yaml exec api python -m pytest -m 'not integration' -q -p no:cacheprovider
docker compose -f compose.demo.yaml exec api python -m pytest tests/test_demo.py -m integration -q -rs -p no:cacheprovider
docker compose -f compose.demo.yaml exec api python scripts/check_dashboard_api.py --stream replay-synthetic-demo-v1

docker compose -f compose.demo.yaml exec dashboard python -m unittest discover -s dashboard/tests -v

docker compose -f compose.demo.yaml exec dashboard python dashboard/check_live.py
```

For the full research stack, run `docker compose exec api python -m pytest -q -p no:cacheprovider` after building with current code and providing research artifacts. Use `scripts/verify_replay.py` and `scripts/verify_monitoring.py` for original PaySim parity checks, not the demo.

GitHub Actions runs targeted Ruff checks, Python compilation, PostgreSQL migrations and synthetic integration tests, Docker builds, dependency consistency checks and advisory Python vulnerability audits. CI artifacts contain JUnit reports and audit output. A passing CI does not guarantee that dependencies are vulnerability-free.

## Repository layout

```text
notebooks/              # 00–08 research and evaluation
src/fraud_detection/    # features, scoring, API, replay, monitoring, training
scripts/                # bootstrap, migrations, verification, benchmarks
sql/                    # PostgreSQL schema and indexes
configs/                # candidate training configuration
dashboard/              # Streamlit app and HTTP client
models/                 # tracked metadata; local model artifacts ignored
data/                   # local datasets; tracked feature metadata
reports/                # research results, figures, benchmark reports
tests/                 # unit and integration tests
docker/                # service dependency requirements and constraints
.github/workflows/     # CI workflow
compose.yaml          # original research application
compose.demo.yaml     # independent synthetic demonstration
```

## Limitations and deployment boundary

- PaySim and the generated demo are synthetic. Real financial deployment needs independent data, model validation, fairness and operational reviews, and appropriate controls.
- Frozen thresholds can exceed their target capacity under distribution shift; queue capacity and threshold policy are deliberately distinct.
- Monitoring is retrospective and depends on labels available in replay. No real-time label-delay service or automatic retraining/promotion is implemented.
- Benchmark results depend on hardware, workload, cache state and concurrency; no production SLA is claimed.
- Services bind to local host ports. Public hosting would require authentication, authorization, HTTPS, rate limits and security hardening. No public cloud deployment is claimed.
- Model binaries are excluded from Git. Only load trusted serialized artifacts. The demo generates its own artifacts.

## Technology stack

Python · pandas · NumPy · PyArrow · scikit-learn · XGBoost · native TreeSHAP · FastAPI · PostgreSQL · psycopg · Streamlit · Plotly · MLflow · pytest · Ruff · Docker Compose · GitHub Actions
