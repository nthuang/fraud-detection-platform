"""HTTP boundary for the frozen model; requests contain engineered features only."""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
import hashlib
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Callable, Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import ProjectPaths
from .features import FEATURE_COLUMNS, validate_features
from .predictor import FraudPredictor
from .explainer import FraudExplainer

logger = logging.getLogger("uvicorn.error.fraud_detection")
MAX_BATCH_SIZE = 1000
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Binary = Annotated[int, Field(ge=0, le=1)]
RiskTier = Literal["Low Risk", "Medium Risk", "High Risk"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TransactionFeatures(StrictModel):
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: Nonnegative
    log_amount: Nonnegative
    recipient_is_merchant: Binary
    hour_sin: Annotated[float, Field(ge=-1-1e-12, le=1+1e-12)]
    hour_cos: Annotated[float, Field(ge=-1-1e-12, le=1+1e-12)]
    recipient_prior_count: Annotated[int, Field(ge=0, lt=2**53)]
    recipient_prior_total: Nonnegative
    recipient_prior_mean: Nonnegative | None
    recipient_hours_since_last: Positive | None
    recipient_is_new: Binary
    amount_to_recipient_mean: Nonnegative | None


class BatchRequest(StrictModel):
    transactions: Annotated[list[TransactionFeatures], Field(min_length=1, max_length=MAX_BATCH_SIZE)]


class ExplainRequest(StrictModel):
    transaction: TransactionFeatures
    top_n: Annotated[int, Field(ge=1, le=len(FEATURE_COLUMNS))] = 5


class Prediction(StrictModel):
    raw_probability: Probability
    fraud_probability: Probability
    risk_tier: RiskTier
    requires_investigation: bool


class BatchResponse(StrictModel):
    count: int
    predictions: list[Prediction]


class Contribution(StrictModel):
    feature: str
    feature_value: str | int | float | None
    shap_value: Finite
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class Explanation(Prediction):
    explanation_method: Literal["TreeSHAP"]
    explanation_units: Literal["raw_log_odds"]
    baseline_raw_log_odds: Finite
    raw_log_odds: Finite
    decision_threshold: Probability
    top_contributing_features: list[Contribution]
    remaining_shap_contribution: Finite


class ModelInfo(StrictModel):
    model_name: str
    feature_columns: list[str]
    decision_threshold: Probability
    high_risk_threshold: Probability
    calibration_method: Literal["sigmoid_logit"] = "sigmoid_logit"
    explanation_units: Literal["raw_log_odds"] = "raw_log_odds"
    input_kind: Literal["engineered_features"] = "engineered_features"
    max_batch_size: int = MAX_BATCH_SIZE


@dataclass
class ModelService:
    predictor: FraudPredictor
    explainer: FraudExplainer
    model_name: str
    # Conservative serialization of shared inference objects; benchmark before changing.
    lock: Lock = field(default_factory=Lock)
    model_version: str = "test-or-unversioned"


def load_service(root: Path) -> ModelService:
    paths = ProjectPaths(root)
    predictor = FraudPredictor.load(paths.model, paths.policy)
    policy = json.loads(paths.policy.read_text())
    digest = hashlib.sha256()
    for path in (paths.model, paths.policy):
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return ModelService(predictor, FraudExplainer(predictor), str(policy["model_name"]), model_version=digest.hexdigest())


def to_frame(transactions: list[TransactionFeatures]) -> pd.DataFrame:
    frame = pd.DataFrame([t.model_dump() for t in transactions])
    try:
        return validate_features(frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def create_app(root: Path | None = None, *, loader: Callable[[Path], ModelService] = load_service, raw_repository=None, investigation_repository=None, monitoring_repository=None, dashboard_repository=None) -> FastAPI:
    root = Path(root or os.environ.get("FRAUD_PROJECT_ROOT", Path.cwd())).resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = None
        try:
            app.state.service = loader(root)
            logger.info("model_loaded")
        except Exception:
            # Keep health available, but reject every model request when unavailable.
            logger.exception("model_startup_failed")
        try:
            yield
        finally:
            app.state.service = None

    app = FastAPI(title="PaySim Fraud Risk API", version="0.8.0", lifespan=lifespan,
                  description="Frozen calibrated fraud model. Accepts engineered features or raw chronological transactions with PostgreSQL; not a real banking service.")

    from .postgres import PostgresRepository
    from .raw_api import router
    dsn = os.environ.get("FRAUD_DATABASE_URL")
    app.state.raw_repository = raw_repository if raw_repository is not None else (PostgresRepository(dsn) if dsn else None)
    app.include_router(router)
    from .investigations import InvestigationRepository
    from .investigation_api import router as investigation_router
    app.state.investigation_repository = investigation_repository if investigation_repository is not None else (InvestigationRepository(dsn) if dsn else None)
    app.include_router(investigation_router)
    from .monitoring import MonitoringRepository
    from .monitoring_api import router as monitoring_router
    app.state.monitoring_repository = monitoring_repository if monitoring_repository is not None else (MonitoringRepository(dsn) if dsn else None)
    app.include_router(monitoring_router)
    from .dashboard_api import DashboardRepository, router as dashboard_router
    app.state.project_root = root
    app.state.dashboard_repository = dashboard_repository if dashboard_repository is not None else (DashboardRepository(dsn) if dsn else None)
    app.include_router(dashboard_router)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid4().hex
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error("request_failed request_id=%s error_type=%s", request_id, type(exc).__name__)
            response = JSONResponse(status_code=500, content={"detail": "Internal server error"})
        response.headers["X-Request-ID"] = request_id
        # Route templates rather than raw paths, no body/query logging.
        route = request.scope.get("route")
        logger.info("request_id=%s method=%s route=%s status=%s elapsed_ms=%.2f",
                    request_id, request.method, getattr(route, "path", "unmatched"),
                    response.status_code, (perf_counter()-start)*1000)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Do not echo financial payload values or unexpected input field names.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": [str(part) if isinstance(part, int) or part in {"body", "transaction", "transactions", "top_n", "stream_id", "transaction_id", "step", "nameDest", *FEATURE_COLUMNS} else "field" for part in e["loc"]],
             "type": e["type"], "msg": "Invalid or missing input"}
            for e in exc.errors()]})

    def service(request: Request) -> ModelService:
        result = request.app.state.service
        if result is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        return result

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        service(request)
        return {"status": "ready"}

    @app.get("/model/info", response_model=ModelInfo)
    def model_info(request: Request):
        svc = service(request)
        return ModelInfo(model_name=svc.model_name, feature_columns=list(svc.predictor.feature_columns),
                         decision_threshold=svc.predictor.decision_threshold, high_risk_threshold=svc.predictor.high_risk_threshold)

    @app.post("/predict", response_model=Prediction)
    def predict(body: TransactionFeatures, request: Request):
        svc = service(request)
        frame = to_frame([body])
        with svc.lock:
            return svc.predictor.predict(frame).to_dict("records")[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, request: Request):
        svc = service(request)
        frame = to_frame(body.transactions)
        with svc.lock:
            predictions = svc.predictor.predict(frame).to_dict("records")
        return {"count": len(predictions), "predictions": predictions}

    @app.post("/explain", response_model=Explanation)
    def explain(body: ExplainRequest, request: Request):
        svc = service(request)
        frame = to_frame([body.transaction])
        with svc.lock:
            return svc.explainer.explain(frame, top_n=body.top_n)[0]

    return app


app = create_app()
