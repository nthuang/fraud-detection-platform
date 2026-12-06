from typing import Annotated, Literal
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from .stateful import Transaction, Conflict, score_transaction
from .postgres import DatabaseUnavailable

router = APIRouter(tags=['Stateful transactions'])
Identifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r'^[A-Za-z0-9_-]+$')]


class RawTransaction(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    stream_id: Identifier
    transaction_id: Identifier
    step: Annotated[int, Field(ge=1, le=32767)]
    type: Literal['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER']
    amount: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    nameDest: Identifier


class RawScore(BaseModel):
    stream_id: str
    transaction_id: str
    step: int
    model_version: str
    replayed: bool
    features: dict[str, str | int | float | None]
    prediction: dict[str, str | float | bool]


def repository(request: Request):
    repo = request.app.state.raw_repository
    if repo is None:
        raise HTTPException(503, 'Database not configured')
    return repo


@router.get('/database/ready')
def database_ready(request: Request):
    if not repository(request).ready():
        raise HTTPException(503, 'Database unavailable or schema not initialized')
    return {'status': 'ready'}


@router.post('/transactions/score', response_model=RawScore)
def raw_score(body: RawTransaction, request: Request):
    repo = repository(request)
    svc = request.app.state.service
    if svc is None:
        raise HTTPException(503, 'Model unavailable')
    def predict(features):
        with svc.lock:
            return svc.predictor.predict_one(features)
    try:
        return score_transaction(repo, Transaction(**body.model_dump()), svc.model_version, predict)
    except Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except DatabaseUnavailable as exc:
        raise HTTPException(503, 'Database unavailable') from exc
    except ValueError as exc:
        raise HTTPException(422, 'Invalid transaction or historical feature values') from exc
