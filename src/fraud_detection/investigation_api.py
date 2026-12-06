"""Local analyst workflow. Caller-supplied actor is not authenticated identity."""
from typing import Annotated
import pandas as pd
from fastapi import APIRouter, HTTPException, Request, Query
from pydantic import BaseModel, ConfigDict, Field
from .raw_api import Identifier
from .investigations import Strategy, Status, Disposition, NotFound
from .stateful import Conflict
from .postgres import DatabaseUnavailable

router=APIRouter(prefix='/investigations',tags=['Investigations'])


class CaseUpdate(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    expected_revision: Annotated[int,Field(ge=0)]
    new_status: Status
    disposition: Disposition | None = None
    actor: Annotated[str,Field(min_length=1,max_length=100)]
    note: Annotated[str,Field(min_length=1,max_length=2000)]


def call(request, method, *args, **kwargs):
    repo=request.app.state.investigation_repository
    if repo is None: raise HTTPException(503,'Database not configured')
    try:
        return getattr(repo,method)(*args,**kwargs)
    except NotFound as exc: raise HTTPException(404,str(exc)) from exc
    except Conflict as exc: raise HTTPException(409,str(exc)) from exc
    except DatabaseUnavailable as exc: raise HTTPException(503,'Database unavailable') from exc
    except ValueError as exc: raise HTTPException(422,'Invalid investigation input') from exc
    except Exception as exc:
        # Lazy import preserves engineered-only API without database dependency.
        try:
            import psycopg
        except ImportError:
            raise HTTPException(503,'Database driver unavailable') from exc
        if isinstance(exc,(psycopg.OperationalError,psycopg.errors.UndefinedTable,psycopg.errors.InvalidSchemaName,psycopg.errors.LockNotAvailable,psycopg.errors.QueryCanceled)):
            raise HTTPException(503,'Database unavailable or migration missing') from exc
        raise


@router.get('/{stream}/{strategy}/summary')
def summary(request: Request, stream: Identifier, strategy: Strategy):
    return call(request,'summary',stream,strategy)


@router.get('/{stream}/{strategy}/cases')
def cases(request: Request, stream: Identifier, strategy: Strategy, status: Status | None=None,
          limit: Annotated[int,Query(ge=1,le=200)]=50, offset: Annotated[int,Query(ge=0)]=0):
    rows=call(request,'list_cases',stream,strategy,status,limit,offset)
    return {'count':len(rows),'limit':limit,'offset':offset,'cases':rows}


@router.get('/{stream}/{strategy}/cases/{tx}')
def case(request: Request, stream: Identifier, strategy: Strategy, tx: Identifier):
    return call(request,'case',stream,strategy,tx)


@router.patch('/{stream}/{strategy}/cases/{tx}')
def update(request: Request, stream: Identifier, strategy: Strategy, tx: Identifier, body: CaseUpdate):
    return call(request,'update',stream,strategy,tx,**body.model_dump())


@router.get('/{stream}/{strategy}/cases/{tx}/events')
def events(request: Request, stream: Identifier, strategy: Strategy, tx: Identifier):
    return call(request,'events',stream,strategy,tx)


@router.get('/{stream}/{strategy}/cases/{tx}/explanation')
def explanation(request: Request, stream: Identifier, strategy: Strategy, tx: Identifier,
                top_n: Annotated[int,Query(ge=1,le=12)]=5):
    row=call(request,'case',stream,strategy,tx)
    svc=request.app.state.service
    if svc is None: raise HTTPException(503,'Model unavailable')
    if row['model_version'] != svc.model_version: raise HTTPException(409,'Stored model version differs from loaded model')
    with svc.lock:
        result=svc.explainer.explain(pd.DataFrame([row['features']]),top_n=top_n)[0]
    return result
