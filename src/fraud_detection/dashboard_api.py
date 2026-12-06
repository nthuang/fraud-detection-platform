"""Read-only dashboard queries; analyst mutations remain in investigation_api."""
from pathlib import Path
import json
import re
from typing import Annotated, Literal
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from .raw_api import Identifier
from .investigations import InvestigationRepository, NotFound, Strategy
from .stateful import Conflict
from .postgres import DatabaseUnavailable

router = APIRouter(prefix='/dashboard', tags=['Dashboard'])
Risk = Literal['Low Risk','Medium Risk','High Risk']
Kind = Literal['CASH_IN','CASH_OUT','DEBIT','PAYMENT','TRANSFER']


class DashboardRepository(InvestigationRepository):
    def streams(self):
        with self.connect() as conn:
            return conn.execute('''SELECT s.stream_id,s.model_version,s.max_step,c.start_step,c.end_step,
                c.scored_rows,c.history_rows,c.completed FROM fraud_platform.streams s
                JOIN fraud_platform.replay_checkpoints c USING(stream_id)
                WHERE c.completed ORDER BY s.stream_id''').fetchall()

    def list_transactions(self, stream, *, risk=None, kind=None, tx=None, min_step=None,
                          max_step=None, limit=50, offset=0):
        if min_step is not None and max_step is not None and min_step > max_step:
            raise ValueError('Invalid step range')
        with self.connect() as conn:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
            if not conn.execute('SELECT 1 FROM fraud_platform.streams WHERE stream_id=%s',(stream,)).fetchone():
                raise NotFound('Stream not found')
            conditions = ['stream_id=%s']; params = [stream]
            for clause,value in [("prediction->>'risk_tier'=%s",risk),('transaction_type=%s',kind),
                                 ('transaction_id=%s',tx),('step>=%s',min_step),('step<=%s',max_step)]:
                if value is not None:
                    conditions.append(clause); params.append(value)
            where = ' AND '.join(conditions)
            total = conn.execute('SELECT count(*) AS n FROM fraud_platform.transactions WHERE '+where,params).fetchone()['n']
            rows = conn.execute('''SELECT transaction_id,step,transaction_type,amount,recipient_id,prediction
                FROM fraud_platform.transactions WHERE '''+where+' ORDER BY step,transaction_id LIMIT %s OFFSET %s',
                [*params,limit,offset]).fetchall()
            return {'total':total,'limit':limit,'offset':offset,'transactions':rows}

    def transaction(self,stream,tx):
        with self.connect() as conn:
            row = conn.execute('''SELECT t.*,s.model_version FROM fraud_platform.transactions t
                JOIN fraud_platform.streams s USING(stream_id) WHERE t.stream_id=%s AND t.transaction_id=%s''',
                (stream,tx)).fetchone()
            if row is None: raise NotFound('Transaction not found')
            return row


def call(request, method, *args, **kwargs):
    repo = request.app.state.dashboard_repository
    if repo is None: raise HTTPException(503,'Database not configured')
    try:
        return getattr(repo,method)(*args,**kwargs)
    except NotFound as exc: raise HTTPException(404,str(exc)) from exc
    except Conflict as exc: raise HTTPException(409,str(exc)) from exc
    except ValueError as exc: raise HTTPException(422,'Invalid dashboard query') from exc
    except DatabaseUnavailable as exc: raise HTTPException(503,'Database unavailable') from exc
    except Exception as exc:
        try: import psycopg
        except ImportError: raise HTTPException(503,'Database driver unavailable') from exc
        if isinstance(exc,(psycopg.OperationalError,psycopg.errors.UndefinedTable,psycopg.errors.InvalidSchemaName,psycopg.errors.QueryCanceled)):
            raise HTTPException(503,'Database unavailable or migration missing') from exc
        raise


@router.get('/streams')
def streams(request: Request):
    return call(request,'streams')


@router.get('/{stream}/transactions')
def transactions(request: Request, stream: Identifier, risk: Risk | None=None, kind: Kind | None=None,
                 tx: Identifier | None=None, min_step: Annotated[int,Query(ge=1,le=32767)] | None=None,
                 max_step: Annotated[int,Query(ge=1,le=32767)] | None=None,
                 limit: Annotated[int,Query(ge=1,le=200)]=50, offset: Annotated[int,Query(ge=0,le=10000000)]=0):
    if min_step is not None and max_step is not None and min_step > max_step:
        raise HTTPException(422,'Invalid step range')
    return call(request,'list_transactions',stream,risk=risk,kind=kind,tx=tx,min_step=min_step,max_step=max_step,limit=limit,offset=offset)


@router.get('/{stream}/transactions/{tx}')
def transaction(request: Request,stream: Identifier,tx: Identifier):
    return call(request,'transaction',stream,tx)


@router.get('/{stream}/transactions/{tx}/explanation')
def explanation(request: Request,stream: Identifier,tx: Identifier,top_n: Annotated[int,Query(ge=1,le=12)]=12):
    row=call(request,'transaction',stream,tx)
    svc=request.app.state.service
    if svc is None: raise HTTPException(503,'Model unavailable')
    if svc.model_version != row['model_version']: raise HTTPException(409,'Stored model version differs from loaded model')
    with svc.lock:
        return svc.explainer.explain(pd.DataFrame([row['features']]),top_n=top_n)[0]


@router.get('/{stream}/evaluation/{strategy}')
def evaluate(request: Request,stream: Identifier,strategy: Strategy):
    return call(request,'evaluate',stream,strategy)


def candidate_manifests(root: Path):
    """Trusted local JSON only; never deserialize a candidate model or promote it."""
    directory=root/'models'/'candidates'; result=[]
    if not directory.is_dir(): return result
    for folder in sorted(directory.iterdir()):
        if not re.fullmatch('[0-9a-f]{32}',folder.name) or folder.is_symlink(): continue
        path=folder/'manifest.json'
        try:
            if path.is_symlink() or path.stat().st_size>1_000_000: continue
            m=json.loads(path.read_text())
            if m.get('run_id')!=folder.name or m.get('status')!='candidate': continue
            result.append({k:m.get(k) for k in ('run_id','status','promotion_eligible','promotion_reason','test_set_read','metrics','elapsed_seconds','training_counts','versions','data_sha256','artifact_sha256')})
        except (OSError,ValueError,AttributeError): continue
    return result


@router.get('/candidates')
def candidates(request: Request):
    return candidate_manifests(request.app.state.project_root)
