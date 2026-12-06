"""Read persisted monitoring snapshots; do not recompute on HTTP requests."""
from fastapi import APIRouter, Request, HTTPException
from .raw_api import Identifier
from .investigations import NotFound
from .postgres import DatabaseUnavailable

router=APIRouter(prefix='/monitoring',tags=['Monitoring'])


def snapshot(request,stream):
    repo=request.app.state.monitoring_repository
    if repo is None: raise HTTPException(503,'Database not configured')
    try: return repo.latest(stream)
    except NotFound as exc: raise HTTPException(404,str(exc)) from exc
    except DatabaseUnavailable as exc: raise HTTPException(503,'Database unavailable') from exc
    except Exception as exc:
        import psycopg
        if isinstance(exc,(psycopg.OperationalError,psycopg.errors.UndefinedTable,psycopg.errors.InvalidSchemaName,psycopg.errors.QueryCanceled)):
            raise HTTPException(503,'Database unavailable or migration missing') from exc
        raise


@router.get('/{stream}/summary')
def summary(request:Request,stream:Identifier):
    row=snapshot(request,stream); report=row.pop('report')
    return {**row,'report_kind':report['report_kind'],'reference_period':report['reference_period'],'start_step':report['start_step'],'end_step':report['end_step'],'aggregate':report['aggregate'],'alert_count':len(report['alerts'])}


@router.get('/{stream}/windows')
def windows(request:Request,stream:Identifier):
    report=snapshot(request,stream)['report']; return {'windows':report['windows'],'rolling':report['rolling']}


@router.get('/{stream}/drift')
def drift(request:Request,stream:Identifier):
    return snapshot(request,stream)['report']['aggregate_drift']


@router.get('/{stream}/alerts')
def alerts(request:Request,stream:Identifier):
    return snapshot(request,stream)['report']['alerts']
