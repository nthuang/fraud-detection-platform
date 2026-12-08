import os
from copy import deepcopy
from uuid import uuid4
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from fraud_detection.monitoring import MONITORS,psi_counts,psi,validate_reference,build_report,MonitoringRepository
from fraud_detection.features import FEATURE_COLUMNS,engineer_features
from fraud_detection.api import create_app,ModelService
from fraud_detection.explainer import FraudExplainer
from fraud_detection.investigations import NotFound
from fraud_detection.stateful import Conflict


@pytest.fixture
def ref():
    profiles={c:dict(kind='numeric',min=0,max=1,edges=[.5],labels=['BELOW_MIN','bin_0','bin_1','ABOVE_MAX','MISSING'],reference_counts=[0,2,2,0,0],reference_missing_rate=0.) for c in MONITORS}
    profiles['type']=dict(kind='categorical',categories=['TRANSFER','PAYMENT'],labels=['value=TRANSFER','value=PAYMENT','OTHER','MISSING'],reference_counts=[2,2,0,0],reference_missing_rate=0.)
    return dict(schema_version=1,feature_columns=list(FEATURE_COLUMNS),reference_period=dict(start_step=1,end_step=14,transactions=4),reference_profiles=profiles,window_hours=24,rolling_stride_hours=6,minimum_window_rows=2,minimum_window_fraud=1,psi_warning=.1,psi_critical=.25,psi_pseudocount=.5,missing_rate_warning=.05,calibration_bin_edges=[0,.1,.5,1],decision_threshold=.16,high_risk_threshold=.93,maximum_alert_rate=.01,high_risk_alert_rate=.001)


@pytest.fixture
def frame(raw,predictor):
    X=engineer_features(raw).iloc[2:].reset_index(drop=True)
    return pd.concat([X,predictor.predict(X).reset_index(drop=True)],axis=1).assign(step=[15,15,15,20],is_fraud=[1,0,0,1])


def test_numeric_bins(ref):
    assert psi_counts(pd.Series([-1,0,.49,.5,1,2,None,np.inf]),ref['reference_profiles']['amount']).tolist()==[1,2,2,1,2]


def test_categorical_bins(ref):
    assert psi_counts(pd.Series(['TRANSFER','PAYMENT','DEBIT',None]),ref['reference_profiles']['type']).tolist()==[1,1,1,1]


def test_all_missing_bins():
    assert psi_counts(pd.Series([None,5,np.inf]),{'kind':'all_missing','labels':['FINITE_UNSEEN','MISSING']}).tolist()==[1,2]


def test_psi():
    assert psi([0,10],[0,10],.5)==0
    assert psi([0,10],[10,0],.5)>1
    assert psi([0,10],[0,0],.5) is None


def test_invalid_reference(ref):
    validate_reference(ref)
    ref['reference_profiles']['amount']['reference_counts'][0]=5
    with pytest.raises(ValueError):validate_reference(ref)


def test_period_and_rolling(ref,frame):
    report=build_report(frame,ref,15,65)
    assert [(w['start_step'],w['end_step']) for w in report['windows']]==[(15,38),(39,62),(63,65)]
    assert report['rolling'][-1]['end_step']==65
    assert sum(w['metrics']['transactions'] for w in report['windows'])==4
    assert report['windows'][-1]['drift'][0]['status']=='Insufficient data'
    assert report['windows'][-1]['metrics']['roc_auc'] is None


def test_calibration_and_capacity(ref,frame):
    frame=frame.assign(fraud_probability=[.99,.2,.1,.05],requires_investigation=[True,True,False,False])
    r=build_report(frame,ref,15,20); m=r['aggregate']
    assert m['alert_count']==2 and m['review_capacity']==0 and m['excess_alerts']==2
    assert m['precision']==.5 and m['recall']==.5
    assert sum(b['count'] for b in m['calibration_bins'])==4
    assert {a['alert_type'] for a in r['alerts']} >= {'capacity_violation','priority_capacity_violation'}


def test_no_label_leakage_in_drift(ref,frame):
    a=build_report(frame,ref,15,20); b=build_report(frame.assign(is_fraud=1-frame.is_fraud),ref,15,20)
    assert a['aggregate_drift']==b['aggregate_drift'] and a['alerts']==b['alerts']


def test_overlap_and_mismatch(ref,frame):
    with pytest.raises(ValueError):build_report(frame,ref,14,20)
    with pytest.raises(ValueError):build_report(frame.assign(requires_investigation=~frame.requires_investigation),ref,15,20)


def test_api(ref,frame,predictor):
    report=build_report(frame,ref,15,20)
    class Repo:
        def latest(self,stream):
            if stream!='demo':raise NotFound('Monitoring report not found')
            return dict(stream_id=stream,reference_sha256='a'*64,report=deepcopy(report))
    with TestClient(create_app(loader=lambda _:ModelService(predictor,FraudExplainer(predictor),'test'),monitoring_repository=Repo())) as c:
        for path in ('summary','windows','drift','alerts'):assert c.get('/monitoring/demo/'+path).status_code==200
        assert c.get('/monitoring/demo/summary').json()['aggregate']['transactions']==4
        assert c.get('/monitoring/missing/summary').status_code==404


@pytest.mark.integration
def test_monitoring_postgres(tmp_path,raw,predictor,ref):
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn:pytest.skip('Set FRAUD_DATABASE_URL and apply migrations')
    import psycopg
    pytest.importorskip('pyarrow')
    from fraud_detection.replay import ReplayRepository,ReplaySpec,run_replay,fingerprint
    path=tmp_path/'raw.parquet';raw.assign(isFraud=[0,0,1,0,0,1]).to_parquet(path,index=False)
    stream = 'replay-monitor-pytest-' + uuid4().hex
    # Match the replay contract from test_replay.
    s=ReplaySpec(stream,fingerprint(path),'test-model',15,20)
    repo=MonitoringRepository(dsn)
    try:
        run_replay(ReplayRepository(dsn),s,path,predictor.predict,batch_size=3,stop_after_batches=1)
        with pytest.raises(Conflict):repo.run(stream,ref,'a'*64,'test-model')
        run_replay(ReplayRepository(dsn),s,path,predictor.predict,batch_size=2)
        first=repo.run(stream,ref,'a'*64,'test-model'); second=repo.run(stream,ref,'a'*64,'test-model')
        assert first['created'] and not second['created'] and first['report']==second['report']
        assert repo.latest(stream)['report']['aggregate']['transactions']==4
    finally:
        with psycopg.connect(dsn) as conn:
            for table in ('monitoring_runs','replay_outcomes','replay_checkpoints','transactions','recipient_hour','streams'):
                conn.execute(f'DELETE FROM fraud_platform.{table} WHERE stream_id=%s',(stream,))


@pytest.mark.parametrize('field,value', [
    ('psi_pseudocount', float('nan')), ('psi_pseudocount', float('inf')),
    ('psi_critical', float('inf')), ('window_hours', 1.5),
    ('rolling_stride_hours', True), ('minimum_window_rows', 2.5),
    ('calibration_bin_edges', [0, float('nan'), 1]),
    ('reference_period', dict(start_step=14, end_step=1, transactions=4)),
])
def test_invalid_reference_configuration_fails_before_reporting(ref, frame, field, value):
    ref[field] = value
    with pytest.raises(ValueError):
        build_report(frame, ref, 15, 20)


def test_zero_fraud_window_is_json_safe(ref, frame):
    import json
    report = build_report(frame.assign(is_fraud=0), ref, 15, 65)
    assert report['aggregate']['recall'] is None
    assert report['aggregate']['fraud_value_captured'] is None
    assert report['aggregate']['roc_auc'] is None
    assert report['windows'][-1]['metrics']['transactions'] == 0
    json.dumps(report, allow_nan=False)
