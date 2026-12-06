import numpy as np
import pandas as pd
import pytest
from fraud_detection.demo import (generate_transactions, train_demo, reference, profile,
    REFERENCE_END, TEST_END, ROWS_PER_HOUR, MODEL_NAME)
from fraud_detection.features import engineer_features
from fraud_detection.predictor import FraudPredictor
from fraud_detection.explainer import FraudExplainer
from fraud_detection.monitoring import build_report


@pytest.fixture(scope='module')
def demo():
    raw=generate_transactions()
    artifact,policy,frame=train_demo(raw)
    return raw,artifact,policy,frame


def test_generated_data():
    raw=generate_transactions()
    pd.testing.assert_frame_equal(raw,generate_transactions())
    assert raw.step.is_monotonic_increasing and len(raw)==TEST_END*ROWS_PER_HOUR
    assert set(raw.isFraud)=={0,1}
    assert raw.nameDest.str.contains('DEMO').all()


def test_demo_frozen_policy(demo):
    raw,artifact,policy,frame=demo
    changed=raw.copy()
    changed.loc[changed.step>REFERENCE_END,'isFraud']=1-changed.loc[changed.step>REFERENCE_END,'isFraud']
    changed.loc[changed.step>REFERENCE_END,'amount']*=10
    other,other_policy,_=train_demo(changed)
    assert policy==other_policy and policy['model_name']==MODEL_NAME
    np.testing.assert_allclose(FraudPredictor(artifact).predict(frame).fraud_probability,
                               FraudPredictor(other).predict(frame).fraud_probability)


def test_reference_profiles():
    for series,cat in [(pd.Series([1.,1.,None]),False),(pd.Series([None,None]),False),
                       (pd.Series(['A','B',None]),True)]:
        p=profile(series,cat)
        assert sum(p['reference_counts'])==len(series)
        assert p['reference_counts'][-1]==series.isna().sum()


def test_demo_monitoring_and_explanation(demo):
    raw,artifact,policy,frame=demo
    ref=reference(frame,policy)
    mask=raw.step>REFERENCE_END
    X=engineer_features(raw).loc[mask]
    predictor=FraudPredictor(artifact)
    predictions=predictor.predict(X)
    report=build_report(pd.concat([X,predictions],axis=1).assign(step=raw.step,is_fraud=raw.isFraud),ref,REFERENCE_END+1,TEST_END)
    assert report['aggregate']['transactions']==72*ROWS_PER_HOUR
    assert len(report['windows'])==3
    assert report['aggregate']['fraud_count']>0
    high=X.loc[predictions.risk_tier=='High Risk']
    assert len(high)>0
    e=FraudExplainer(predictor).explain(high.iloc[:1],12)[0]
    assert e['baseline_raw_log_odds']+sum(c['shap_value'] for c in e['top_contributing_features'])==pytest.approx(e['raw_log_odds'],abs=1e-4)


@pytest.mark.integration
def test_demo_bootstrap_postgres(tmp_path):
    import os
    from uuid import uuid4
    from fastapi.testclient import TestClient
    from fraud_detection.api import create_app
    from fraud_detection.demo import prepare_bundle, seed_bundle, verify_bundle
    from fraud_detection.investigations import InvestigationRepository
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: pytest.skip('Set FRAUD_DATABASE_URL and apply migrations')
    import psycopg
    pytest.importorskip('pyarrow')
    stream='replay-synthetic-demo-pytest-'+uuid4().hex
    root=prepare_bundle(tmp_path)
    original=verify_bundle(root)
    assert prepare_bundle(tmp_path)==root and verify_bundle(root)==original
    try:
        checkpoint, report=seed_bundle(root,dsn,stream)
        assert checkpoint['history_rows']==REFERENCE_END*ROWS_PER_HOUR
        assert checkpoint['scored_rows']==(TEST_END-REFERENCE_END)*ROWS_PER_HOUR
        repo=InvestigationRepository(dsn)
        case=repo.list_cases(stream,'probability',limit=1)[0]
        repo.update(stream,'probability',case['transaction_id'],expected_revision=0,new_status='in_review',disposition=None,actor='test',note='Persist on bootstrap rerun')
        cp2, report2=seed_bundle(root,dsn,stream)
        assert checkpoint==cp2 and report==report2
        assert repo.case(stream,'probability',case['transaction_id'])['status']=='in_review'
        with TestClient(create_app(root=root)) as client:
            assert client.get('/ready').status_code==200
            assert client.get('/model/info').json()['model_name']==MODEL_NAME
            prefix=f'/dashboard/{stream}/transactions'
            rows=client.get(prefix,params={'risk':'High Risk','limit':1}).json()
            assert rows['total']>0
            tx=rows['transactions'][0]['transaction_id']
            e=client.get(prefix+'/'+tx+'/explanation')
            assert e.status_code==200,e.text
            assert client.get(f'/monitoring/{stream}/summary').json()['aggregate']['transactions']==checkpoint['scored_rows']
            for strategy in ('probability','expected_value'):
                r=client.get(f'/dashboard/{stream}/evaluation/{strategy}')
                assert r.status_code==200 and r.json()['selected']>0
    finally:
        with psycopg.connect(dsn) as conn:
            for table in ('monitoring_runs','investigation_events','investigation_cases','investigation_windows','investigation_runs','replay_outcomes','replay_checkpoints','transactions','recipient_hour','streams'):
                conn.execute(f'DELETE FROM fraud_platform.{table} WHERE stream_id=%s',(stream,))
    (root/'models/decision_policy.json').write_text('{}')
    with pytest.raises(ValueError,match='digest mismatch'):
        prepare_bundle(tmp_path)
