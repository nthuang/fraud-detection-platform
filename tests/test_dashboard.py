"""API contract tests with synthetic model and repository; no DB needed."""
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from fraud_detection.api import create_app, ModelService
from fraud_detection.explainer import FraudExplainer
from fraud_detection.features import engineer_features
from fraud_detection.investigations import NotFound
from fraud_detection.dashboard_api import candidate_manifests


@pytest.fixture
def repo(raw,predictor):
    frame=engineer_features(raw)
    feat=frame.astype(object).where(frame.notna(),None).to_dict('records')[0]
    class Repo:
        version='version'; filters=None
        def streams(self): return [{'stream_id':'replay-demo','completed':True,'scored_rows':6}]
        def list_transactions(self,stream,**kwargs):
            self.filters=kwargs
            if stream!='replay-demo':raise NotFound('Stream not found')
            return dict(total=1,limit=kwargs['limit'],offset=kwargs['offset'],transactions=[self.transaction(stream,'tx1')])
        def transaction(self,stream,tx):
            if stream!='replay-demo' or tx!='tx1':raise NotFound('Transaction not found')
            return dict(transaction_id=tx,step=10,model_version=self.version,features=feat,prediction=predictor.predict_one(feat))
        def evaluate(self,stream,strategy): return {'evaluation_kind':'retrospective_synthetic','selected':1}
    return Repo()


@pytest.fixture
def client(repo,predictor,tmp_path):
    with TestClient(create_app(root=tmp_path,loader=lambda _:ModelService(predictor,FraudExplainer(predictor),'test',model_version='version'),dashboard_repository=repo)) as c:yield c


def test_streams(client): assert client.get('/dashboard/streams').json()[0]['stream_id']=='replay-demo'


def test_filters(client,repo):
    r=client.get('/dashboard/replay-demo/transactions',params=dict(risk='High Risk',kind='TRANSFER',min_step=10,max_step=12,limit=1,offset=2))
    assert r.status_code==200 and r.json()['total']==1
    assert repo.filters==dict(risk='High Risk',kind='TRANSFER',tx=None,min_step=10,max_step=12,limit=1,offset=2)


@pytest.mark.parametrize('params',[{'limit':201},{'risk':'invalid'},{'min_step':30,'max_step':10},{'offset':-1}])
def test_invalid_filter(client,params):assert client.get('/dashboard/replay-demo/transactions',params=params).status_code==422


def test_detail_missing(client):assert client.get('/dashboard/replay-demo/transactions/unknown').status_code==404


def test_explanation_parity(client):
    path='/dashboard/replay-demo/transactions/tx1'; detail=client.get(path).json(); res=client.get(path+'/explanation');assert res.status_code==200,res.text
    e=res.json(); assert e['fraud_probability']==detail['prediction']['fraud_probability']
    assert e['baseline_raw_log_odds']+sum(x['shap_value'] for x in e['top_contributing_features'])+e['remaining_shap_contribution']==pytest.approx(e['raw_log_odds'],abs=1e-5)


def test_version_conflict(client,repo):
    repo.version='other'; assert client.get('/dashboard/replay-demo/transactions/tx1/explanation').status_code==409


def test_evaluation(client):assert client.get('/dashboard/replay-demo/evaluation/expected_value').json()['evaluation_kind']=='retrospective_synthetic'


def test_candidate_manifest(tmp_path):
    root=tmp_path/'models'/'candidates'; folder=root/('a'*32); folder.mkdir(parents=True)
    (folder/'manifest.json').write_text(json.dumps(dict(run_id=folder.name,status='candidate',promotion_eligible=False,metrics={'policy_roc_auc':.9},secret='omit')))
    bad=root/('b'*32);bad.mkdir();(bad/'manifest.json').write_text('bad json')
    rows=candidate_manifests(tmp_path);assert len(rows)==1 and rows[0]['metrics']['policy_roc_auc']==.9 and 'secret' not in rows[0]


def test_candidates_endpoint(client):assert client.get('/dashboard/candidates').json()==[]


@pytest.mark.integration
def test_dashboard_postgres(tmp_path,raw,predictor):
    import os
    from uuid import uuid4
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn:pytest.skip('Set FRAUD_DATABASE_URL and apply migrations')
    import psycopg
    pytest.importorskip('pyarrow')
    from fraud_detection.replay import ReplayRepository,ReplaySpec,run_replay,fingerprint
    from fraud_detection.dashboard_api import DashboardRepository
    path=tmp_path/'raw.parquet';raw.assign(isFraud=[0,0,1,0,0,1]).to_parquet(path,index=False)
    stream='replay-dashboard-pytest-'+uuid4().hex
    spec=ReplaySpec(stream,fingerprint(path),'test-model',15,20)
    repo=DashboardRepository(dsn)
    try:
        run_replay(ReplayRepository(dsn),spec,path,predictor.predict,batch_size=3)
        with TestClient(create_app(loader=lambda _:ModelService(predictor,FraudExplainer(predictor),'test',model_version='test-model'),dashboard_repository=repo)) as c:
            assert any(s['stream_id']==stream for s in c.get('/dashboard/streams').json())
            prefix=f'/dashboard/{stream}/transactions'
            result=c.get(prefix,params={'limit':2}).json();assert result['total']==4 and len(result['transactions'])==2
            other=c.get(prefix,params={'limit':2,'offset':2}).json();assert not ({r['transaction_id'] for r in result['transactions']} & {r['transaction_id'] for r in other['transactions']})
            filtered=c.get(prefix,params={'kind':'TRANSFER','min_step':15,'max_step':15}).json();assert filtered['total']==1
            tx=filtered['transactions'][0]['transaction_id'];detail=c.get(prefix+'/'+tx).json()
            e=c.get(prefix+'/'+tx+'/explanation').json();assert e['fraud_probability']==pytest.approx(detail['prediction']['fraud_probability'])
            assert 'is_fraud' not in detail
    finally:
        with psycopg.connect(dsn) as conn:
            for table in ('replay_outcomes','replay_checkpoints','transactions','recipient_hour','streams'):
                conn.execute(f'DELETE FROM fraud_platform.{table} WHERE stream_id=%s',(stream,))
