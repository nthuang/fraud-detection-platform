import math
from dataclasses import replace
from uuid import uuid4
import os
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from fraud_detection.api import create_app, ModelService
from fraud_detection.explainer import FraudExplainer
from fraud_detection.features import engineer_features
from fraud_detection.stateful import Transaction, RecipientHistory, build_features, Conflict
from fraud_detection.postgres import PostgresRepository


def tx(step=1, amount=100., recipient='C1', ident='t1', stream='test'):
    return Transaction(stream, ident, step, 'TRANSFER', amount, recipient)


def test_batch_feature_parity(raw):
    expected = engineer_features(raw)
    rows = []
    for idx, row in raw.iterrows():
        prior = raw[(raw.nameDest == row.nameDest) & (raw.step < row.step)]
        h = RecipientHistory(len(prior), float(prior.amount.sum()), int(prior.step.max()) if len(prior) else None)
        rows.append(build_features(Transaction('s',str(idx),int(row.step),row.type,float(row.amount),row.nameDest),h))
    pd.testing.assert_frame_equal(pd.DataFrame(rows),expected.astype({'type':str}),check_dtype=False,rtol=1e-12,atol=1e-12)


def test_empty_history():
    f = build_features(tx(), RecipientHistory())
    assert f['recipient_prior_count'] == 0 and f['recipient_is_new'] == 1
    assert f['recipient_prior_mean'] is None and f['recipient_hours_since_last'] is None
    assert f['amount_to_recipient_mean'] is None and f['hour_sin'] == 0


def test_zero_mean():
    f = build_features(tx(step=2),RecipientHistory(2,0.,1))
    assert f['recipient_prior_mean'] == 0 and f['amount_to_recipient_mean'] is None
    assert f['recipient_is_new'] == 0


@pytest.mark.parametrize('step',[2,3])
def test_reject_current_or_future_history(step):
    with pytest.raises(ValueError):
        build_features(tx(step=2),RecipientHistory(1,100.,step))


class MemoryRepository:
    """Unit-test double, NOT a substitute for PostgreSQL integration tests."""
    def __init__(self):
        self.rows = {}
    def ready(self):
        return True
    def score(self,t,version,predict):
        key = (t.stream_id,t.transaction_id)
        if key in self.rows:
            old,result = self.rows[key]
            if old != t:
                raise Conflict('Transaction ID already exists with different input')
            return dict(result,replayed=True)
        same_stream = [old for old,_ in self.rows.values() if old.stream_id == t.stream_id]
        if any(old.step > t.step for old in same_stream):
            raise Conflict('New transaction is older than stream watermark')
        prior = [old for old in same_stream if old.nameDest == t.nameDest and old.step < t.step]
        f = build_features(t,RecipientHistory(len(prior),sum(old.amount for old in prior),max((old.step for old in prior),default=None)))
        result = PostgresRepository._result(t,version,f,predict(f),False)
        self.rows[key] = (t,result)
        return result


@pytest.fixture
def client(predictor):
    with TestClient(create_app(loader=lambda root: ModelService(predictor,FraudExplainer(predictor),'test'),raw_repository=MemoryRepository())) as c:
        yield c


def test_raw_http_flow(client,predictor):
    assert client.get('/database/ready').json() == {'status':'ready'}
    body = vars(tx())
    first = client.post('/transactions/score',json=body)
    assert first.status_code == 200, first.text
    r = first.json()
    assert r['prediction'] == predictor.predict_one(r['features'])
    assert not r['replayed']
    assert client.post('/transactions/score',json=body).json() == dict(r,replayed=True)
    second = client.post('/transactions/score',json=vars(tx(ident='t2'))).json()
    assert second['features']['recipient_prior_count'] == 0
    third = client.post('/transactions/score',json=vars(tx(step=2,ident='t3'))).json()
    assert third['features']['recipient_prior_count'] == 2
    assert third['features']['recipient_prior_total'] == 200
    assert client.post('/transactions/score',json=vars(tx(ident='t4'))).status_code == 409
    assert client.post('/transactions/score',json=dict(body,amount=200)).status_code == 409


@pytest.mark.parametrize('changes',[{'step':0},{'amount':-1},{'isFraud':1},{'transaction_id':'bad id'},{'type':'OTHER'}])
def test_bad_raw(client,changes):
    assert client.post('/transactions/score',json=dict(vars(tx()),**changes)).status_code == 422


def test_db_optional(monkeypatch,predictor):
    monkeypatch.delenv('FRAUD_DATABASE_URL',raising=False)
    with TestClient(create_app(loader=lambda root: ModelService(predictor,FraudExplainer(predictor),'test'))) as c:
        assert c.get('/ready').status_code == 200
        assert c.get('/database/ready').status_code == 503
        assert c.post('/transactions/score',json=vars(tx())).status_code == 503


@pytest.mark.integration
def test_postgres_transaction_contract(predictor):
    dsn = os.getenv('FRAUD_DATABASE_URL')
    if not dsn:
        pytest.skip('Set FRAUD_DATABASE_URL and initialize schema')
    import psycopg
    from concurrent.futures import ThreadPoolExecutor
    repo = PostgresRepository(dsn)
    assert repo.ready(), 'Initialize schema first'
    stream = 'pytest-'+uuid4().hex
    other = stream+'-other'
    def score(t,version='v1',fn=predictor.predict_one):
        return repo.score(t,version,fn)
    try:
        first = tx(stream=stream)
        result = score(first)
        assert result['features']['recipient_prior_count'] == 0
        assert score(first) == dict(result,replayed=True)
        with pytest.raises(Conflict): score(replace(first,amount=5.))
        # Simultaneous duplicate deliveries, only one committed contribution.
        duplicate = replace(first,transaction_id='concurrent')
        with ThreadPoolExecutor(max_workers=2) as pool:
            rr = list(pool.map(score,[duplicate,duplicate]))
        assert sorted(r['replayed'] for r in rr) == [False,True]
        assert all(r['features']['recipient_prior_count']==0 for r in rr)
        next_tx = replace(first,step=2,transaction_id='next')
        r = score(next_tx)
        assert r['features']['recipient_prior_count'] == 2
        assert r['features']['recipient_prior_total'] == 200
        assert score(first)['replayed']  # exact older retry still allowed
        with pytest.raises(Conflict): score(replace(first,transaction_id='late'))
        with pytest.raises(Conflict): score(replace(next_tx,transaction_id='version'),version='v2')
        def fail(_): raise RuntimeError('simulated failure')
        failed = replace(next_tx,step=3,transaction_id='failed')
        with pytest.raises(RuntimeError): score(failed,fn=fail)
        # Failure does not advance the watermark or alter aggregates.
        assert score(replace(next_tx,transaction_id='after-failure'))['features']['recipient_prior_count'] == 2
        assert score(failed)['features']['recipient_prior_count'] == 4
        assert score(replace(first,stream_id=other))['features']['recipient_prior_count'] == 0
    finally:
        with psycopg.connect(dsn) as conn:
            for table in ('transactions','recipient_hour','streams'):
                # Fixed trusted table names; only generated test stream IDs are removed.
                conn.execute(f'DELETE FROM fraud_platform.{table} WHERE stream_id IN (%s,%s)',(stream,other))
