import os
from uuid import uuid4
import pytest
from fraud_detection.investigations import (Candidate,QueuePolicy,plan_queue,validate_transition,evaluation_metrics,InvestigationRepository,NotFound)
from fraud_detection.stateful import Conflict

P=QueuePolicy(.5,.1,100.,.2)

def sample():
    return [Candidate('a',10,10,.9,True),Candidate('b',10,1000,.8,True),Candidate('c',11,10000,.1,False),Candidate('d',33,20,.5,True),Candidate('e',34,500,.9,True)]


def test_probability_vs_value():
    w,c=plan_queue(sample(),10,35,'probability',P)
    assert [x['transaction_id'] for x in c]==['a','b']
    assert w[0]['capacity']==2 and w[1]['capacity']==0
    _,v=plan_queue(sample(),10,35,'expected_value',P)
    assert [x['transaction_id'] for x in v]==['b','d']


def test_floor_and_no_carryover():
    w,c=plan_queue(sample(),10,60,'probability',QueuePolicy(.25,.1,100.,.2))
    assert [x['capacity'] for x in w]==[1,0,0]
    assert [x['selected'] for x in w]==[1,0,0]
    assert w[-1]['end_step']==60 and w[-1]['transactions']==0


def test_ties_deterministic():
    rows=[Candidate('z',1,10,.5,True),Candidate('a',1,10,.5,True)]
    assert plan_queue(rows,1,1,'probability',P)==plan_queue(rows[::-1],1,1,'probability',P)
    assert plan_queue(rows,1,1,'probability',P)[1][0]['transaction_id']=='a'


@pytest.mark.parametrize('rows',[sample()+[sample()[0]], [Candidate('x',9,1,.5,True)], [Candidate('x',10,1,.1,True)]])
def test_bad_inputs(rows):
    with pytest.raises(ValueError): plan_queue(rows,10,35,'probability',P)


def test_policy_from_metadata():
    metadata=dict(policy_frozen_before_test=True,maximum_policy_alert_rate=.01,preventable_fraud_fraction=.1,investigation_cost=100,decision_threshold=.2)
    assert QueuePolicy.from_metadata(metadata).capacity_rate==.01
    with pytest.raises(ValueError): QueuePolicy.from_metadata({**metadata,'policy_frozen_before_test':False})


def test_transition():
    validate_transition('open','in_review',None)
    validate_transition('in_review','closed','cleared')
    for args in [('open','closed','cleared'),('in_review','closed',None),('closed','open',None),('open','in_review','cleared')]:
        with pytest.raises(Conflict): validate_transition(*args)


def test_evaluation():
    m=evaluation_metrics(100,4,2,1,10000.,8000.,P)
    assert m['fraud_value_captured']==.8 and m['hypothetical_total_cost']==400 and m['hypothetical_savings']==600
    assert evaluation_metrics(0,0,0,0,0.,0.,P)['precision'] is None


def test_api(predictor,raw):
    from fastapi.testclient import TestClient
    from fraud_detection.api import create_app, ModelService
    from fraud_detection.explainer import FraudExplainer
    from fraud_detection.features import engineer_features
    features=engineer_features(raw).astype(object).where(lambda x:x.notna(),None).to_dict('records')[0]
    class Repo:
        def summary(self,*args): return {'totals':{'selected':2}}
        def list_cases(self,*args): return [{'transaction_id':'a'}]
        def case(self,*args): return {'model_version':'test','features':features}
        def events(self,*args): return []
        def update(self,*args,**kwargs): raise Conflict('stale revision')
    with TestClient(create_app(loader=lambda _:ModelService(predictor,FraudExplainer(predictor),'test',model_version='test'), investigation_repository=Repo())) as c:
        prefix='/investigations/demo/probability'
        assert c.get(prefix+'/summary').json()['totals']['selected']==2
        assert c.get(prefix+'/cases').json()['count']==1
        assert c.get(prefix+'/cases?limit=201').status_code==422
        assert c.get(prefix+'/cases/a/events').json()==[]
        assert c.get(prefix+'/cases/a/explanation').status_code==200
        assert c.patch(prefix+'/cases/a',json=dict(expected_revision=0,new_status='in_review',actor='demo',note='review')).status_code==409
        assert c.patch(prefix+'/cases/a',json=dict(expected_revision=-1,new_status='in_review',actor='demo',note='review')).status_code==422


@pytest.mark.integration
def test_postgres_investigations():
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: pytest.skip('Set FRAUD_DATABASE_URL and apply migrations')
    import psycopg
    from psycopg.types.json import Jsonb
    stream='replay-investigation-pytest-'+uuid4().hex
    repo=InvestigationRepository(dsn)
    try:
        with psycopg.connect(dsn) as conn:
            conn.execute('INSERT INTO fraud_platform.streams VALUES (%s,%s,35)',(stream,'test'))
            conn.execute('INSERT INTO fraud_platform.replay_checkpoints (stream_id,source_sha256,start_step,end_step,next_row,history_rows,scored_rows,completed) VALUES (%s,%s,10,35,5,0,5,true)',(stream,'a'*64))
            for i,c in enumerate(sample()):
                conn.execute('INSERT INTO fraud_platform.transactions (stream_id,transaction_id,step,transaction_type,amount,recipient_id,features,prediction) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)',(stream,c.transaction_id,c.step,'TRANSFER',c.amount,'C1',Jsonb({}),Jsonb(dict(fraud_probability=c.probability,requires_investigation=c.eligible))))
                conn.execute('INSERT INTO fraud_platform.replay_outcomes VALUES (%s,%s,%s,%s)',(stream,c.transaction_id,i,int(c.transaction_id=='b')))
        assert repo.build(stream,'probability',P,'test')['created']
        assert repo.build(stream,'expected_value',P,'test')['totals']['selected']==2
        rows=repo.list_cases(stream,'expected_value')
        assert [r['transaction_id'] for r in rows]==['b','d']
        assert repo.evaluate(stream,'expected_value')['fraud_value_captured']==1
        assert repo.case(stream,'expected_value','b')['status']=='open'
        # Two analysts starting the same revision must create exactly one event.
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        barrier = Barrier(2)
        def start_review(actor):
            barrier.wait(timeout=10)
            try:
                return repo.update(stream,'expected_value','b',expected_revision=0,
                    new_status='in_review',disposition=None,actor=actor,note='review')['revision']
            except Conflict:
                return 'conflict'
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(start_review, ['analyst-a', 'analyst-b']))
        assert outcomes.count(1) == 1 and outcomes.count('conflict') == 1
        assert len(repo.events(stream,'expected_value','b')) == 1
        with pytest.raises(Conflict): repo.update(stream,'expected_value','b',expected_revision=0,new_status='in_review',disposition=None,actor='demo',note='stale')
        repo.update(stream,'expected_value','b',expected_revision=1,new_status='closed',disposition='cleared',actor='demo',note='finished')
        assert len(repo.events(stream,'expected_value','b'))==2
        assert not repo.build(stream,'expected_value',P,'test')['created']
        assert repo.case(stream,'expected_value','b')['status']=='closed'
        assert repo.evaluate(stream,'expected_value')['true_positives']==1
        with pytest.raises(Conflict): repo.build(stream,'expected_value',QueuePolicy(.4,.1,100,.2),'test')
    finally:
        with psycopg.connect(dsn) as conn:
            for table in ('investigation_events','investigation_cases','investigation_windows','investigation_runs','replay_outcomes','replay_checkpoints','transactions','streams'):
                conn.execute(f'DELETE FROM fraud_platform.{table} WHERE stream_id=%s',(stream,))
