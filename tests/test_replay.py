from pathlib import Path
from uuid import uuid4
from dataclasses import replace
import os
import numpy as np
import pandas as pd
import pytest
from fraud_detection.features import engineer_features
from fraud_detection.postgres import PostgresRepository
from fraud_detection.stateful import Transaction, Conflict
from fraud_detection.replay import (ReplaySpec, ReplayRepository, features_for_hour,
    replay_segments, validated_chunk, json_records, fingerprint, run_replay)


def spec(**kwargs):
    return ReplaySpec(**dict(stream_id='replay-test',source_sha256='a'*64,model_version='v1',start_step=15,end_step=20,**kwargs))


def test_replay_segments(raw):
    raw=raw.assign(isFraud=0)
    segments=list(replay_segments(raw,15,15))
    assert [(score,len(df)) for score,df in segments]==[(False,2),(True,3)]
    assert segments[1][1].index.tolist()==[2,3,4]


def test_feature_parity_by_hour(raw):
    full=engineer_features(raw)
    for step,rows in raw.groupby('step'):
        prior=raw[raw.step<step].groupby('nameDest').agg(count=('amount','size'),total=('amount','sum'),last_step=('step','max')).reset_index()
        f=features_for_hour(rows,prior)
        pd.testing.assert_frame_equal(f.reset_index(drop=True),full.loc[rows.index].reset_index(drop=True),check_dtype=False,check_categorical=False,rtol=1e-12,atol=1e-12)


def test_split_hour_feature_parity(raw):
    r=raw[raw.step==15]
    h=pd.DataFrame([{'nameDest':'C1','count':2,'total':500.,'last_step':12}])
    whole=features_for_hour(r,h)
    split=pd.concat([features_for_hour(r.iloc[:1],h),features_for_hour(r.iloc[1:],h)],ignore_index=True)
    pd.testing.assert_frame_equal(whole,split,check_categorical=False,check_dtype=False)


def test_labels_not_features(raw):
    r=raw[raw.step==15].assign(isFraud=[0,1,0])
    h=pd.DataFrame([{'nameDest':'C1','count':2,'total':500.,'last_step':12}])
    pd.testing.assert_frame_equal(features_for_hour(r,h),features_for_hour(r.assign(isFraud=1-r.isFraud),h))


def test_json_null(raw):
    r=engineer_features(raw.iloc[:1]); record=json_records(r)[0]
    assert record['recipient_prior_mean'] is None
    import json
    json.dumps(record,allow_nan=False)


@pytest.mark.parametrize('change',[{'stream_id':'normal'},{'source_sha256':'bad'},{'end_step':1}])
def test_invalid_spec(change):
    with pytest.raises(ValueError): replace(spec(),**change)


def test_invalid_order(raw):
    with pytest.raises(ValueError): validated_chunk(raw.iloc[::-1].assign(isFraud=0))


def test_invalid_label(raw):
    with pytest.raises(ValueError): validated_chunk(raw.assign(isFraud=2))


def test_reject_future_history(raw):
    with pytest.raises(ValueError): features_for_hour(raw[raw.step==15],pd.DataFrame([{'nameDest':'C1','count':2,'total':500.,'last_step':15}]))


def test_reserved_stream():
    with pytest.raises(Conflict): PostgresRepository('not-connected').score(Transaction('replay-test','t',1,'TRANSFER',1.,'C1'),'v1',lambda x:{})


def test_resume_logic_without_db(monkeypatch,raw):
    import fraud_detection.replay as replay
    frame=validated_chunk(raw.assign(isFraud=0))
    def batches(path,size,skip):
        for i in range(skip,len(frame),size): yield i,frame.iloc[i:i+size].reset_index(drop=True)
    monkeypatch.setattr(replay,'source_batches',batches)
    class Memory:
        cp={'next_row':0,'history_rows':0,'scored_rows':0,'completed':False}
        def initialize(self,s): return self.cp.copy()
        def commit_batch(self,s,offset,df,score,predict):
            assert offset==self.cp['next_row']; self.cp['next_row']+=len(df); self.cp['scored_rows' if score else 'history_rows']+=len(df); return self.cp.copy()
        def finish(self,s,offset):
            assert offset==self.cp['next_row']; self.cp['completed']=True; return self.cp.copy()
    repo=Memory(); s=spec()
    assert run_replay(repo,s,None,None,batch_size=3,stop_after_batches=2,progress=lambda x:None)['next_row']==3
    cp=run_replay(repo,s,None,None,batch_size=2,progress=lambda x:None)
    assert cp=={'next_row':6,'history_rows':2,'scored_rows':4,'completed':True}
    assert run_replay(repo,s,None,None)==cp


@pytest.mark.integration
def test_postgres_replay(tmp_path,raw,predictor):
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: pytest.skip('Set FRAUD_DATABASE_URL and apply migrations')
    import psycopg
    pytest.importorskip('pyarrow')
    data=raw.assign(isFraud=[0,0,1,0,0,1]); path=tmp_path/'raw.parquet'; data.to_parquet(path,index=False)
    s=replace(spec(),stream_id='replay-pytest-'+uuid4().hex,source_sha256=fingerprint(path))
    repo=ReplayRepository(dsn)
    try:
        cp=run_replay(repo,s,path,predictor.predict,batch_size=3,stop_after_batches=2)
        assert cp['history_rows']==2 and cp['scored_rows']==1 and not cp['completed']
        def fail(_): raise RuntimeError('rollback')
        with pytest.raises(RuntimeError): run_replay(repo,s,path,fail,batch_size=2)
        assert repo.initialize(s)==cp
        cp=run_replay(repo,s,path,predictor.predict,batch_size=2)
        assert cp['completed'] and cp['scored_rows']==4 and cp['history_rows']==2
        assert run_replay(repo,s,path,predictor.predict)==cp
        with pytest.raises(Conflict): repo.initialize(replace(s,source_sha256='b'*64))
        with psycopg.connect(dsn) as conn:
            rows=conn.execute('''SELECT t.features,t.prediction,o.is_fraud,o.source_row FROM fraud_platform.transactions t JOIN fraud_platform.replay_outcomes o USING (stream_id,transaction_id) WHERE t.stream_id=%s ORDER BY o.source_row''',(s.stream_id,)).fetchall()
            assert [r[3] for r in rows]==[2,3,4,5]
            assert [r[2] for r in rows]==[1,0,0,1]
            expected=engineer_features(raw).iloc[2:].reset_index(drop=True)
            from fraud_detection.features import FEATURE_COLUMNS
            actual=pd.DataFrame([r[0] for r in rows],columns=FEATURE_COLUMNS)
            pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_categorical=False,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose([r[1]['fraud_probability'] for r in rows],predictor.predict(expected).fraud_probability,rtol=1e-7)
            assert conn.execute('SELECT SUM(tx_count) FROM fraud_platform.recipient_hour WHERE stream_id=%s',(s.stream_id,)).fetchone()[0]==6
    finally:
        with psycopg.connect(dsn) as conn:
            for table in ('replay_outcomes','replay_checkpoints','transactions','recipient_hour','streams'):
                conn.execute(f'DELETE FROM fraud_platform.{table} WHERE stream_id=%s',(s.stream_id,))
