"""Verify a completed full held-out replay against frozen notebook results."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import psycopg
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from fraud_detection.api import load_service
from fraud_detection.config import ProjectPaths
from fraud_detection.features import FEATURE_COLUMNS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',default='replay-test-v1')
    args=p.parse_args()
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: p.error('Set FRAUD_DATABASE_URL first')
    paths=ProjectPaths(Path.cwd())
    svc=load_service(paths.root)
    expected=pd.read_parquet(paths.test_data)
    meta=json.loads(paths.evaluation.read_text())
    all_p=[]; all_alerts=[]; all_y=[]; all_amount=[]; offset=0
    with psycopg.connect(dsn) as conn:
        conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
        cp=conn.execute('''SELECT c.start_step,c.end_step,c.completed,c.history_rows,c.scored_rows,s.model_version FROM fraud_platform.replay_checkpoints c JOIN fraud_platform.streams s USING(stream_id) WHERE c.stream_id=%s''',(args.stream,)).fetchone()
        if not cp or cp[:3]!=(595,743,True) or cp[4]!=len(expected) or cp[5]!=svc.model_version:
            raise SystemExit('Require a completed full test-period replay with the original model')
        if cp[3]+cp[4]!=6362620:
            raise SystemExit('Source row count does not match the original PaySim dataset')
        with conn.cursor(name='verify_replay') as cur:
            cur.execute('''SELECT t.step,t.features,t.prediction,o.is_fraud,o.source_row FROM fraud_platform.transactions t JOIN fraud_platform.replay_outcomes o USING(stream_id,transaction_id) WHERE t.stream_id=%s ORDER BY o.source_row''',(args.stream,))
            while rows:=cur.fetchmany(5000):
                ref=expected.iloc[offset:offset+len(rows)].reset_index(drop=True)
                assert len(ref)==len(rows)
                np.testing.assert_array_equal([r[4] for r in rows],np.arange(cp[3]+offset,cp[3]+offset+len(rows)))
                np.testing.assert_array_equal([r[0] for r in rows],ref.step)
                np.testing.assert_array_equal([r[3] for r in rows],ref.isFraud)
                actual=pd.DataFrame([r[1] for r in rows],columns=FEATURE_COLUMNS)
                np.testing.assert_array_equal(actual.type.astype(str),ref.type.astype(str))
                for c in FEATURE_COLUMNS[1:]:
                    np.testing.assert_allclose(actual[c].astype(float),ref[c].astype(float),rtol=1e-7,atol=1e-7,equal_nan=True,err_msg=c)
                pred=pd.DataFrame([r[2] for r in rows]); direct=svc.predictor.predict(ref)
                for c in ('raw_probability','fraud_probability'):
                    np.testing.assert_allclose(pred[c],direct[c],rtol=1e-6,atol=1e-8,err_msg=c)
                for c in ('risk_tier','requires_investigation'):
                    np.testing.assert_array_equal(pred[c],direct[c])
                all_p.extend(pred.fraud_probability); all_alerts.extend(pred.requires_investigation); all_y.extend(ref.isFraud); all_amount.extend(ref.amount); offset+=len(rows)
    assert offset==len(expected)==meta['test_transactions']
    y=np.asarray(all_y); p=np.asarray(all_p); alerts=np.asarray(all_alerts,dtype=bool); amount=np.asarray(all_amount)
    assert y.sum()==meta['test_fraudulent_transactions']
    metrics={'average_precision':average_precision_score(y,p),'roc_auc':roc_auc_score(y,p),'precision':precision_score(y,alerts),'recall':recall_score(y,alerts),'f1':f1_score(y,alerts),'alert_rate':alerts.mean(),'fraud_value_captured':amount[(y==1)&alerts].sum()/amount[y==1].sum()}
    for k,v in metrics.items(): np.testing.assert_allclose(v,meta['test_'+k],rtol=1e-6,atol=1e-6,err_msg=k)
    print(json.dumps({'rows_verified':offset,'history_rows':cp[3],**{k:float(v) for k,v in metrics.items()}},indent=2))
    print('PASS: full replay feature, prediction, outcome and frozen metric parity.')


if __name__=='__main__': main()
