"""Read-only live HTTP smoke test for the dashboard API."""
import argparse
import httpx


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stream',default='replay-test-v1');p.add_argument('--base-url',default='http://127.0.0.1:8000');a=p.parse_args()
    with httpx.Client(base_url=a.base_url,timeout=65) as c:
        def get(path,**kwargs):
            r=c.get(path,**kwargs);r.raise_for_status();return r.json()
        assert any(s['stream_id']==a.stream for s in get('/dashboard/streams'))
        prefix=f'/dashboard/{a.stream}/transactions';rows=get(prefix,params={'limit':5});assert rows['total']>=len(rows['transactions'])>0
        row=rows['transactions'][0];tx=row['transaction_id'];detail=get(prefix+'/'+tx);explanation=get(prefix+'/'+tx+'/explanation')
        assert abs(detail['prediction']['fraud_probability']-explanation['fraud_probability'])<1e-10
        assert get(prefix,params={'tx':tx})['total']==1
        for strategy in ['probability','expected_value']:
            evaluation=get(f'/dashboard/{a.stream}/evaluation/{strategy}');assert evaluation['evaluation_kind']=='retrospective_synthetic'
            print(strategy, 'selected=',evaluation['selected'],'value captured=',evaluation['fraud_value_captured'])
        print('transactions=',rows['total'],'candidates=',len(get('/dashboard/candidates')))
    print('PASS: dashboard streams, transaction queries, explanations, evaluation and candidate metadata.')

if __name__=='__main__':main()
