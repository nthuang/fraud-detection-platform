"""Read-only HTTP smoke test; does not change analyst case state."""
import argparse
import json
import math
import httpx


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',default='replay-test-v1')
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    args=p.parse_args()
    with httpx.Client(base_url=args.base_url,timeout=30) as client:
        for strategy in ('probability','expected_value'):
            prefix=f'/investigations/{args.stream}/{strategy}'
            def get(path):
                r=client.get(prefix+path); r.raise_for_status(); return r.json()
            summary=get('/summary')
            assert all(w['selected']<=min(w['capacity'],w['eligible']) for w in summary['windows'])
            assert sum(summary['status_counts'].values())==summary['totals']['selected']
            page=get('/cases?limit=1')
            if summary['totals']['selected']:
                assert page['count']==1
                tx=page['cases'][0]['transaction_id']
                detail=get(f'/cases/{tx}')
                assert detail['prediction']['requires_investigation']
                e=get(f'/cases/{tx}/explanation')
                margin=e['baseline_raw_log_odds']+sum(x['shap_value'] for x in e['top_contributing_features'])+e['remaining_shap_contribution']
                assert math.isclose(margin,e['raw_log_odds'],abs_tol=1e-4)
                assert math.isclose(e['fraud_probability'],detail['prediction']['fraud_probability'],rel_tol=1e-6,abs_tol=1e-8)
                get(f'/cases/{tx}/events')
            print(strategy,json.dumps(summary['totals']),json.dumps(summary['status_counts']))
    print('PASS: queue capacity, persisted cases, stored prediction and explanation parity.')


if __name__=='__main__': main()
