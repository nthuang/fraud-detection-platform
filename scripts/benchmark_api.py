"""Benchmark existing read-only endpoints; no scoring state or cases are changed."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re

import httpx
from fraud_detection.benchmark import Scenario, measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream', default='replay-test-v1')
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    p.add_argument('--requests', type=int, default=30)
    p.add_argument('--workers', type=int, nargs='+', default=[1,4])
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--output', type=Path, default=Path('reports/benchmarks/baseline'))
    a = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', a.stream) or not 1 <= a.requests <= 10000 or not 0 <= a.warmup <= 100 or any(not 1 <= w <= min(a.requests,32) for w in a.workers):
        p.error('Invalid stream or workload')
    # Refuse to overwrite previous benchmark data.
    if a.output.exists() and any(a.output.iterdir()):
        p.error('Output directory is not empty; use a new --output directory')
    results = []
    with httpx.Client(base_url=a.base_url, timeout=65, trust_env=False,
                      limits=httpx.Limits(max_connections=max(a.workers), max_keepalive_connections=max(a.workers))) as c:
        def get(path, **kwargs):
            r = c.get(path, **kwargs); r.raise_for_status(); return r.json()
        get('/ready'); get('/database/ready')
        model = get('/model/info')
        streams = get('/dashboard/streams')
        stream = next((s for s in streams if s['stream_id']==a.stream), None)
        if stream is None:
            p.error('Completed stream not found')
        prefix = f'/dashboard/{a.stream}/transactions'
        # Retrieve stored feature records once, outside measurement. Repeat real rows to fill batches.
        rows = get(prefix, params={'limit':8})['transactions']
        if not rows:
            p.error('No scored transactions')
        features = [get(prefix+'/'+r['transaction_id'])['features'] for r in rows]
        tx = rows[0]['transaction_id']
        inv = f'/investigations/{a.stream}/expected_value'
        mon = f'/monitoring/{a.stream}'
        scenarios = [Scenario('health','GET','/health'), Scenario('predict_one','POST','/predict',features[0],transactions=1),
                     Scenario('explain','POST','/explain',{'transaction':features[0],'top_n':12},transactions=1)]
        for size in (32,128):
            scenarios.append(Scenario(f'predict_batch_{size}','POST','/predict/batch',{'transactions':[features[i%len(features)] for i in range(size)]},transactions=size))
        scenarios += [Scenario('streams','GET','/dashboard/streams'),Scenario('transactions','GET',prefix,params={'limit':50}),
                      Scenario('transactions_high_risk','GET',prefix,params={'risk':'High Risk','limit':50}),
                      Scenario('transaction_detail','GET',prefix+'/'+tx),Scenario('investigation_summary','GET',inv+'/summary'),
                      Scenario('investigation_cases','GET',inv+'/cases',params={'limit':50}),
                      Scenario('monitoring_summary','GET',mon+'/summary'),Scenario('monitoring_windows','GET',mon+'/windows'),
                      Scenario('monitoring_alerts','GET',mon+'/alerts')]
        for w in sorted(set(a.workers)):
            for scenario in scenarios:
                try:
                    r=measure(c,scenario,requests=a.requests,workers=w,warmup=a.warmup)
                except RuntimeError as exc:
                    r=dict(scenario=scenario.name,workers=w,requests=0,successful=0,failed=0,error_rate=None,errors={'warmup':str(exc)},batch_size=scenario.transactions)
                results.append(r)
                print(f"{scenario.name:26} workers={w:2} p50={r.get('p50_ms') or 0:8.2f} ms p95={r.get('p95_ms') or 0:8.2f} ms req/s={r.get('requests_per_second') or 0:8.2f} errors={r['errors']}",flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),python=platform.python_version(),stream=a.stream,model=model,stream_model_version=stream.get('model_version'),requests_per_scenario=a.requests,workers=sorted(set(a.workers)),warmup=a.warmup,results=results)
    (a.output/'api_benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    fields=list(dict.fromkeys(k for r in results for k in r))
    with (a.output/'api_benchmark.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(results)
    print('Saved:',a.output)
    if any(r['errors'] for r in results): raise SystemExit('Benchmark contains errors; inspect the report.')


if __name__=='__main__': main()
