"""Run an idempotent monitoring job for a completed replay."""
import argparse,json,os
from pathlib import Path
from collections import Counter
from fraud_detection.monitoring import MonitoringRepository,load_reference


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stream',default='replay-test-v1'); args=p.parse_args()
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: p.error('Set FRAUD_DATABASE_URL')
    ref,sha,version=load_reference(Path.cwd()); row=MonitoringRepository(dsn).run(args.stream,ref,sha,version); r=row['report']
    print(json.dumps(dict(created=row['created'],stream_id=args.stream,reference_sha256=sha,transactions=r['aggregate']['transactions'],fixed_windows=len(r['windows']),rolling_windows=len(r['rolling']),alerts=len(r['alerts']),alert_types=dict(Counter(a['alert_type'] for a in r['alerts'])),capacity_violations=sum(w['metrics']['capacity_exceeded'] for w in r['windows']),excess_alerts=sum(w['metrics']['excess_alerts'] for w in r['windows']),aggregate_drift={d['feature']:d['psi'] for d in r['aggregate_drift']}),indent=2,allow_nan=False))


if __name__=='__main__': main()
