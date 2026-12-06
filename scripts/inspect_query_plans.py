"""Inspect actual SELECT execution plans; no schema or data changes."""
import argparse
import json
import os
from pathlib import Path
import psycopg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',default='replay-test-v1')
    p.add_argument('--output',type=Path,default=Path('reports/benchmarks/baseline/query_plans.json'))
    a=p.parse_args(); dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: p.error('Set FRAUD_DATABASE_URL')
    if a.output.exists(): p.error('Output exists; choose a different path')
    table='fraud_platform.transactions'
    queries={
        'transaction_count':(f'SELECT count(*) FROM {table} WHERE stream_id=%s',(a.stream,)),
        'transaction_page':(f'SELECT transaction_id,step,transaction_type,amount,recipient_id,prediction FROM {table} WHERE stream_id=%s ORDER BY step,transaction_id LIMIT 50',(a.stream,)),
        'high_risk_count':(f"SELECT count(*) FROM {table} WHERE stream_id=%s AND prediction->>'risk_tier'=%s",(a.stream,'High Risk')),
        'high_risk_page':(f"SELECT transaction_id,step,transaction_type,amount,recipient_id,prediction FROM {table} WHERE stream_id=%s AND prediction->>'risk_tier'=%s ORDER BY step,transaction_id LIMIT 50",(a.stream,'High Risk')),
    }
    result={}
    with psycopg.connect(dsn,connect_timeout=5,options='-c statement_timeout=30000') as conn:
        conn.execute('SET TRANSACTION READ ONLY')
        for name,(query,params) in queries.items():
            plan=conn.execute('EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) '+query,params).fetchone()[0][0]
            result[name]=plan
            print(name,'execution_ms=',plan.get('Execution Time'))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Saved:',a.output)


if __name__=='__main__': main()
