"""Evaluate stored queue selections against separate synthetic replay labels."""
import argparse
import json
import os
from fraud_detection.investigations import InvestigationRepository


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',default='replay-test-v1')
    args=p.parse_args()
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: p.error('Set FRAUD_DATABASE_URL first')
    repo=InvestigationRepository(dsn)
    results={s:repo.evaluate(args.stream,s) for s in ('probability','expected_value')}
    print(json.dumps(results,indent=2))
    print('Retrospective synthetic evaluation only; no actual financial savings or deployment-policy selection.')


if __name__=='__main__': main()
