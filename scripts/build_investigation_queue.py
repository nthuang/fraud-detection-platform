"""Materialize a retrospective queue from a completed replay, without labels."""
import argparse
import json
import os
from pathlib import Path
from fraud_detection.api import load_service
from fraud_detection.config import ProjectPaths
from fraud_detection.investigations import InvestigationRepository, QueuePolicy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stream',default='replay-test-v1')
    parser.add_argument('--strategy',choices=['probability','expected_value','both'],default='both')
    args=parser.parse_args()
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn: parser.error('Set FRAUD_DATABASE_URL first')
    paths=ProjectPaths(Path.cwd()); svc=load_service(paths.root)
    policy=QueuePolicy.from_metadata(json.loads(paths.policy.read_text()))
    repo=InvestigationRepository(dsn)
    for strategy in ('probability','expected_value') if args.strategy=='both' else (args.strategy,):
        print(json.dumps(repo.build(args.stream,strategy,policy,svc.model_version),indent=2,default=str))


if __name__=='__main__': main()
