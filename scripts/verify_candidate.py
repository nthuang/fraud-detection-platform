"""Verify a trusted local candidate and optionally log it to MLflow, without retraining."""
import argparse
import json
from pathlib import Path
from fraud_detection.training import sha256, log_mlflow
from fraud_detection.predictor import FraudPredictor

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id', help='Candidate directory name')
    parser.add_argument('--tracking-uri')
    args=parser.parse_args()
    if len(args.run_id)!=32 or any(c not in '0123456789abcdef' for c in args.run_id):
        parser.error('Expected a 32-character hexadecimal candidate ID')
    run=ROOT/'models/candidates'/args.run_id
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['run_id']!=args.run_id or manifest['status']!='candidate' or manifest['promotion_eligible'] or manifest['test_set_read']:
        raise ValueError('Unexpected candidate manifest')
    for name in ('final_fraud_model.joblib','decision_policy.json','training_config.json'):
        if sha256(run/name)!=manifest['artifact_sha256'][name]:
            raise ValueError(f'Artifact checksum mismatch: {name}')
    for name in ('train.parquet','validation.parquet'):
        if sha256(ROOT/'data/processed'/name)!=manifest['data_sha256'][name]:
            raise ValueError(f'Data checksum mismatch: {name}')
    FraudPredictor.load(run/'final_fraud_model.joblib',run/'decision_policy.json')
    print('PASS: candidate artifact integrity, dataset fingerprints and serving contract.')
    if args.tracking_uri:
        print('MLflow run:',log_mlflow(run,args.tracking_uri))

if __name__=='__main__':
    main()
