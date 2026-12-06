"""Train an isolated candidate from the processed train and validation datasets."""
import argparse
import json
from pathlib import Path
from fraud_detection.training import TrainingConfig, train_from_parquet, log_mlflow

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/training.json')
    parser.add_argument('--tracking-uri', help='Optional MLflow tracking URI, e.g. sqlite:///mlflow.db')
    args = parser.parse_args()
    cfg = TrainingConfig(**json.loads(args.config.read_text()))
    run = train_from_parquet(ROOT/'data/processed', ROOT/'models/candidates', cfg)
    print(f'Candidate saved: {run}', flush=True)
    print((run/'manifest.json').read_text(), flush=True)
    if args.tracking_uri:
        print('MLflow run:', log_mlflow(run,args.tracking_uri))

if __name__ == '__main__':
    main()
