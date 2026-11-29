import argparse
import json
from pathlib import Path
import pandas as pd
from fraud_detection.config import ProjectPaths
from fraud_detection.predictor import FraudPredictor
from fraud_detection.explainer import FraudExplainer

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--rows', type=int, default=5)
    args=parser.parse_args()
    if not 1 <= args.rows <= 1000:
        parser.error('--rows must be between 1 and 1000')
    paths=ProjectPaths(args.root.resolve())
    predictor=FraudPredictor.load(paths.model,paths.policy)
    import pyarrow.parquet as pq
    batch=next(pq.ParquetFile(paths.test_data).iter_batches(batch_size=args.rows,columns=list(predictor.feature_columns)))
    result=FraudExplainer(predictor).explain(batch.to_pandas())
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__': main()
