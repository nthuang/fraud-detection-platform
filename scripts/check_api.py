import argparse
import json
from pathlib import Path
import httpx
import pyarrow.parquet as pq
from fraud_detection.features import FEATURE_COLUMNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--rows', type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.rows <= 1000:
        parser.error('--rows must be between 1 and 1000')
    frame = next(pq.ParquetFile(args.root / 'data/processed/test.parquet').iter_batches(batch_size=args.rows, columns=list(FEATURE_COLUMNS))).to_pandas()
    rows = frame.astype(object).where(frame.notna(), None).to_dict('records')
    with httpx.Client(base_url=args.url, timeout=60) as client:
        for route in ['/health', '/ready', '/model/info']:
            response = client.get(route)
            response.raise_for_status()
            print(route, json.dumps(response.json(), indent=2))
        for route, payload in [('/predict', rows[0]), ('/predict/batch', {'transactions': rows}), ('/explain', {'transaction': rows[0], 'top_n': 5})]:
            response = client.post(route, json=payload)
            response.raise_for_status()
            print(route, json.dumps(response.json(), indent=2))


if __name__ == '__main__':
    main()
