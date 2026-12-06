"""Compare two saved benchmark directories without overwriting either run."""
import argparse
import csv
import json
from pathlib import Path
from fraud_detection.benchmark_comparison import compare_api, compare_queries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, default=Path('reports/benchmarks/baseline'))
    p.add_argument('--optimized', type=Path, default=Path('reports/benchmarks/indexed'))
    p.add_argument('--output', type=Path, default=Path('reports/benchmarks/comparison'))
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Output directory is not empty; choose a new --output')
    if args.output.resolve() in (args.baseline.resolve(), args.optimized.resolve()):
        p.error('Use a separate comparison directory')
    def read(directory, file):
        return json.loads((directory / file).read_text())
    try:
        api = compare_api(read(args.baseline, 'api_benchmark.json'), read(args.optimized, 'api_benchmark.json'))
        queries = compare_queries(read(args.baseline, 'query_plans.json'), read(args.optimized, 'query_plans.json'))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('api_comparison', api), ('query_comparison', queries)]:
        (args.output / f'{name}.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
        with (args.output / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    def fmt(value):
        return 'n/a' if value is None else f'{value:+.1f}%'
    for row in queries:
        print(f"{row['query']:22} {row['execution_ms_before']:9.3f} -> {row['execution_ms_after']:9.3f} ms ({fmt(row['execution_ms_change_pct'])})")
    for row in api:
        print(f"{row['scenario']:26} workers={row['workers']} p95 {row['p95_ms_before']:8.2f} -> {row['p95_ms_after']:8.2f} ms ({fmt(row['p95_ms_change_pct'])})")
    print('Negative latency change is faster; positive throughput change is faster.')
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
