"""Bounded, read-only HTTP benchmarks for a local fraud platform."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil
from time import perf_counter
from typing import Callable

import httpx


@dataclass(frozen=True)
class Scenario:
    name: str
    method: str
    path: str
    payload: dict | None = None
    params: dict | None = None
    transactions: int = 0


def percentile(values, q):
    """Nearest-rank percentile; no interpolation on tiny samples."""
    if not 0 < q <= 1:
        raise ValueError('Percentile must be in (0, 1]')
    return sorted(values)[ceil(q * len(values)) - 1] if values else None


def request_once(client, scenario):
    start = perf_counter()
    try:
        kwargs = {}
        if scenario.params is not None:
            kwargs['params'] = scenario.params
        if scenario.payload is not None:
            kwargs['json'] = scenario.payload
        response = client.request(scenario.method, scenario.path, **kwargs)
        body = response.json() if response.is_success else None
        valid = response.is_success
        if valid and scenario.transactions:
            if scenario.transactions == 1 and scenario.path != '/predict/batch':
                valid = isinstance(body, dict) and 'fraud_probability' in body
            else:
                valid = isinstance(body, dict) and body.get('count') == scenario.transactions and len(body.get('predictions', [])) == scenario.transactions
        error = None if valid else (f'HTTP {response.status_code}' if not response.is_success else 'Invalid prediction response')
        return (perf_counter() - start) * 1000, error, len(response.content)
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        return (perf_counter() - start) * 1000, type(exc).__name__, 0


def measure(client, scenario, *, requests=30, workers=1, warmup=2, operation: Callable=request_once):
    if not 1 <= requests <= 10000 or not 1 <= workers <= min(requests, 32) or not 0 <= warmup <= 100:
        raise ValueError('Invalid benchmark workload')
    for _ in range(warmup):
        _, error, _ = operation(client, scenario)
        if error:
            raise RuntimeError(f'{scenario.name} warmup failed: {error}')
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda _: operation(client, scenario), range(requests)))
    elapsed = perf_counter() - start
    successful = [latency for latency, error, _ in results if error is None]
    errors = {}
    for _, error, _ in results:
        if error is not None:
            errors[error] = errors.get(error, 0) + 1
    n = len(successful)
    return dict(scenario=scenario.name, workers=workers, requests=requests, successful=n,
                failed=requests-n, error_rate=(requests-n)/requests, errors=errors,
                batch_size=scenario.transactions, elapsed_seconds=elapsed,
                p50_ms=percentile(successful,.50), p95_ms=percentile(successful,.95),
                p99_ms=percentile(successful,.99), mean_ms=sum(successful)/n if n else None,
                requests_per_second=n/elapsed, scored_rows_per_second=n*scenario.transactions/elapsed if scenario.transactions else None,
                mean_response_bytes=sum(size for _, error, size in results if error is None)/n if n else None)
