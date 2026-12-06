"""Compare like-for-like benchmark runs; never infer unmeasured improvements."""
from __future__ import annotations

import math


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid {name}: {value!r}')
    return float(value)


def _change(before, after):
    return None if before == 0 else 100 * (after - before) / before


def _rows(report):
    rows = {}
    for row in report['results']:
        key = (row['scenario'], row['workers'])
        if key in rows:
            raise ValueError(f'Duplicate scenario: {key}')
        if row.get('errors') or row['failed'] or row['successful'] != row['requests'] or row['requests'] != report['requests_per_scenario']:
            raise ValueError(f'Incomplete or failed workload: {key}')
        rows[key] = row
    if not rows:
        raise ValueError('Empty benchmark')
    return rows


def compare_api(baseline, optimized):
    """Negative latency change is faster; positive throughput change is faster."""
    for name in ('platform', 'python', 'stream', 'model', 'stream_model_version', 'requests_per_scenario', 'workers', 'warmup'):
        if baseline.get(name) is None or baseline[name] != optimized.get(name):
            raise ValueError(f'Benchmark metadata mismatch: {name}')
    before, after = _rows(baseline), _rows(optimized)
    if before.keys() != after.keys():
        raise ValueError('Scenario sets differ')
    result = []
    for key, old in before.items():
        new = after[key]
        if old['batch_size'] != new['batch_size']:
            raise ValueError(f'Batch size mismatch: {key}')
        row = {'scenario': key[0], 'workers': key[1], 'batch_size': old['batch_size']}
        for metric in ('p50_ms', 'p95_ms', 'p99_ms', 'requests_per_second', 'scored_rows_per_second'):
            a, b = old.get(metric), new.get(metric)
            if a is None and b is None and metric == 'scored_rows_per_second' and not old['batch_size']:
                continue
            a, b = _number(a, metric), _number(b, metric)
            row.update({f'{metric}_before': a, f'{metric}_after': b, f'{metric}_change_pct': _change(a, b)})
        result.append(row)
    return result


def compare_queries(baseline, optimized):
    if not baseline or baseline.keys() != optimized.keys():
        raise ValueError('Query sets differ or are empty')
    result = []
    for name, old in baseline.items():
        new = optimized[name]
        a = _number(old['Execution Time'], 'execution time')
        b = _number(new['Execution Time'], 'execution time')
        # Root buffer counters include descendant accesses; do not sum tree nodes.
        ah = _number(old['Plan']['Shared Hit Blocks'], 'shared hits')
        bh = _number(new['Plan']['Shared Hit Blocks'], 'shared hits')
        ar = _number(old['Plan']['Shared Read Blocks'], 'shared reads')
        br = _number(new['Plan']['Shared Read Blocks'], 'shared reads')
        result.append({'query': name, 'execution_ms_before': a, 'execution_ms_after': b,
                       'execution_ms_change_pct': _change(a, b),
                       'shared_blocks_before': ah + ar, 'shared_blocks_after': bh + br,
                       'shared_blocks_change_pct': _change(ah + ar, bh + br)})
    return result
