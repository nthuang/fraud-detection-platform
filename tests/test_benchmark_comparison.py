from copy import deepcopy
import pytest
from fraud_detection.benchmark_comparison import compare_api, compare_queries


@pytest.fixture
def report():
    return dict(platform='WSL', python='3.13.5', stream='replay-test', model={'name':'frozen'}, stream_model_version='v1', requests_per_scenario=30, workers=[1], warmup=2, results=[dict(scenario='predict_one', workers=1, requests=30, successful=30, failed=0, errors={}, batch_size=1, p50_ms=20, p95_ms=40, p99_ms=50, requests_per_second=40, scored_rows_per_second=40)])


def test_improvement(report):
    new = deepcopy(report)
    new['results'][0].update(p95_ms=20, requests_per_second=60)
    row = compare_api(report, new)[0]
    assert row['p95_ms_change_pct'] == -50
    assert row['requests_per_second_change_pct'] == 50


@pytest.mark.parametrize('field,value', [('stream_model_version','v2'), ('warmup',3), ('workers',[4]), ('requests_per_scenario',50)])
def test_reject_incomparable_metadata(report, field, value):
    new = deepcopy(report); new[field] = value
    with pytest.raises(ValueError, match='metadata mismatch'):
        compare_api(report,new)


def test_reject_failed_workload(report):
    new = deepcopy(report); new['results'][0]['failed'] = 1
    with pytest.raises(ValueError, match='failed workload'):
        compare_api(report,new)


def test_reject_different_batch(report):
    new = deepcopy(report); new['results'][0]['batch_size'] = 32
    with pytest.raises(ValueError, match='Batch size mismatch'):
        compare_api(report,new)


def test_query_buffer_comparison():
    def plan(ms,hits,reads):
        return {'count':{'Execution Time':ms,'Plan':{'Shared Hit Blocks':hits,'Shared Read Blocks':reads}}}
    row=compare_queries(plan(10,90,10),plan(2,8,2))[0]
    assert row['execution_ms_change_pct'] == -80
    assert row['shared_blocks_change_pct'] == -90
