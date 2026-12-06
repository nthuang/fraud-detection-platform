import httpx
import pytest
from fraud_detection.benchmark import Scenario, measure, percentile, request_once


def test_percentile():
    assert percentile([4,1,3,2],.5)==2
    assert percentile([4,1,3,2],.95)==4
    assert percentile([],.99) is None


def test_successful_requests():
    with httpx.Client(base_url='http://test',transport=httpx.MockTransport(lambda r:httpx.Response(200,json={'fraud_probability':.2}))) as c:
        result=measure(c,Scenario('predict','POST','/predict',{},transactions=1),requests=8,workers=2)
    assert result['successful']==8 and result['failed']==0
    assert result['scored_rows_per_second']==result['requests_per_second']
    assert result['p99_ms']>=result['p50_ms']>=0


def test_error_not_counted_as_throughput():
    with httpx.Client(base_url='http://test',transport=httpx.MockTransport(lambda r:httpx.Response(503))) as c:
        result=measure(c,Scenario('health','GET','/health'),requests=3,warmup=0)
    assert result['successful']==0 and result['requests_per_second']==0
    assert result['p95_ms'] is None and result['errors']=={'HTTP 503':3}


def test_warmup_failure():
    with httpx.Client(base_url='http://test',transport=httpx.MockTransport(lambda r:httpx.Response(503))) as c:
        with pytest.raises(RuntimeError,match='warmup failed'):
            measure(c,Scenario('health','GET','/health'))


def test_batch_count_validation():
    with httpx.Client(base_url='http://test',transport=httpx.MockTransport(lambda r:httpx.Response(200,json={'count':1,'predictions':[{}]}))) as c:
        _,error,_=request_once(c,Scenario('batch','POST','/predict/batch',{},transactions=2))
    assert error=='Invalid prediction response'


def test_invalid_workload():
    with pytest.raises(ValueError):measure(None,Scenario('health','GET','/health'),requests=1,workers=2)
