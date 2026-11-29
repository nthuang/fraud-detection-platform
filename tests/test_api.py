import math
import numpy as np
import pytest
from fastapi.testclient import TestClient
from fraud_detection.api import create_app, ModelService, MAX_BATCH_SIZE
from fraud_detection.explainer import FraudExplainer
from fraud_detection.features import engineer_features


@pytest.fixture
def records(raw):
    return engineer_features(raw).astype(object).where(lambda x: x.notna(), None).to_dict('records')


@pytest.fixture
def client(predictor):
    with TestClient(create_app(loader=lambda root: ModelService(predictor, FraudExplainer(predictor), 'test-model'))) as c:
        yield c


def test_health_ready_info(client):
    assert client.get('/health').json() == {'status': 'ok'}
    assert client.get('/ready').json() == {'status': 'ready'}
    info = client.get('/model/info').json()
    assert info['model_name'] == 'test-model'
    assert len(info['feature_columns']) == 12
    assert info['decision_threshold'] == .16
    assert client.get('/docs').status_code == 200


def test_predict_matches_model(client, predictor, records):
    r = client.post('/predict', json=records[0])
    assert r.status_code == 200, r.text
    assert r.json() == predictor.predict_one(records[0])
    assert len(r.headers['X-Request-ID']) == 32


def test_batch_order_and_nulls(client, records):
    r = client.post('/predict/batch', json={'transactions': records})
    assert r.status_code == 200, r.text
    assert r.json()['count'] == len(records)
    assert r.json()['predictions'] == [client.post('/predict', json=x).json() for x in records]


def test_explain(client, records):
    r = client.post('/explain', json={'transaction': records[0], 'top_n': 3})
    assert r.status_code == 200, r.text
    e = r.json()
    assert e['explanation_units'] == 'raw_log_odds'
    assert len(e['top_contributing_features']) == 3
    reconstructed = e['baseline_raw_log_odds'] + sum(f['shap_value'] for f in e['top_contributing_features']) + e['remaining_shap_contribution']
    assert math.isclose(reconstructed, e['raw_log_odds'], abs_tol=1e-4)
    assert e['fraud_probability'] == client.post('/predict', json=records[0]).json()['fraud_probability']


@pytest.mark.parametrize('changes', [{'amount': -1}, {'type': 'INVALID'}, {'recipient_is_new': 2}, {'hour_sin': 2}, {'amount': '100'}, {'recipient_is_new': 0}, {'isFraud': 1}, {'amount': True}])
def test_invalid_input(client, records, changes):
    assert client.post('/predict', json={**records[0], **changes}).status_code == 422


def test_missing_field(client, records):
    row = records[0].copy(); row.pop('recipient_prior_mean')
    assert client.post('/predict', json=row).status_code == 422


def test_batch_limits(client, records):
    assert client.post('/predict/batch', json={'transactions': []}).status_code == 422
    assert client.post('/predict/batch', json={'transactions': [records[0]] * (MAX_BATCH_SIZE + 1)}).status_code == 422


def test_top_n_limit(client, records):
    assert client.post('/explain', json={'transaction': records[0], 'top_n': 13}).status_code == 422


def test_unavailable(records):
    def missing(root):
        raise FileNotFoundError('private filesystem path')
    with TestClient(create_app(loader=missing)) as c:
        assert c.get('/health').status_code == 200
        assert c.get('/ready').status_code == 503
        r = c.post('/predict', json=records[0])
        assert r.status_code == 503
        assert 'private' not in r.text
        assert c.get('/model/info').status_code == 503


def test_startup_loads_once(predictor, records):
    calls = []
    def loader(root):
        calls.append(root)
        return ModelService(predictor, FraudExplainer(predictor), 'test-model')
    with TestClient(create_app(loader=loader)) as c:
        for _ in range(3):
            assert c.post('/predict', json=records[0]).status_code == 200
    assert len(calls) == 1


def test_error_redaction(client, records):
    r = client.post('/predict', json={**records[0], 'amount': 'sensitive_value'})
    assert r.status_code == 422
    assert 'sensitive_value' not in r.text


def test_internal_error_is_redacted(predictor, records, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('sensitive_internal_detail')
    with TestClient(create_app(loader=lambda root: ModelService(predictor, FraudExplainer(predictor), 'test-model'))) as c:
        monkeypatch.setattr(predictor, 'predict', fail)
        r = c.post('/predict', json=records[0])
        assert r.status_code == 500
        assert r.json() == {'detail': 'Internal server error'}
        assert 'X-Request-ID' in r.headers


@pytest.mark.integration
def test_local_model_http_parity():
    from pathlib import Path
    import pandas as pd
    from fraud_detection.config import ProjectPaths
    from fraud_detection.features import FEATURE_COLUMNS
    from fraud_detection.predictor import FraudPredictor
    root = Path(__file__).resolve().parents[1]
    paths = ProjectPaths(root)
    if not all(p.is_file() for p in [paths.model, paths.policy, paths.test_data]):
        pytest.skip('Local model, policy or test parquet unavailable')
    import pyarrow.parquet as pq
    frame = next(pq.ParquetFile(paths.test_data).iter_batches(batch_size=10, columns=list(FEATURE_COLUMNS))).to_pandas()
    rows = frame.astype(object).where(frame.notna(), None).to_dict('records')
    expected = FraudPredictor.load(paths.model, paths.policy).predict(frame)
    with TestClient(create_app(root)) as c:
        assert c.get('/ready').status_code == 200
        r = c.post('/predict/batch', json={'transactions': rows})
        assert r.status_code == 200, r.text
        actual = pd.DataFrame(r.json()['predictions'])
        np.testing.assert_allclose(actual[['raw_probability', 'fraud_probability']], expected[['raw_probability', 'fraud_probability']], rtol=1e-6, atol=1e-8)
        assert actual.risk_tier.tolist() == expected.risk_tier.tolist()
        assert actual.requires_investigation.tolist() == expected.requires_investigation.tolist()
        r = c.post('/explain', json={'transaction': rows[0]})
        assert r.status_code == 200, r.text
        assert math.isclose(r.json()['fraud_probability'], expected.iloc[0].fraud_probability, rel_tol=1e-6, abs_tol=1e-8)
