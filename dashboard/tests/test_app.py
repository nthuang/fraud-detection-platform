"""Render the actual six-page dashboard against deterministic API contracts.

Run independently of backend/ML dependencies:
    python -m unittest discover -s dashboard/tests -v
"""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DASHBOARD))
from client import APIClient, APIError


class DashboardTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        self.calls = []
        self.status = 'open'
        self.revision = 0
        self.empty_drift = False
        self.prediction = dict(fraud_probability=.8, raw_probability=.7,
                               risk_tier='High Risk', requires_investigation=True)
        self.metrics = dict(transactions=100, fraud_count=3, alert_count=5,
            fraud_value_captured=.8, average_precision=.6, roc_auc=.9,
            precision=.4, recall=.67, total_fraud_amount=10000.,
            detected_fraud_amount=8000., review_capacity=2, brier_score=.02,
            calibration_bins=[dict(count=10, mean_probability=.8, observed_fraud_rate=.7)])
        self.tx = dict(transaction_id='tx1', step=100, transaction_type='TRANSFER',
            amount=1000., recipient_id='C1', prediction=self.prediction)
        self.mock = patch.object(APIClient, 'request', self.request)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.addCleanup(st.cache_data.clear)

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, copy.deepcopy(kwargs)))
        if path == '/ready':
            return {'status': 'ready'}
        if path == '/dashboard/streams':
            return [dict(stream_id='replay-demo', completed=True)]
        if path == '/model/info':
            return dict(model_name='Synthetic test model', decision_threshold=.16,
                        high_risk_threshold=.7, feature_columns=['amount'])
        if path == '/dashboard/candidates':
            return []
        if path.endswith('/explanation'):
            return dict(**self.prediction, baseline_raw_log_odds=-1., raw_log_odds=1.,
                remaining_shap_contribution=0., top_contributing_features=[
                    dict(feature='amount', feature_value=1000., shap_value=1.5, direction='increases_risk'),
                    dict(feature='type', feature_value='TRANSFER', shap_value=.5, direction='increases_risk')])
        if path.startswith('/monitoring/'):
            drift = [] if self.empty_drift else [dict(feature='amount', psi=.2, status='Warning')]
            window = dict(start_step=97, end_step=120, metrics=self.metrics, drift=drift)
            return {'summary': dict(aggregate=self.metrics, start_step=97, end_step=120, alert_count=1),
                    'windows': dict(windows=[window, dict(window, start_step=121, end_step=144)], rolling=[window]),
                    'drift': drift, 'alerts': []}[path.rsplit('/', 1)[1]]
        if path.endswith('/transactions'):
            return dict(total=101, transactions=[self.tx])
        if '/transactions/' in path:
            return dict(**self.tx, features={'amount': 1000.})
        if path.endswith('/summary'):
            return dict(totals=dict(eligible=5, selected=2),
                        status_counts=dict(open=int(self.status=='open'),
                                           in_review=int(self.status=='in_review'), closed=0))
        case = dict(**self.tx, window_start=97, priority_rank=1, priority_score=.8,
                    status=self.status, revision=self.revision)
        if path.endswith('/cases'):
            return dict(cases=[case])
        if path.endswith('/events'):
            return [dict(revision=self.revision, new_status=self.status)] if self.revision else []
        if '/cases/' in path:
            if method == 'PATCH':
                payload = kwargs['json']
                assert payload['expected_revision'] == self.revision
                self.status = payload['new_status']
                self.revision += 1
                case.update(status=self.status, revision=self.revision)
            return case
        raise AssertionError(f'Unexpected API request: {method} {path}')

    def app(self, page='Executive Overview'):
        app = AppTest.from_file(str(DASHBOARD/'app.py'), default_timeout=60).run()
        self.assertFalse(app.exception)
        if page != 'Executive Overview':
            app.sidebar.radio[0].set_value(page).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        return app

    def test_all_six_pages_render(self):
        for page in ['Executive Overview', 'Transaction Explorer', 'Investigation Center',
                     'Model Explainability', 'Model Monitoring', 'Model Management']:
            with self.subTest(page=page):
                app = self.app(page)
                self.assertTrue(app.header)
                if page == 'Model Explainability':
                    app.checkbox[0].check().run()
                    self.assertFalse(app.exception)  # Mixed feature values serialize.
                    self.assertTrue(app.dataframe)

    def test_transaction_filters_reset_pagination(self):
        app = self.app('Transaction Explorer')
        app.number_input[0].set_value(3).run()
        app.selectbox[0].set_value('High Risk').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.number_input[0].value, 1)
        calls = [k['params'] for _, p, k in self.calls if p.endswith('/transactions')]
        self.assertEqual(calls[-1]['offset'], 0)
        self.assertEqual(calls[-1]['risk'], 'High Risk')

    def test_case_filters_reset_and_updates_fetch_live_state(self):
        app = self.app('Investigation Center')
        app.number_input[0].set_value(3).run()
        app.selectbox[0].set_value('open').run()
        self.assertEqual(app.number_input[0].value, 1)
        app.text_input[0].set_value('Analyst')
        app.text_area[0].set_value('Review evidence')
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.status, 'in_review')
        self.assertTrue(any('Revision 1' in c.value for c in app.caption))
        patch_index = next(i for i, (m, _, _) in enumerate(self.calls) if m == 'PATCH')
        self.assertTrue(any(p.endswith('/summary') for _, p, _ in self.calls[patch_index+1:]))

    def test_heatmap_preserves_chronological_window_order(self):
        app = self.app('Model Monitoring')
        heatmap = json.loads(app.get('plotly_chart')[1].proto.spec)
        self.assertEqual(heatmap['data'][0]['x'], ['97–120', '121–144'])

    def test_empty_drift_and_unavailable_api_are_explained(self):
        self.empty_drift = True
        app = self.app('Model Monitoring')
        self.assertTrue(any('No drift' in x.value for x in app.info))
        with patch.object(APIClient, 'request', side_effect=APIError('API unavailable')):
            app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.error[0].value, 'API unavailable')


if __name__ == '__main__':
    unittest.main()
