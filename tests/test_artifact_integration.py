"""Opt-in actual artifact regression: run pytest -m integration from repo root."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from fraud_detection.predictor import FraudPredictor
from fraud_detection.explainer import FraudExplainer
from fraud_detection.config import ProjectPaths

@pytest.mark.integration
def test_frozen_model_regression():
    paths=ProjectPaths(Path(__file__).resolve().parents[1])
    if not all(p.is_file() for p in [paths.model, paths.policy, paths.test_data, paths.evaluation]):
        pytest.skip('Local final artifact or test parquet unavailable')
    predictor=FraudPredictor.load(paths.model,paths.policy)
    df=pd.read_parquet(paths.test_data)
    previous=json.loads(paths.evaluation.read_text())
    scores=predictor.predict(df)
    y=df.isFraud.to_numpy(); p=scores.fraud_probability.to_numpy(); pred=scores.requires_investigation.to_numpy()
    assert len(df)==previous['test_transactions']
    assert y.sum()==previous['test_fraudulent_transactions']
    metrics={'average_precision':average_precision_score(y,p),'roc_auc':roc_auc_score(y,p),'precision':precision_score(y,pred),'recall':recall_score(y,pred),'f1':f1_score(y,pred),'alert_rate':pred.mean(),'fraud_value_captured':df.loc[(y==1)&pred,'amount'].sum()/df.loc[y==1,'amount'].sum()}
    for k,v in metrics.items(): np.testing.assert_allclose(v,previous['test_'+k],rtol=1e-6,atol=1e-6,err_msg=k)
    explanations=FraudExplainer(predictor).explain(df.sample(20,random_state=42))
    json.dumps(explanations,allow_nan=False)
