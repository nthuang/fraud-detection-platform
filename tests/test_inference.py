import json
import numpy as np
import pandas as pd
import pytest
from fraud_detection.features import engineer_features
from fraud_detection.predictor import FraudPredictor, assign_risk_tier, probability_to_logit
from fraud_detection.explainer import FraudExplainer

def test_threshold_boundaries():
    assert assign_risk_tier([0,.159,.16,.929,.93,1],.16,.93).tolist() == ['Low Risk','Low Risk','Medium Risk','Medium Risk','High Risk','High Risk']

def test_calibration_clipping():
    z=probability_to_logit([0,.5,1],1e-12)
    assert z.shape == (3,1) and np.isfinite(z).all() and z[1,0] == 0
    with pytest.raises(ValueError): probability_to_logit([1.1],1e-12)

def test_prediction_matches_pipeline(predictor,raw):
    X=engineer_features(raw)
    p=predictor.predict(X)
    raw_probs=predictor.model.predict_proba(X)[:,1].astype(float)
    expected=predictor.calibrator.predict_proba(probability_to_logit(raw_probs,predictor.epsilon))[:,1]
    np.testing.assert_allclose(p.raw_probability,raw_probs)
    np.testing.assert_allclose(p.fraud_probability,expected)
    one=predictor.predict_one(X.iloc[0].to_dict())
    assert one['fraud_probability'] == pytest.approx(p.fraud_probability.iloc[0])
    assert one['risk_tier'] == p.risk_tier.iloc[0]
    json.dumps(one,allow_nan=False)
    assert predictor.predict(X.iloc[:0]).empty

def test_explanation(predictor,raw):
    X=engineer_features(raw)
    explainer=FraudExplainer(predictor)
    result=explainer.explain(X,top_n=5)
    assert len(result)==len(X)
    for i,r in enumerate(result):
        assert r['fraud_probability'] == pytest.approx(predictor.predict(X.iloc[[i]]).fraud_probability.iloc[0])
        assert r['raw_log_odds'] == pytest.approx(r['baseline_raw_log_odds'] + sum(f['shap_value'] for f in r['top_contributing_features']) + r['remaining_shap_contribution'],abs=1e-4)
        assert len(r['top_contributing_features']) == 5
    json.dumps(result,allow_nan=False)
    assert explainer.explain(X.iloc[:0]) == []

def test_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError): FraudPredictor.load(tmp_path/'missing.joblib')
    with pytest.raises(ValueError): FraudPredictor({})

def test_json_null_history(predictor,raw):
    x=engineer_features(raw).iloc[0].to_dict()
    x={k: None if pd.isna(v) else v for k,v in x.items()}
    result=predictor.predict_one(x)
    assert 0 <= result['fraud_probability'] <= 1
    json.dumps(result,allow_nan=False)

def test_reload_artifact(predictor,tmp_path,raw):
    import joblib
    artifact=dict(model=predictor.model,calibrator=predictor.calibrator,feature_columns=list(predictor.feature_columns),logit_epsilon=predictor.epsilon,decision_threshold=predictor.decision_threshold,high_risk_threshold=predictor.high_risk_threshold)
    path=tmp_path/'model.joblib'; joblib.dump(artifact,path)
    policy={k:artifact[k] for k in ['feature_columns','logit_epsilon','decision_threshold','high_risk_threshold']}
    policy.update(calibration_method='sigmoid_logit',calibration_coefficient=float(predictor.calibrator.coef_[0][0]),calibration_intercept=float(predictor.calibrator.intercept_[0]))
    p=tmp_path/'policy.json';p.write_text(json.dumps(policy))
    loaded=FraudPredictor.load(path,p)
    pd.testing.assert_frame_equal(predictor.predict(engineer_features(raw)),loaded.predict(engineer_features(raw)))
    policy['decision_threshold']=0.5;p.write_text(json.dumps(policy))
    with pytest.raises(ValueError): FraudPredictor.load(path,p)
