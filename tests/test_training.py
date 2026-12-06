from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from fraud_detection.features import engineer_features
from fraud_detection.training import TrainingConfig, check_period, sampled_training, select_policy, fit_candidate
from fraud_detection.predictor import FraudPredictor


def sample(start, n=200):
    y = np.arange(n)%2
    raw = pd.DataFrame({'step':np.full(n,start), 'type':np.where(y,'TRANSFER','PAYMENT'), 'amount':np.where(y,50000.,10.)+np.arange(n), 'nameDest':['C'+str(i) for i in range(n)]})
    return engineer_features(raw).assign(step=start,isFraud=y)


def test_sampling_preserves_all_fraud_and_determinism():
    df=sample(10)
    a, info=sampled_training([df],TrainingConfig())
    b,_=sampled_training([df.iloc[:100],df.iloc[100:]],TrainingConfig())
    pd.testing.assert_frame_equal(a,b)
    assert info['sample_fraud']==100 and info['sample_rows']<200


def test_reject_test_steps():
    with pytest.raises(ValueError,match='step'):
        check_period(sample(595),446,594)


def test_reject_bad_labels():
    df=sample(10); df.loc[0,'isFraud']=2
    with pytest.raises(ValueError,match='labels'):
        check_period(df,1,445)


def test_config_validation():
    with pytest.raises(ValueError): TrainingConfig(negative_sample_rate=0)
    with pytest.raises(ValueError): TrainingConfig(high_risk_rate=.2)


def test_policy_ties_and_capacity():
    cfg=TrainingConfig(capacity_rate=.25,high_risk_rate=.125)
    y=[1,1,1,0,0,0,0,0]; p=np.array([.9,.8,.8,.7,.6,.5,.4,.3])
    medium,high,m=select_policy(y,p,[100000]*8,cfg)
    assert m['policy_alert_count']==1
    assert (p>=medium).sum()==1 and (p>=high).sum()==1


def test_no_alert_when_unprofitable():
    medium,high,m=select_policy([1,0],[.8,.2],[1,1],TrainingConfig(capacity_rate=.5,high_risk_rate=.5))
    assert m['policy_alert_count']==0 and medium>.8 and high>=medium


def test_saturated_score_rejects_infeasible_policy():
    with pytest.raises(ValueError,match='No feasible'):
        select_policy([1,0],[1.,.2],[1000,2],TrainingConfig())


def test_candidate_fit_and_serving_contract():
    cfg=TrainingConfig(n_estimators=8,min_child_weight=1,capacity_rate=.5,high_risk_rate=.25,negative_sample_rate=1)
    art,policy,metrics=fit_candidate(sample(10),sample(450),sample(530),cfg)
    pred=FraudPredictor(art).predict(sample(530))
    assert pred.fraud_probability.between(0,1).all()
    assert pred.requires_investigation.mean()<=cfg.capacity_rate
    assert policy['policy_frozen_before_test'] and metrics['policy_average_precision']>.9


def test_calibration_policy_temporal_separation():
    with pytest.raises(ValueError,match='step'):
        fit_candidate(sample(10),sample(530),sample(530),TrainingConfig())


@pytest.mark.integration
def test_parquet_candidate_roundtrip(tmp_path):
    pytest.importorskip('pyarrow')
    from fraud_detection.training import train_from_parquet,sha256
    import json
    data=tmp_path/'data'; data.mkdir()
    sample(10).to_parquet(data/'train.parquet')
    pd.concat([sample(450),sample(530)]).to_parquet(data/'validation.parquet')
    # No test parquet is provided. Training must not need one.
    run=train_from_parquet(data,tmp_path/'candidates',TrainingConfig(n_estimators=8,min_child_weight=1,negative_sample_rate=1,capacity_rate=.5,high_risk_rate=.25))
    m=json.loads((run/'manifest.json').read_text())
    assert not m['test_set_read'] and not m['promotion_eligible']
    for name,digest in m['artifact_sha256'].items(): assert sha256(run/name)==digest
    FraudPredictor.load(run/'final_fraud_model.joblib',run/'decision_policy.json')
