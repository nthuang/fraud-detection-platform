import numpy as np
import pandas as pd
import pytest
from fraud_detection.features import engineer_features, FEATURE_COLUMNS, validate_features

def test_history_and_time(raw):
    x = engineer_features(raw)
    assert tuple(x.columns) == FEATURE_COLUMNS
    assert x.recipient_prior_count.tolist() == [0,1,2,2,0,1]
    assert x.recipient_prior_total.tolist() == [0,200,500,500,0,100]
    assert x.recipient_prior_mean.iloc[2:4].tolist() == [250,250]
    assert x.amount_to_recipient_mean.iloc[2:4].tolist() == [2,8]
    assert x.recipient_hours_since_last.iloc[2:4].tolist() == [3,3]
    assert x.recipient_is_new.tolist() == [1,0,0,0,1,0]
    assert x.recipient_is_merchant.tolist() == [0,0,0,0,1,1]
    assert np.isnan(x.recipient_prior_mean.iloc[0])
    np.testing.assert_allclose(x.hour_sin, np.sin(2*np.pi*((raw.step-1)%24)/24))
    assert str(x.recipient_prior_count.dtype) == 'int64'
    assert str(x.recipient_is_new.dtype) == 'int8'

def test_future_and_same_hour_leakage(raw):
    first = engineer_features(raw)
    changed = raw.copy(); changed.loc[3,'amount'] = 999999.; changed.loc[5,'amount'] = 555555.
    second = engineer_features(changed)
    cols = ['recipient_prior_count','recipient_prior_total','recipient_prior_mean','recipient_hours_since_last']
    pd.testing.assert_frame_equal(first.loc[:4,cols], second.loc[:4,cols])
    pd.testing.assert_frame_equal(first.loc[:4], engineer_features(raw.iloc[:5]).loc[:4], check_categorical=False)

def test_order_and_leakage_columns(raw):
    altered = raw.sample(frac=1, random_state=42).assign(isFraud=1, isFlaggedFraud=1, oldbalanceOrg=123.)
    pd.testing.assert_frame_equal(engineer_features(raw), engineer_features(altered).sort_index())

def test_zero_history_amount(raw):
    d = pd.DataFrame({'step':[1,2], 'type':['PAYMENT','PAYMENT'],'amount':[0.,100.],'nameDest':['C1','C1']})
    x = engineer_features(d)
    assert x.recipient_prior_mean.iloc[1] == 0
    assert np.isnan(x.amount_to_recipient_mean.iloc[1])

@pytest.mark.parametrize('col,value',[('step',0),('step',1.5),('amount',-1),('amount',float('inf')),('type','UNKNOWN'),('nameDest','')])
def test_bad_raw(raw,col,value):
    bad = raw.copy(); bad[col] = bad[col].astype(float) if col == 'step' else bad[col]; bad.loc[0,col]=value
    with pytest.raises(ValueError): engineer_features(bad)

def test_bad_features(raw):
    x=engineer_features(raw)
    with pytest.raises(ValueError): validate_features(x.drop(columns='amount'))
    x.loc[0,'recipient_is_new']=0
    with pytest.raises(ValueError): validate_features(x)

def test_empty(raw):
    assert tuple(engineer_features(raw.iloc[:0]).columns) == FEATURE_COLUMNS

def test_missing_recipient_category(raw):
    bad=raw.copy(); bad['nameDest']=bad.nameDest.astype('category'); bad.loc[0,'nameDest']=None
    with pytest.raises(ValueError): engineer_features(bad)
