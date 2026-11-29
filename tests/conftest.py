import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from fraud_detection.features import FEATURE_COLUMNS, engineer_features
from fraud_detection.predictor import FraudPredictor, probability_to_logit

@pytest.fixture(scope="session")
def raw():
    return pd.DataFrame({"step": [10,12,15,15,15,20], "type": ["TRANSFER","CASH_OUT","TRANSFER","PAYMENT","DEBIT","CASH_IN"], "amount": [200.,300.,500.,2000.,100.,0.], "nameDest": ["C1","C1","C1","C1","M1","M1"]})

@pytest.fixture(scope="session")
def predictor():
    rng = np.random.default_rng(42)
    n = 600
    raw = pd.DataFrame({"step": rng.integers(1, 40, n), "type": rng.choice(["CASH_IN","CASH_OUT","DEBIT","PAYMENT","TRANSFER"], n), "amount": rng.uniform(0, 3000, n), "nameDest": rng.choice(["C1","C2","C3","M1","C4"], n)})
    X = engineer_features(raw)
    y = ((raw.amount > 1400) & raw.type.isin(["TRANSFER","CASH_OUT"])).astype(int)
    pre = ColumnTransformer([("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), ["type"])], remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    tr = pre.fit_transform(X.iloc[:400]); va = pre.transform(X.iloc[400:])
    clf = XGBClassifier(n_estimators=35, max_depth=3, n_jobs=2, random_state=42, early_stopping_rounds=3, eval_metric="logloss")
    clf.fit(tr, y.iloc[:400], eval_set=[(va,y.iloc[400:])], verbose=False)
    model = Pipeline([("preprocessor",pre),("classifier",clf)])
    cal = LogisticRegression().fit(probability_to_logit(model.predict_proba(X.iloc[400:])[:,1], 1e-12), y.iloc[400:])
    return FraudPredictor(dict(model=model, calibrator=cal, feature_columns=list(FEATURE_COLUMNS), logit_epsilon=1e-12, decision_threshold=.16, high_risk_threshold=.93))
