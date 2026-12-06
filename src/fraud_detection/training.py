"""Candidate-only XGBoost training. Never reads test.parquet or replaces serving artifacts."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import importlib.metadata
import json
import math
import os
import tempfile
import time
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .features import FEATURE_COLUMNS, validate_features
from .predictor import FraudPredictor, probability_to_logit

COLUMNS = [*FEATURE_COLUMNS, 'step', 'isFraud']
EPSILON = 1e-12

@dataclass(frozen=True)
class TrainingConfig:
    negative_sample_rate: float = .1
    batch_size: int = 100000
    random_state: int = 42
    n_jobs: int = 2
    n_estimators: int = 75
    learning_rate: float = .05
    max_depth: int = 3
    min_child_weight: float = 10
    subsample: float = .8
    colsample_bytree: float = .8
    reg_alpha: float = .1
    reg_lambda: float = 1.0
    investigation_cost: float = 100.
    preventable_fraction: float = .1
    capacity_rate: float = .01
    high_risk_rate: float = .001

    def __post_init__(self):
        for name in ('batch_size', 'n_jobs', 'n_estimators', 'max_depth', 'random_state'):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == 'random_state' else 1):
                raise ValueError(f'Invalid {name}')
        for name in ('negative_sample_rate','subsample','colsample_bytree','learning_rate','preventable_fraction','capacity_rate','high_risk_rate'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'Invalid {name}')
        for name in ('min_child_weight','reg_alpha','reg_lambda','investigation_cost'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {name}')
        if self.high_risk_rate > self.capacity_rate:
            raise ValueError('High-risk rate cannot exceed capacity')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_period(frame: pd.DataFrame, start: int, end: int, *, both_classes: bool = True):
    if not set(COLUMNS).issubset(frame.columns) or frame.empty:
        raise ValueError('Empty period or missing required columns')
    steps = frame.step
    if not pd.api.types.is_numeric_dtype(steps) or not steps.between(start, end).all() or not (steps % 1 == 0).all():
        raise ValueError(f'Unexpected simulation step outside {start}..{end}')
    if not frame.isFraud.isin([0, 1]).all():
        raise ValueError('Invalid fraud labels')
    if both_classes and frame.isFraud.nunique() != 2:
        raise ValueError('Period needs both classes')


def sampled_training(batches, cfg: TrainingConfig):
    rng = np.random.default_rng(cfg.random_state)
    parts = []
    source_rows = source_fraud = 0
    for frame in batches:
        check_period(frame, 1, 445, both_classes=False)
        source_rows += len(frame)
        source_fraud += int(frame.isFraud.sum())
        keep = (frame.isFraud == 1) | (rng.random(len(frame)) < cfg.negative_sample_rate)
        parts.append(frame.loc[keep, COLUMNS].copy())
    if not parts:
        raise ValueError('No training data')
    result = pd.concat(parts, ignore_index=True)
    check_period(result, 1, 445)
    if int(result.isFraud.sum()) != source_fraud:
        raise AssertionError('Fraud sampling lost positive rows')
    return result, {'source_rows': source_rows, 'source_fraud': source_fraud, 'sample_rows': len(result), 'sample_fraud': source_fraud}


def select_policy(y, p, amounts, cfg: TrainingConfig):
    """Evaluate distinct score boundaries; never split ties or exceed capacity.

    Reject candidates with no representable feasible threshold instead of writing
    an artifact incompatible with the serving probability contract.
    """
    y, p, amounts = np.asarray(y), np.asarray(p, dtype=float), np.asarray(amounts, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or amounts.shape != y.shape or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or not np.isfinite(amounts).all() or (amounts<0).any():
        raise ValueError('Invalid policy inputs')
    order = np.argsort(-p, kind='stable')
    pp, yy, aa = p[order], y[order], amounts[order]
    boundaries = np.flatnonzero(np.r_[pp[:-1] != pp[1:], True])
    thresholds = pp[boundaries]
    counts = boundaries + 1
    captured = np.cumsum(yy * aa)[boundaries]
    # Serving contract accepts thresholds <= 1.0. A no-alert threshold exists only if max(p)<1.
    if pp[0] < 1:
        thresholds = np.r_[np.nextafter(pp[0], 1.0), thresholds]
        counts = np.r_[0, counts]
        captured = np.r_[0., captured]
    rates = counts / len(y)
    cost = counts * cfg.investigation_cost + (float(np.sum(yy*aa)) - captured) * cfg.preventable_fraction
    feasible = np.flatnonzero(rates <= cfg.capacity_rate)
    high = np.flatnonzero(rates <= cfg.high_risk_rate)
    if not len(feasible) or not len(high):
        raise ValueError('No feasible threshold within serving contract; candidate rejected')
    best = feasible[np.argmin(cost[feasible])]
    hi = high[np.argmax(counts[high])]
    medium = float(thresholds[best]); high_threshold = max(medium, float(thresholds[hi]))
    return medium, high_threshold, {'policy_alert_count': int(counts[best]), 'policy_alert_rate': float(rates[best]), 'policy_hypothetical_cost': float(cost[best]), 'policy_high_risk_count': int(np.sum(p >= high_threshold))}


def fit_candidate(train, calibration, policy, cfg: TrainingConfig):
    check_period(train, 1, 445); check_period(calibration, 446, 519); check_period(policy, 520, 594)
    X, y = validate_features(train), train.isFraud.astype(int)
    pre = ColumnTransformer([('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32), ['type']), ('numerical','passthrough',list(FEATURE_COLUMNS[1:]))], verbose_feature_names_out=False).set_output(transform='pandas')
    weights = np.where(y == 1, 1., 1./cfg.negative_sample_rate); weights /= weights.mean()
    model = XGBClassifier(objective='binary:logistic', eval_metric='aucpr', tree_method='hist', **{k:getattr(cfg,k) for k in ('n_estimators','learning_rate','max_depth','min_child_weight','subsample','colsample_bytree','reg_alpha','reg_lambda','random_state','n_jobs')})
    model.fit(pre.fit_transform(X), y, sample_weight=weights)
    pipeline = Pipeline([('preprocessor',pre),('classifier',model)])
    cal_raw = pipeline.predict_proba(validate_features(calibration))[:,1]
    calibrator = LogisticRegression(C=1000, solver='lbfgs', max_iter=1000, random_state=cfg.random_state).fit(probability_to_logit(cal_raw, EPSILON), calibration.isFraud)
    if calibrator.coef_[0,0] <= 0:
        raise ValueError('Nonpositive calibration slope; candidate rejected')
    raw = pipeline.predict_proba(validate_features(policy))[:,1]
    p = calibrator.predict_proba(probability_to_logit(raw, EPSILON))[:,1]
    medium, high, metrics = select_policy(policy.isFraud, p, policy.amount, cfg)
    metrics.update(policy_average_precision=float(average_precision_score(policy.isFraud,p)), policy_roc_auc=float(roc_auc_score(policy.isFraud,p)), policy_brier=float(brier_score_loss(policy.isFraud,p)), policy_log_loss=float(log_loss(policy.isFraud,p)))
    artifact = dict(model=pipeline, calibrator=calibrator, feature_columns=list(FEATURE_COLUMNS), logit_epsilon=EPSILON, decision_threshold=medium, high_risk_threshold=high)
    decision = dict(model_name='XGBoost candidate', model_type='XGBoost', calibration_method='sigmoid_logit', calibration_coefficient=float(calibrator.coef_[0,0]), calibration_intercept=float(calibrator.intercept_[0]), logit_epsilon=EPSILON, calibration_end_step=519, policy_start_step=520, policy_end_step=594, decision_threshold=medium, high_risk_threshold=high, threshold_selection_method='capacity_constrained_cost_minimization', investigation_cost=cfg.investigation_cost, preventable_fraud_fraction=cfg.preventable_fraction, maximum_policy_alert_rate=cfg.capacity_rate, high_risk_alert_rate=cfg.high_risk_rate, cost_assumptions='hypothetical', policy_frozen_before_test=True, feature_columns=list(FEATURE_COLUMNS), random_state=cfg.random_state)
    FraudPredictor(artifact).predict(validate_features(policy.iloc[:2]))
    return artifact, decision, metrics


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def train_from_parquet(data_dir: Path, registry: Path, cfg: TrainingConfig):
    import pyarrow.parquet as pq
    started = time.perf_counter()
    train_path, val_path = data_dir/'train.parquet', data_dir/'validation.parquet'
    if train_path.resolve() == val_path.resolve():
        raise ValueError('Training and validation files must be distinct')
    hashes = {p.name: sha256(p) for p in (train_path,val_path)}
    train, counts = sampled_training((b.to_pandas() for b in pq.ParquetFile(train_path).iter_batches(batch_size=cfg.batch_size, columns=COLUMNS)), cfg)
    val = pd.read_parquet(val_path, columns=COLUMNS)
    check_period(val,446,594)
    cal, policy = val.loc[val.step<=519], val.loc[val.step>=520]
    artifact, decision, metrics = fit_candidate(train,cal,policy,cfg)
    if any(sha256(p)!=hashes[p.name] for p in (train_path,val_path)):
        raise RuntimeError('Source data changed during training')
    registry.mkdir(parents=True,exist_ok=True)
    run_id = uuid4().hex
    # Publish complete run atomically; never update the deployed model path.
    with tempfile.TemporaryDirectory(dir=registry,prefix='.pending-') as temp:
        out = Path(temp)/run_id; out.mkdir()
        joblib.dump(artifact,out/'final_fraud_model.joblib')
        write_json(out/'decision_policy.json', decision)
        write_json(out/'training_config.json',asdict(cfg))
        FraudPredictor.load(out/'final_fraud_model.joblib',out/'decision_policy.json').predict(policy.iloc[:2])
        manifest = dict(run_id=run_id,status='candidate',promotion_eligible=False,promotion_reason='Independent future labeled evaluation and fresh monitoring reference required',test_set_read=False,recipe='fixed_rounds_from_prior_research',data_sha256=hashes,training_counts=counts,calibration_rows=len(cal),policy_rows=len(policy),metrics=metrics,elapsed_seconds=time.perf_counter()-started,versions={name:importlib.metadata.version(name) for name in ('numpy','pandas','scikit-learn','xgboost','joblib','pyarrow')},artifact_sha256={p.name:sha256(p) for p in out.iterdir()})
        write_json(out/'manifest.json',manifest)
        os.rename(out,registry/run_id)
    return registry/run_id


def log_mlflow(run_dir: Path, tracking_uri: str):
    """Optional experiment tracking; candidate files remain authoritative."""
    import mlflow
    manifest = json.loads((run_dir/'manifest.json').read_text())
    config = json.loads((run_dir/'training_config.json').read_text())
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment('paysim-fraud-candidates')
    with mlflow.start_run(run_name=manifest['run_id']) as run:
        mlflow.log_params(config)
        mlflow.log_metrics(manifest['metrics'])
        mlflow.set_tags({'candidate_id':manifest['run_id'],'promotion_eligible':'false','test_set_read':'false'})
        mlflow.log_artifacts(str(run_dir),artifact_path='candidate')
        return run.info.run_id
