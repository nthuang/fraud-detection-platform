"""Deterministic, entirely artificial demo data; never a PaySim research result."""
from __future__ import annotations
import json
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from importlib.metadata import version
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from .features import FEATURE_COLUMNS, engineer_features
from .monitoring import MONITORS, digest, psi_counts, validate_reference
from .predictor import FraudPredictor, probability_to_logit

STREAM = 'replay-synthetic-demo-v1'
TRAIN_END, CAL_END, REFERENCE_END, TEST_END = 48, 72, 96, 168
ROWS_PER_HOUR = 80
MODEL_NAME = 'Synthetic demo XGBoost (not PaySim research model)'
FILES = ('models/final_fraud_model.joblib', 'models/decision_policy.json',
         'models/monitoring_reference.json', 'data/raw/paysim.parquet')


def generate_transactions(seed=42):
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(1, TEST_END+1), ROWS_PER_HOUR)
    n = len(steps)
    kinds = rng.choice(['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER'], n,
                       p=[.17, .32, .06, .29, .16])
    amount = rng.lognormal(7.8, 1.25, n)
    # Deliberately introduce distribution shift after the frozen reference.
    amount *= np.where(steps > 120, 1.65, 1.)
    recipients = rng.integers(0, 500, n)
    dest = np.where(kinds == 'PAYMENT', 'M', 'C')
    dest = [f'{prefix}DEMO{number:04d}' for prefix, number in zip(dest, recipients)]
    eligible = np.isin(kinds, ['TRANSFER', 'CASH_OUT'])
    logit = -5.1 + 1.6*eligible + 1.35*np.log1p(amount/2200) + .4*(steps > 120)
    p = 1/(1+np.exp(-logit))
    labels = (rng.random(n) < p).astype('int8')
    return pd.DataFrame(dict(step=steps, type=kinds, amount=amount.round(2), nameDest=dest, isFraud=labels))


def train_demo(raw):
    raw = raw.loc[raw.step <= REFERENCE_END].copy()
    X = engineer_features(raw)
    train = raw.step <= TRAIN_END
    cal = raw.step.between(TRAIN_END+1, CAL_END)
    ref = raw.step.between(CAL_END+1, REFERENCE_END)
    pre = ColumnTransformer([('type', OneHotEncoder(handle_unknown='ignore', sparse_output=False,
        dtype=np.float32), ['type'])], remainder='passthrough', verbose_feature_names_out=False).set_output(transform='pandas')
    clf = XGBClassifier(n_estimators=35, max_depth=3, learning_rate=.12, n_jobs=2,
                        random_state=42, eval_metric='logloss', tree_method='hist')
    model = Pipeline([('preprocessor', pre), ('classifier', clf)])
    model.fit(X.loc[train], raw.loc[train, 'isFraud'])
    epsilon = 1e-12
    calibration = LogisticRegression().fit(probability_to_logit(model.predict_proba(X.loc[cal])[:, 1], epsilon), raw.loc[cal, 'isFraud'])
    ref_p = calibration.predict_proba(probability_to_logit(model.predict_proba(X.loc[ref])[:, 1], epsilon))[:, 1]
    decision, high = map(float, np.quantile(ref_p, [.85, .97]))
    artifact = dict(model=model, calibrator=calibration, feature_columns=list(FEATURE_COLUMNS),
                    logit_epsilon=epsilon, decision_threshold=decision, high_risk_threshold=high)
    policy = dict(model_name=MODEL_NAME, feature_columns=list(FEATURE_COLUMNS), logit_epsilon=epsilon,
                  decision_threshold=decision, high_risk_threshold=high, calibration_method='sigmoid_logit',
                  calibration_coefficient=float(calibration.coef_[0, 0]), calibration_intercept=float(calibration.intercept_[0]),
                  policy_frozen_before_test=True, maximum_policy_alert_rate=.10, high_risk_alert_rate=.03,
                  preventable_fraud_fraction=.1, investigation_cost=100., dataset_kind='generated_synthetic_demo',
                  train_end_step=TRAIN_END, calibration_end_step=CAL_END, policy_end_step=REFERENCE_END,
                  decision_threshold_method='reference_probability_quantiles', financial_assumptions='hypothetical demo only')
    pred = FraudPredictor(artifact).predict(X.loc[ref])
    return artifact, policy, pd.concat([X.loc[ref], pred], axis=1)


def profile(series, categorical=False):
    if categorical:
        cats = sorted(series.dropna().astype(str).unique().tolist())
        spec = dict(kind='categorical', categories=cats, labels=[*cats, 'OTHER', 'MISSING'])
    else:
        values = pd.to_numeric(series, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
        values = values[np.isfinite(values)]
        if not len(values):
            spec = dict(kind='all_missing', labels=['FINITE_UNSEEN','MISSING'])
        else:
            lo, hi = float(values.min()), float(values.max())
            edges = [float(e) for e in np.unique(np.quantile(values, [.2,.4,.6,.8])) if lo < e < hi]
            spec = dict(kind='numeric', min=lo, max=hi, edges=edges,
                        labels=['BELOW_MIN', *[f'bin_{i}' for i in range(len(edges)+1)], 'ABOVE_MAX', 'MISSING'])
    counts = psi_counts(series, spec).tolist()
    return dict(**spec, reference_counts=counts, reference_missing_rate=counts[-1]/len(series))


def reference(frame, policy):
    ref = dict(schema_version=1, feature_columns=list(FEATURE_COLUMNS),
        reference_period=dict(start_step=CAL_END+1,end_step=REFERENCE_END,transactions=len(frame)),
        reference_profiles={c:profile(frame[c], c=='type') for c in MONITORS},
        window_hours=24, rolling_stride_hours=6, minimum_window_rows=100, minimum_window_fraud=5,
        psi_warning=.1, psi_critical=.25, psi_pseudocount=.5, missing_rate_warning=.05,
        calibration_bin_edges=np.linspace(0,1,11).tolist(), decision_threshold=policy['decision_threshold'],
        high_risk_threshold=policy['high_risk_threshold'], maximum_alert_rate=policy['maximum_policy_alert_rate'],
        high_risk_alert_rate=policy['high_risk_alert_rate'])
    validate_reference(ref)
    return ref


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def verify_bundle(root):
    manifest = json.loads((root/'demo_manifest.json').read_text())
    if manifest.get('kind') != 'generated_synthetic_demo' or manifest.get('schema_version') != 1 or set(manifest.get('files',{})) != set(FILES):
        raise ValueError('Not a compatible demo bundle; refusing to overwrite')
    for name, expected in manifest['files'].items():
        if digest(root/name) != expected:
            raise ValueError(f'Demo artifact digest mismatch: {name}; refusing to overwrite')
    return manifest


def prepare_bundle(parent: Path):
    """Publish a complete bundle atomically; existing bundles are verified, not overwritten."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    root = parent/'bundle'
    if root.exists():
        verify_bundle(root)
        return root
    with tempfile.TemporaryDirectory(prefix='.demo-stage-', dir=parent) as temp:
        stage = Path(temp)/'bundle'
        (stage/'models').mkdir(parents=True)
        (stage/'data/raw').mkdir(parents=True)
        raw = generate_transactions()
        artifact, policy, frame = train_demo(raw)
        joblib.dump(artifact, stage/FILES[0])
        write_json(stage/FILES[1],policy)
        ref = reference(frame,policy)
        ref.update(model_sha256=digest(stage/FILES[0]), decision_policy_sha256=digest(stage/FILES[1]))
        write_json(stage/FILES[2],ref)
        raw.to_parquet(stage/FILES[3],index=False)
        write_json(stage/'demo_manifest.json',dict(kind='generated_synthetic_demo',schema_version=1,
            seed=42, transactions=len(raw), stream=STREAM, versions={p:version(p) for p in ('numpy','pandas','scikit-learn','xgboost','joblib','pyarrow')}, files={name:digest(stage/name) for name in FILES}))
        verify_bundle(stage)
        # No host data is mounted. The serving process needs read/traverse access.
        for path in [stage,*stage.rglob('*')]:
            path.chmod(0o755 if path.is_dir() else 0o644)
        stage.rename(root)
    return root


def seed_bundle(root, dsn, stream=STREAM):
    """Replay and materialize snapshots using the same repositories as research."""
    from .api import load_service
    from .replay import ReplayRepository, ReplaySpec, fingerprint, run_replay
    from .investigations import InvestigationRepository, QueuePolicy
    from .monitoring import MonitoringRepository, load_reference
    if not stream.startswith('replay-synthetic-demo-'):
        raise ValueError('Expected an isolated synthetic-demo stream ID')
    verify_bundle(root)
    service = load_service(root)
    source = root/'data/raw/paysim.parquet'
    spec = ReplaySpec(stream,fingerprint(source),service.model_version,REFERENCE_END+1,TEST_END)
    checkpoint = run_replay(ReplayRepository(dsn),spec,source,service.predictor.predict,batch_size=2000)
    if not checkpoint['completed'] or checkpoint['scored_rows'] != (TEST_END-REFERENCE_END)*ROWS_PER_HOUR:
        raise ValueError('Incomplete synthetic replay')
    policy = QueuePolicy.from_metadata(json.loads((root/'models/decision_policy.json').read_text()))
    repository = InvestigationRepository(dsn)
    for strategy in ('probability','expected_value'):
        repository.build(stream,strategy,policy,service.model_version)
    ref,sha,model_version = load_reference(root)
    report = MonitoringRepository(dsn).run(stream,ref,sha,model_version)['report']
    return checkpoint, report
