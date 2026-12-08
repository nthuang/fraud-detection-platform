"""Frozen-reference monitoring of completed, labelled PaySim replay streams."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from .features import FEATURE_COLUMNS
from .stateful import Conflict
from .investigations import NotFound, InvestigationRepository

MONITORS = [*FEATURE_COLUMNS, 'raw_probability', 'fraud_probability']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load_reference(root):
    models = Path(root)/'models'
    raw = (models/'monitoring_reference.json').read_bytes()
    ref = json.loads(raw)
    validate_reference(ref)
    if digest(models/'final_fraud_model.joblib') != ref['model_sha256'] or digest(models/'decision_policy.json') != ref['decision_policy_sha256']:
        raise ValueError('Reference profile does not match model and decision policy')
    h = hashlib.sha256()
    for name in ('final_fraud_model.joblib','decision_policy.json'):
        with (models/name).open('rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''):
                h.update(block)
    return ref, hashlib.sha256(raw).hexdigest(), h.hexdigest()


def validate_reference(ref):
    if ref['schema_version'] != 1 or list(ref['feature_columns']) != list(FEATURE_COLUMNS):
        raise ValueError('Unsupported monitoring reference schema')
    # Reject malformed configuration before range(), PSI or JSON serialization.
    integer_limits = ('window_hours', 'rolling_stride_hours',
                      'minimum_window_rows', 'minimum_window_fraud')
    period = ref['reference_period']
    if any(type(ref[k]) is not int or ref[k] < 1 for k in integer_limits):
        raise ValueError('Monitoring window and support limits must be positive integers')
    if any(type(period[k]) is not int for k in ('start_step', 'end_step', 'transactions')) or not (
        1 <= period['start_step'] <= period['end_step'] <= 32767 and period['transactions'] > 0
    ):
        raise ValueError('Invalid reference period')
    numeric_limits = ('decision_threshold', 'high_risk_threshold', 'maximum_alert_rate',
                      'high_risk_alert_rate', 'psi_warning', 'psi_critical',
                      'psi_pseudocount', 'missing_rate_warning')
    if any(isinstance(ref[k], bool) or not isinstance(ref[k], (int, float))
           or not math.isfinite(ref[k]) for k in numeric_limits):
        raise ValueError('Monitoring limits must be finite numbers')
    if set(ref['reference_profiles']) != set(MONITORS) or ref['window_hours'] < 1 or ref['rolling_stride_hours'] < 1:
        raise ValueError('Invalid monitoring reference')
    if not 0 <= ref['decision_threshold'] <= ref['high_risk_threshold'] <= 1 or not 0 < ref['maximum_alert_rate'] <= 1 or not 0 <= ref['high_risk_alert_rate'] <= 1:
        raise ValueError('Invalid thresholds')
    if not 0 < ref['psi_warning'] <= ref['psi_critical'] or ref['psi_pseudocount'] <= 0 or ref['minimum_window_rows'] < 1 or ref['minimum_window_fraud'] < 1 or not 0 <= ref['missing_rate_warning'] <= 1:
        raise ValueError('Invalid monitoring limits')
    edges = ref['calibration_bin_edges']
    if len(edges)<2 or any(isinstance(e, bool) or not isinstance(e, (int, float)) or not math.isfinite(e) for e in edges) or edges[0]!=0 or edges[-1]!=1 or any(a>=b for a,b in zip(edges,edges[1:])):
        raise ValueError('Invalid calibration bins')
    n=ref['reference_period']['transactions']
    if n<=0: raise ValueError('Empty reference')
    for s in ref['reference_profiles'].values():
        k=s['kind']; counts=s['reference_counts']; labels=s['labels']
        if k=='numeric':
            edges=s['edges']; size=len(edges)+4
            if not all(math.isfinite(v) for v in [s['min'],s['max'],*edges]) or s['min']>s['max'] or any(not s['min']<e<s['max'] for e in edges) or any(a>=b for a,b in zip(edges,edges[1:])): raise ValueError('Invalid numeric bins')
        elif k=='categorical':
            size=len(s['categories'])+2
            if len(set(s['categories']))!=len(s['categories']): raise ValueError('Duplicate categories')
        elif k=='all_missing': size=2
        else: raise ValueError('Unknown profile kind')
        if len(counts)!=size or len(labels)!=size or any(type(c) is not int or c<0 for c in counts) or sum(counts)!=n or not math.isclose(counts[-1]/n,s['reference_missing_rate'],abs_tol=1e-12):
            raise ValueError('Invalid reference counts')


def psi_counts(series, spec):
    size=len(spec['labels'])
    if spec['kind']=='categorical':
        lookup={v:i for i,v in enumerate(spec['categories'])}
        indices=np.array([lookup.get(v,size-2) for v in series.astype(str)],dtype=int)
        indices[series.isna().to_numpy()]=size-1
    else:
        x=pd.to_numeric(series,errors='coerce').to_numpy(dtype=float,na_value=np.nan)
        finite=np.isfinite(x)
        if spec['kind']=='all_missing': indices=np.where(finite,0,1)
        else:
            indices=np.searchsorted(spec['edges'],x,side='right')+1
            indices[x<spec['min']]=0; indices[x>spec['max']]=size-2; indices[~finite]=size-1
    return np.bincount(indices,minlength=size)


def psi(reference_counts,current_counts,pseudocount):
    if not sum(reference_counts) or not sum(current_counts): return None
    p=np.asarray(reference_counts,dtype=float)+pseudocount
    q=np.asarray(current_counts,dtype=float)+pseudocount
    p/=p.sum(); q/=q.sum()
    return float(np.sum((q-p)*np.log(q/p)))


def compare(df,ref):
    n=len(df); rows=[]
    for col in MONITORS:
        spec=ref['reference_profiles'][col]
        counts=psi_counts(df[col],spec)
        value=psi(spec['reference_counts'],counts,ref['psi_pseudocount'])
        enough=n>=ref['minimum_window_rows'] and value is not None
        status=('Critical' if value>=ref['psi_critical'] else 'Warning' if value>=ref['psi_warning'] else 'Stable') if enough else 'Insufficient data'
        missing=float(counts[-1]/n) if n else None
        delta=missing-spec['reference_missing_rate'] if n else None
        rows.append(dict(feature=col,transactions=n,psi=value,status=status,reference_missing_rate=spec['reference_missing_rate'],missing_rate=missing,missing_rate_change=delta,missingness_warning=bool(enough and abs(delta)>=ref['missing_rate_warning']),counts=counts.tolist()))
    return rows


def metrics(df,ref):
    n=len(df); p=df.fraud_probability.to_numpy(float); raw=df.raw_probability.to_numpy(float); y=df.is_fraud.to_numpy(int); a=df.amount.to_numpy(float)
    pred=p>=ref['decision_threshold']; high=p>=ref['high_risk_threshold']; fraud=y==1
    tp=int((pred&fraud).sum()); fp=int((pred&~fraud).sum()); fn=int((~pred&fraud).sum()); tn=int((~pred&~fraud).sum()); alerts=tp+fp; f=tp+fn
    div=lambda x,z: float(x/z) if z else None
    bins=[]; edges=ref['calibration_bin_edges']; ids=np.searchsorted(edges[1:-1],p,side='right')
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        mask=ids==i; count=int(mask.sum()); bins.append(dict(bin=i,lower=lo,upper=hi,count=count,mean_probability=float(p[mask].mean()) if count else None,observed_fraud_rate=float(y[mask].mean()) if count else None))
    cap=math.floor(ref['maximum_alert_rate']*n+1e-9); both=0<f<n; high_rate=div(high.sum(),n)
    return dict(transactions=n,fraud_count=f,fraud_rate=div(f,n),mean_probability=float(p.mean()) if n else None,mean_raw_probability=float(raw.mean()) if n else None,calibration_gap=float(p.mean()-y.mean()) if n else None,
                average_precision=float(average_precision_score(y,p)) if both else None,roc_auc=float(roc_auc_score(y,p)) if both else None,precision=div(tp,alerts),recall=div(tp,f),f1=div(2*tp,2*tp+fp+fn),
                brier_score=float(brier_score_loss(y,p)) if n else None,raw_brier_score=float(brier_score_loss(y,raw)) if n else None,log_loss=float(log_loss(y,p,labels=[0,1])) if n else None,raw_log_loss=float(log_loss(y,raw,labels=[0,1])) if n else None,
                ece=div(sum(b['count']*abs(b['mean_probability']-b['observed_fraud_rate']) for b in bins if b['count']),n),calibration_bins=bins,
                alert_count=alerts,alert_rate=div(alerts,n),high_risk_rate=high_rate,review_capacity=cap,capacity_exceeded=alerts>cap,excess_alerts=max(0,alerts-cap),high_risk_target_exceeded=bool(n and high_rate>ref['high_risk_alert_rate']),true_positives=tp,false_positives=fp,false_negatives=fn,true_negatives=tn,total_fraud_amount=float(a[fraud].sum()),detected_fraud_amount=float(a[fraud&pred].sum()),fraud_value_captured=div(a[fraud&pred].sum(),a[fraud].sum()),low_support=bool(n<ref['minimum_window_rows'] or f<ref['minimum_window_fraud']))


def build_report(df,ref,start,end):
    validate_reference(ref)
    if not ref['reference_period']['end_step']<start<=end or not len(df) or not df.step.between(start,end).all(): raise ValueError('Require nonempty period strictly after reference')
    if not df.is_fraud.isin([0,1]).all() or not np.isfinite(df[['amount','raw_probability','fraud_probability']]).all().all() or not df.raw_probability.between(0,1).all() or not df.fraud_probability.between(0,1).all() or (df.amount<0).any(): raise ValueError('Invalid outcomes or scores')
    if 'requires_investigation' in df and not np.array_equal(df.requires_investigation,df.fraud_probability>=ref['decision_threshold']): raise ValueError('Stored decision mismatch')
    windows=[]; alerts=[]; hours=ref['window_hours']
    for lo in range(start,end+1,hours):
        hi=min(lo+hours-1,end); sub=df[df.step.between(lo,hi)]; m=metrics(sub,ref); drift=compare(sub,ref)
        windows.append(dict(start_step=lo,end_step=hi,partial_window=hi-lo+1<hours,metrics=m,drift=drift))
        def add(monitor,kind,severity,value,limit):
            alerts.append(dict(start_step=lo,end_step=hi,monitor=monitor,alert_type=kind,severity=severity,value=value,limit=limit))
        for d in drift:
            if d['status'] in ('Warning','Critical'):
                add(d['feature'],'distribution_drift',d['status'],d['psi'],ref['psi_critical'] if d['status']=='Critical' else ref['psi_warning'])
            if d['missingness_warning']: add(d['feature'],'missingness_drift','Warning',d['missing_rate_change'],ref['missing_rate_warning'])
        if m['capacity_exceeded']: add('alert_rate','capacity_violation','Warning',m['alert_rate'],ref['maximum_alert_rate'])
        if m['high_risk_target_exceeded']: add('high_risk_rate','priority_capacity_violation','Warning',m['high_risk_rate'],ref['high_risk_alert_rate'])
    ends=list(range(start+hours-1,end+1,ref['rolling_stride_hours']))
    if ends and ends[-1]!=end: ends.append(end)
    rolling=[dict(start_step=hi-hours+1,end_step=hi,metrics=metrics(df[df.step.between(hi-hours+1,hi)],ref)) for hi in ends]
    return dict(report_kind='retrospective_synthetic',schema_version=1,start_step=start,end_step=end,reference_period=ref['reference_period'],aggregate=metrics(df,ref),aggregate_drift=compare(df,ref),windows=windows,rolling=rolling,alerts=alerts)


class MonitoringRepository(InvestigationRepository):
    def run(self,stream,ref,reference_sha256,model_version):
        from psycopg.types.json import Jsonb
        with self.connect() as conn:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ')
            # Serialize monitoring runs with other stream writers.
            s=conn.execute('SELECT model_version FROM fraud_platform.streams WHERE stream_id=%s FOR UPDATE',(stream,)).fetchone()
            if not s: raise NotFound('Stream not found')
            cp=conn.execute('SELECT * FROM fraud_platform.replay_checkpoints WHERE stream_id=%s',(stream,)).fetchone()
            if not cp or not cp['completed'] or s['model_version']!=model_version: raise Conflict('Require completed replay and matching model version')
            rows=conn.execute('''SELECT t.step,t.features,t.prediction,o.is_fraud FROM fraud_platform.transactions t JOIN fraud_platform.replay_outcomes o USING(stream_id,transaction_id) WHERE t.stream_id=%s ORDER BY o.source_row''',(stream,)).fetchall()
            total=conn.execute('SELECT count(*) AS n FROM fraud_platform.transactions WHERE stream_id=%s',(stream,)).fetchone()['n']
            if len(rows)!=cp['scored_rows'] or total!=len(rows): raise Conflict('Scored rows differ from completed replay')
            existing=conn.execute('SELECT * FROM fraud_platform.monitoring_runs WHERE stream_id=%s AND reference_sha256=%s',(stream,reference_sha256)).fetchone()
            if existing:
                if existing['model_version']!=model_version or existing['scored_rows']!=len(rows): raise Conflict('Stored monitoring snapshot mismatch')
                return {'created':False,**existing}
            df=pd.DataFrame([dict(**r['features'],**r['prediction'],step=r['step'],is_fraud=r['is_fraud']) for r in rows])
            report=build_report(df,ref,cp['start_step'],cp['end_step'])
            row=conn.execute('''INSERT INTO fraud_platform.monitoring_runs(stream_id,reference_sha256,model_version,scored_rows,report) VALUES (%s,%s,%s,%s,%s) RETURNING *''',(stream,reference_sha256,model_version,len(rows),Jsonb(report))).fetchone()
            return {'created':True,**row}

    def latest(self,stream):
        with self.connect() as conn:
            row=conn.execute('SELECT * FROM fraud_platform.monitoring_runs WHERE stream_id=%s ORDER BY created_at DESC,reference_sha256 LIMIT 1',(stream,)).fetchone()
            if not row: raise NotFound('Monitoring report not found')
            return row
