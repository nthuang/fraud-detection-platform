"""Compare database monitoring snapshot to Notebook 08 exported CSVs."""
import argparse,os
from pathlib import Path
import pandas as pd
import numpy as np
from fraud_detection.monitoring import MonitoringRepository,load_reference


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stream',default='replay-test-v1');args=p.parse_args()
    dsn=os.getenv('FRAUD_DATABASE_URL')
    if not dsn:p.error('Set FRAUD_DATABASE_URL')
    _,sha,version=load_reference(Path.cwd()); row=MonitoringRepository(dsn).latest(args.stream)
    assert row['reference_sha256']==sha and row['model_version']==version
    r=row['report']; base=Path('reports/results')
    def parity(actual,filename,keys,values,filter_test=False):
        expected=pd.read_csv(base/filename)
        if filter_test: expected=expected[expected.period=='Test']
        a=pd.DataFrame(actual).set_index(keys).sort_index();e=expected.set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index,e.index,check_names=True)
        for c in values:
            if pd.api.types.is_numeric_dtype(e[c]) and not pd.api.types.is_bool_dtype(e[c]): np.testing.assert_allclose(pd.to_numeric(a[c]),e[c],rtol=1e-6,atol=1e-7,equal_nan=True,err_msg=c)
            else: np.testing.assert_array_equal(a[c],e[c],err_msg=c)
    parity(r['aggregate_drift'],'temporal_feature_drift.csv',['feature'],['psi','status','missing_rate_change'],True)
    parity([dict(start_step=w['start_step'],end_step=w['end_step'],**d) for w in r['windows'] for d in w['drift']],'temporal_window_drift.csv',['start_step','end_step','feature'],['psi','status','missingness_warning','missing_rate_change'])
    cols=['transactions','fraud_count','average_precision','roc_auc','brier_score','log_loss','ece','alert_count','alert_rate','excess_alerts','fraud_value_captured']
    for key,filename in [('windows','temporal_window_results.csv'),('rolling','temporal_rolling_results.csv')]:
        parity([dict(start_step=w['start_step'],end_step=w['end_step'],**w['metrics']) for w in r[key]],filename,['start_step','end_step'],cols)
    parity(r['alerts'],'temporal_monitoring_alerts.csv',['start_step','end_step','monitor','alert_type'],['severity','value','limit'])
    print('PASS: fixed and rolling metrics, aggregate and window PSI, missingness and alerts match Notebook 08.')


if __name__=='__main__':main()
