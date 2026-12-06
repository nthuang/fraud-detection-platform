"""Run with: python -m streamlit run dashboard/app.py"""
import os
from uuid import uuid4
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from client import APIClient, APIError, identifier

st.set_page_config(page_title='Fraud Risk Intelligence',page_icon='🛡️',layout='wide')
api=APIClient(os.getenv('FRAUD_API_URL','http://127.0.0.1:8000'))


def percent(v): return 'N/A' if v is None else f'{v:.2%}'
def number(v): return 'N/A' if v is None else f'{v:,}'
def decimal(v): return 'N/A' if v is None else f'{v:.4f}'
def money(v): return 'N/A' if v is None else f'{v:,.2f}'
def table(rows):
    frame = pd.DataFrame(rows).copy()
    # SHAP values are numeric, but original feature values may be strings,
    # numbers, or missing. Convert only this display column, not model inputs.
    if 'feature_value' in frame.columns:
        frame['feature_value'] = frame['feature_value'].astype('string').fillna('Missing')
    st.dataframe(frame, width='stretch', hide_index=True)


def plot(fig):
    fig.update_layout(margin=dict(l=10,r=10,t=45,b=10),legend_title_text='')
    st.plotly_chart(fig,width='stretch')


def cards(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)


def show_prediction(p):
    cards([('Fraud probability',percent(p['fraud_probability'])),('Raw probability',percent(p['raw_probability'])),('Risk tier',p['risk_tier'])])
    st.caption('Frozen threshold recommendation: '+('investigate' if p['requires_investigation'] else 'no investigation')+'; not queue admission.')


def explanation_view(e):
    show_prediction(e)
    frame=pd.DataFrame(e['top_contributing_features'])
    if not frame.empty:
        frame=frame.sort_values('shap_value')
        fig=px.bar(frame,x='shap_value',y='feature',orientation='h',color='direction',color_discrete_map={'increases_risk':'#ef4444','decreases_risk':'#38bdf8','neutral':'#94a3b8'},title='TreeSHAP contributions to raw log-odds')
        fig.add_vline(x=0,line_color='gray'); plot(fig)
        table(frame)
    st.caption(f"Baseline raw log-odds: {e['baseline_raw_log_odds']:.4f} | Model raw log-odds: {e['raw_log_odds']:.4f} | Remaining contribution: {e['remaining_shap_contribution']:.4f}. Contributions are not percentage-point changes in calibrated probability.")


@st.cache_data(ttl=120, max_entries=256, show_spinner=False)
def cached_get(base_url, path, params=None):
    # Only call this for read-only data from completed replay streams or
    # snapshots. Never cache writes, readiness, or mutable case status.
    return APIClient(base_url).get(path, params=params)


def snapshot(path, params=None):
    return cached_get(api.base_url, path, params)


def monitoring_summary(stream): return snapshot(f'/monitoring/{stream}/summary')


def overview(stream):
    st.header('Executive overview')
    summary=monitoring_summary(stream); m=summary['aggregate']
    st.caption(f"Held-out simulation hours {summary['start_step']}–{summary['end_step']} · Synthetic retrospective evaluation")
    cards([('Scored transactions',number(m['transactions'])),('Fraud cases',number(m['fraud_count'])),('Threshold alerts',number(m['alert_count'])),('Fraud value captured',percent(m['fraud_value_captured']))])
    cards([('Average precision',decimal(m['average_precision'])),('ROC-AUC',decimal(m['roc_auc'])),('Precision',percent(m['precision'])),('Recall',percent(m['recall']))])
    windows=snapshot(f'/monitoring/{stream}/windows')['windows']; frame=pd.DataFrame([{'window':f"{w['start_step']}–{w['end_step']}",**w['metrics']} for w in windows])
    if not frame.empty:
        left,right=st.columns(2)
        with left: plot(px.bar(frame,x='window',y='transactions',title='Transactions per window'))
        with right: plot(px.bar(frame,x='window',y=['alert_count','review_capacity'],barmode='group',title='Threshold alerts vs capacity'))
    cards([('Synthetic fraud amount',money(m['total_fraud_amount'])),('Detected fraud amount',money(m['detected_fraud_amount'])),('Monitoring alerts',number(summary['alert_count']))])
    st.info('Detected transaction value is not money recovered. All amounts use synthetic PaySim units; no actual savings are claimed.')


def explorer(stream):
    st.header('Transaction explorer')
    mode = st.radio('Transaction view', ['Stored transactions','Score raw demo transaction'], horizontal=True)
    if mode == 'Stored transactions':
        cols=st.columns(3); risk=cols[0].selectbox('Risk tier',['All','High Risk','Medium Risk','Low Risk']); kind=cols[1].selectbox('Type',['All','CASH_IN','CASH_OUT','DEBIT','PAYMENT','TRANSFER']); tx=cols[2].text_input('Exact transaction ID')
        page=st.number_input('Page',min_value=1,max_value=200000,value=1,step=1)
        params={'limit':50,'offset':(page-1)*50}
        if risk!='All':params['risk']=risk
        if kind!='All':params['kind']=kind
        if tx.strip():params['tx']=identifier(tx.strip())
        result=snapshot(f'/dashboard/{stream}/transactions',params=params)
        rows=result['transactions']; st.caption(f"{result['total']:,} matches · Page {page}")
        table([{**{k:r[k] for k in ('transaction_id','step','transaction_type','amount','recipient_id')},**r['prediction']} for r in rows])
        if rows:
            selected=st.selectbox('Inspect transaction',[r['transaction_id'] for r in rows],key='explorer_tx')
            show_prediction(next(r['prediction'] for r in rows if r['transaction_id']==selected))
            if st.checkbox('Show engineered features', key=f'features-{stream}-{selected}'):
                detail=snapshot(f'/dashboard/{stream}/transactions/{identifier(selected)}')
                st.json(detail['features'])
        else: st.info('No transactions on this page. Change filters or page number.')
    else:
        st.caption('Uses a separate demo stream. Never writes into the completed research replay. Submitting the same ID and payload is idempotent.')
        if 'demo_stream' not in st.session_state:st.session_state.demo_stream='demo-'+uuid4().hex[:12]
        if 'demo_tx' not in st.session_state:st.session_state.demo_tx='tx-'+uuid4().hex[:12]
        with st.form('raw_score'):
            ds=st.text_input('Demo stream',value=st.session_state.demo_stream); tid=st.text_input('Transaction ID',value=st.session_state.demo_tx)
            step=st.number_input('Simulation hour',min_value=1,max_value=32767,value=1,step=1); typ=st.selectbox('Transaction type',['TRANSFER','CASH_OUT','CASH_IN','PAYMENT','DEBIT']); amount=st.number_input('Amount',min_value=0.,value=250000.); dest=st.text_input('Recipient ID',value='C123456789')
            submitted=st.form_submit_button('Score and persist demo transaction')
        if submitted:
            if ds.startswith('replay-'):raise APIError('Use a separate non-replay demo stream.')
            result=api.post('/transactions/score',json=dict(stream_id=identifier(ds),transaction_id=identifier(tid),step=int(step),type=typ,amount=float(amount),nameDest=identifier(dest)))
            show_prediction(result['prediction']); st.json(result)


def investigations(stream):
    st.header('Investigation center')
    st.caption('Retrospective 24-hour capacity windows. Strategies are separate scenarios, not two live queues.')
    strategy=st.radio('Prioritization',['probability','expected_value'],horizontal=True,format_func=lambda x:x.replace('_',' ').title())
    prefix=f'/investigations/{stream}/{strategy}'; s=api.get(prefix+'/summary'); t=s['totals']; statuses=s['status_counts']
    cards([('Eligible',number(t['eligible'])),('Selected',number(t['selected'])),('Open',number(statuses['open'])),('In review',number(statuses['in_review'])),('Closed',number(statuses['closed']))])
    if st.checkbox('Compare strategies', key=f'compare-{stream}'):
        comparisons=[]
        for method in ['probability','expected_value']:
            v=snapshot(f'/dashboard/{stream}/evaluation/{method}'); comparisons.append({'strategy':method,**v})
        frame=pd.DataFrame(comparisons); plot(px.bar(frame,x='strategy',y='fraud_value_captured',title='Retrospective fraud value captured').update_yaxes(tickformat='.0%'))
        table(frame[['strategy','selected','precision','recall','fraud_value_captured','hypothetical_total_cost']]); st.caption('Hypothetical costs only; not a new deployment-policy selection.')
    status=st.selectbox('Case status',['All','open','in_review','closed']); page=st.number_input('Case page',min_value=1,max_value=10000,value=1,step=1)
    params=dict(limit=50,offset=(page-1)*50)
    if status!='All':params['status']=status
    rows=api.get(prefix+'/cases',params=params)['cases']; table([{**{k:r[k] for k in ('transaction_id','window_start','priority_rank','priority_score','status','amount')},**r['prediction']} for r in rows])
    if not rows:st.info('No cases on this page.');return
    tid=st.selectbox('Review case',[r['transaction_id'] for r in rows]); path=prefix+'/cases/'+identifier(tid); case=api.get(path)
    show_prediction(case['prediction']); st.caption(f"Status: {case['status']} · Revision {case['revision']}")
    if st.checkbox('Show case explanation', key=f'explain-{stream}-{strategy}-{tid}'):
        explanation_view(snapshot(path+'/explanation'))
    if st.checkbox('Show audit events', key=f'events-{stream}-{strategy}-{tid}'):
        table(api.get(path+'/events'))
    if case['status']!='closed':
        st.warning('Local demo only: analyst identity is caller-supplied, not authenticated.')
        with st.form(f"update-{stream}-{strategy}-{tid}-{case['revision']}"):
            actor=st.text_input('Analyst name'); note=st.text_area('Review note',max_chars=2000)
            new='in_review' if case['status']=='open' else 'closed'
            disposition=st.selectbox('Disposition',['suspected_fraud','cleared','inconclusive']) if new=='closed' else None
            submitted=st.form_submit_button('Start review' if new=='in_review' else 'Close case')
        if submitted:
            if not actor.strip() or not note.strip():st.error('Analyst name and note are required.')
            else:
                api.patch(path,json=dict(expected_revision=case['revision'],new_status=new,disposition=disposition,actor=actor,note=note)); st.rerun()


def explain(stream):
    st.header('Model explainability')
    rows=snapshot(f'/dashboard/{stream}/transactions',params={'risk':'High Risk','limit':50})['transactions']
    ids=[r['transaction_id'] for r in rows]; default=st.selectbox('Sample high-risk transaction',ids or [''])
    tx=st.text_input('Or enter any stored transaction ID',value='') or default
    if tx:
        if st.checkbox('Show SHAP explanation', key=f'shap-{stream}-{tx}'):
            explanation_view(snapshot(f'/dashboard/{stream}/transactions/{identifier(tx)}/explanation'))
    else:st.info('Enter a stored transaction ID.')


def monitoring(stream):
    st.header('Model monitoring')
    s=monitoring_summary(stream); w=snapshot(f'/monitoring/{stream}/windows'); drift=snapshot(f'/monitoring/{stream}/drift'); alerts=snapshot(f'/monitoring/{stream}/alerts'); m=s['aggregate']
    cards([('Alerts',number(s['alert_count'])),('Fixed windows',number(len(w['windows']))),('Rolling windows',number(len(w['rolling']))),('Brier score',decimal(m['brier_score']))])
    d=pd.DataFrame(drift); plot(px.bar(d.sort_values('psi'),x='psi',y='feature',color='status',orientation='h',title='Aggregate population stability index').add_vline(x=.1,line_dash='dash').add_vline(x=.25,line_dash='dash'))
    rows=[{'window':f"{x['start_step']}–{x['end_step']}",**v} for x in w['windows'] for v in x['drift'] if v['status']!='Insufficient data']
    if rows:
        matrix=pd.DataFrame(rows).pivot(index='feature',columns='window',values='psi'); plot(px.imshow(matrix,aspect='auto',color_continuous_scale='YlOrRd',title='Fixed-window feature and prediction PSI'))
    kind=st.radio('Temporal view',['windows','rolling'],horizontal=True); f=pd.DataFrame([{'end_step':x['end_step'],**x['metrics']} for x in w[kind]])
    if not f.empty:
        metric=st.selectbox('Metric',['average_precision','roc_auc','precision','recall','alert_rate','brier_score','fraud_rate']); plot(px.line(f,x='end_step',y=metric,markers=True,title='Temporal '+metric.replace('_',' '))); st.caption('Low-support windows should be interpreted cautiously. Undefined metrics remain missing.')
    bins=pd.DataFrame(m['calibration_bins']); bins=bins[bins['count']>0]
    if not bins.empty:
        fig=px.scatter(bins,x='mean_probability',y='observed_fraud_rate',size='count',title='Calibration reliability'); fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Ideal',line=dict(dash='dash'))); plot(fig)
    st.subheader('Alerts'); severity=st.selectbox('Severity',['All','Critical','Warning']); table([a for a in alerts if severity=='All' or a['severity']==severity])
    st.caption('Frozen reference · completed synthetic replay · not live monitoring.')


def models():
    st.header('Model management'); m=api.get('/model/info'); st.subheader(m['model_name']); cards([('Decision threshold',percent(m['decision_threshold'])),('High risk threshold',percent(m['high_risk_threshold'])),('Predictive features',number(len(m['feature_columns'])))])
    st.json(m); st.subheader('Candidate experiments'); candidates=api.get('/dashboard/candidates')
    if candidates:
        table([{'run_id':c['run_id'],'status':c['status'],'promotion_eligible':c['promotion_eligible'],**(c.get('metrics') or {})} for c in candidates]); selected=st.selectbox('Candidate manifest',[c['run_id'] for c in candidates]); st.json(next(c for c in candidates if c['run_id']==selected))
    else:st.info('No local candidate manifests found.')
    st.caption('Policy-period candidate metrics are not independent held-out results. No automatic promotion.')
    if os.getenv('FRAUD_DEMO_MODE') != '1':
        st.markdown('[Open local MLflow UI](http://localhost:5000) (start MLflow separately).')
    else:
        st.caption('Experiment tracking is not included in the lightweight synthetic demo.')


st.sidebar.title('Fraud Risk Intelligence'); st.sidebar.caption('PaySim · research-to-application demo')
if os.getenv('FRAUD_DEMO_MODE') == '1':
    st.warning('SYNTHETIC DEMO: generated transactions and a separate demonstration model. These metrics are not PaySim research results or real financial outcomes.')
    st.sidebar.info('Isolated synthetic demo')
page=st.sidebar.radio('Navigate',['Executive Overview','Transaction Explorer','Investigation Center','Model Explainability','Model Monitoring','Model Management'])
st.sidebar.caption('API: '+api.base_url)
if st.sidebar.button('Refresh snapshots'):
    cached_get.clear()
try:
    api.get('/ready'); st.sidebar.success('Model ready')
    if page=='Model Management':models()
    else:
        streams=snapshot('/dashboard/streams')
        if not streams:st.warning('No completed replay streams. Run the replay worker first.');st.stop()
        ids=[s['stream_id'] for s in streams]; stream=identifier(st.sidebar.selectbox('Completed stream',ids,index=ids.index('replay-test-v1') if 'replay-test-v1' in ids else 0))
        {'Executive Overview':overview,'Transaction Explorer':explorer,'Investigation Center':investigations,'Model Explainability':explain,'Model Monitoring':monitoring}[page](stream)
except APIError as exc:
    st.error(str(exc)); st.info('Check the API terminal, database connection, and required replay/monitoring snapshots. Refresh after fixing the issue.')
