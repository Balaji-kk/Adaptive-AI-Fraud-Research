"""Recompute aggregate means from archived monthly CSVs and audit all decision logs."""
import itertools,json
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parent.parent/'results'
allruns={};manifests={};metrics=['average_precision','roc_auc','precision','recall','false_positive_rate','recall_at_top_1_percent']
for stage,metricfile,logfile,aggfile,start in [('base','monthly_model_metrics','retraining_events','overall_model_comparison',4),('e09','monthly_metrics','decision_log','overall_comparison',5),('e10','monthly_metrics','decision_log','overall_comparison',5)]:
    root=R/{'base':'E01-E08','e09':'E09','e10':'E10'}[stage];m=json.loads((root/'experiment_manifest.json').read_text());manifests[stage]=m
    a=pd.read_csv(root/(metricfile+'.csv'));b=pd.read_csv(root/(logfile+'.csv'));agg=pd.read_csv(root/(aggfile+'.csv'))
    keys=(['severity'] if stage!='base' else [])+['seed','delay','policy','month'];allruns[stage]=a
    grids=([m['severities']] if stage!='base' else [])+[m['seeds'],m['delays'],m['policies'],list(range(4,8))]
    expected=set(itertools.product(*grids))
    for x in [a,b]:
        assert not x.duplicated(keys).any() and set(x[keys].itertuples(index=False,name=None))==expected
    assert len(a)==m['batches'] and len(expected)//4==m['paths']
    if 'model_version' in a: assert a.merge(b,on=keys).eval('model_version_x==model_version_y').all()
    for x in b.itertuples():
        allowed=set(s for s in range(x.month) if s<=3 or s+1+x.delay<=x.month)
        assert set(map(int,x.training_months.split(',')))<=allowed
        assert set(map(int,x.eligible_months.split(',')))==allowed
        if pd.notna(x.feedback_month):assert x.feedback_month>=4 and x.feedback_month+1+x.delay<=x.month
    caps=b[b.policy.str.startswith('budget_')].groupby(keys[:-1]).action.apply(lambda x:(x=='RETRAIN').sum());assert (caps<=1).all()
    groups=(['severity'] if stage!='base' else [])+['delay','policy'];seedgroups=groups+['seed']
    computed=a[a.month>=start].groupby(seedgroups)[metrics].mean().groupby(groups).mean().reset_index();combined=computed.merge(agg,on=groups)
    for metric in metrics:
        col=('mean_' if stage=='base' else '')+metric+'_mean';assert np.allclose(combined[metric],combined[col],rtol=0,atol=1e-12),(stage,metric)
    counts=b.assign(updates=b.action.eq('RETRAIN').astype(int)).groupby(seedgroups)[['updates','training_seconds']].sum().groupby(groups).mean().reset_index().merge(agg,on=groups)
    assert np.allclose(counts.updates,counts['retraining_count_mean' if stage=='base' else 'updates_mean'],atol=1e-12)
    assert np.allclose(counts.training_seconds,counts['total_retraining_seconds_mean' if stage=='base' else 'retraining_seconds_mean'],atol=1e-9)
    print(f'PASS {stage}: {m["paths"]} paths; {len(a)} monthly rows, exact key coverage, decision legality, budget, aggregate metrics and fit costs')
assert len(set(m['dataset_sha256'] for m in manifests.values()))==1
for stage in ['base','e09']:
    a=allruns[stage];b=allruns['e10'];keys=['seed','delay','policy','month']
    if stage=='e09':keys=['severity']+keys
    else:b=b[b.severity==0]
    c=a.merge(b,on=keys,suffixes=('_a','_b'));assert len(c)==(120 if stage=='base' else 480)
    for metric in metrics:assert np.array_equal(c[metric+'_a'],c[metric+'_b']),(stage,metric)
    print(f'PASS {stage}/E10: {len(c)} shared records have identical six predictive metrics')
assert pd.read_csv(R/'E09/mask_audit.csv').equals(pd.read_csv(R/'E10/mask_audit.csv'))
print('PASS E09/E10 mask audit equality and common recorded dataset digest')
print('Scope: CSV and log audit only. Does not establish feature provenance or recompute raw prediction scores.')
