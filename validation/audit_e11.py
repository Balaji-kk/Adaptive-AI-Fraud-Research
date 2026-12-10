"""Audit E11 archived outputs; no model fitting or raw prediction recomputation."""
import itertools, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent.parent/'results'
p=R/'E11'; cfg=json.loads((p/'manifest.json').read_text())
a=pd.read_csv(p/'monthly_metrics.csv'); d=pd.read_csv(p/'decisions.csv'); s=pd.read_csv(p/'policy_summary.csv'); g=pd.read_csv(p/'aggregate.csv'); masks=pd.read_csv(p/'mask_audit.csv'); v=pd.read_csv(p/'validation_metrics.csv').set_index('seed')
k=['scenario','seed','delay','policy']; km=k+['month']; names=[x[0] for x in cfg['scenarios']]
expected=set(itertools.product(names,cfg['seeds'],cfg['delays'],cfg['policies'],range(4,8)))
for x in (a,d):
    assert not x.duplicated(km).any() and set(x[km].itertuples(index=False,name=None))==expected
assert not s.duplicated(k).any() and set(s[k].itertuples(index=False,name=None))=={q[:-1] for q in expected}
assert len(a)==2184 and len(s)==546
for q in d.itertuples():
    allowed={i for i in range(q.month) if i<=3 or i+1+q.delay<=q.month}
    assert set(map(int,q.eligible_months.split(',')))==allowed
    assert set(map(int,q.training_months.split(',')))<=allowed
    if q.updated: assert q.month>4 and set(map(int,q.training_months.split(',')))==allowed
counts=d.groupby(k).agg(updates=('updated','sum'),fit_seconds=('fit_seconds','sum')).reset_index()
assert counts.updates.le(1).all()
merged=s.merge(counts,on=k,suffixes=('','_log')).merge(a.groupby(k).average_precision.mean().rename('ap_check').reset_index(),on=k)
assert np.allclose(merged.updates,merged.updates_log) and np.allclose(merged.fit_seconds,merged.fit_seconds_log,rtol=0,atol=1e-10)
assert np.allclose(merged.mean_ap,merged.ap_check,rtol=0,atol=1e-12)
for name,onset,duration,sev in cfg['scenarios']:
    for q in masks[masks.scenario==name].itertuples():
        active=onset is not None and onset<=q.month<onset+duration
        n=int(np.floor(q.applications*sev)) if active else 0
        ids=np.random.default_rng(np.random.SeedSequence([cfg['stress_seed'],q.month])).permutation(q.applications)[:n] if n else np.array([],dtype=int)
        assert q.affected_rows==n and q.mask_sha256==hashlib.sha256(np.sort(ids).astype('<i8').tobytes()).hexdigest()
metrics=['average_precision','roc_auc','precision','recall','false_positive_rate','recall_at_top_1_percent']; schedules={'static':None,'fixed_m5':5,'fixed_m6':6,'fixed_m7':7}; reconstructed=0
for key, rows in s.groupby(k[:3]):
    name,seed,delay=key; sr=rows.set_index('policy'); static=a[(a.scenario==name)&(a.seed==seed)&(a.delay==delay)&(a.policy=='static')].set_index('month'); mis=masks[masks.scenario==name].set_index('month').observed_missing_rate
    oracle=max(sr.loc[list(schedules),'mean_ap']); baseline=sr.loc['static','mean_ap']
    assert np.allclose(sr.oracle_ap,oracle,rtol=0,atol=1e-12) and np.allclose(sr.regret,oracle-sr.mean_ap,rtol=0,atol=1e-12) and np.allclose(sr.gain_vs_static,sr.mean_ap-baseline,rtol=0,atol=1e-12)
    for pol in ('ap_trigger','auc_trigger','availability_ready'):
        selected=None
        for t in (5,6,7):
            f=t-1-delay
            if f<4: continue
            fire=(static.loc[f,'average_precision']<.9*v.loc[seed,'reference_ap']) if pol=='ap_trigger' else ((static.loc[f,'roc_auc']<v.loc[seed,'auc_floor']) if pol=='auc_trigger' else (mis[t]>cfg['missing_floor'] and mis[f]>cfg['missing_floor']))
            if fire: selected=t; break
        recorded=sr.loc[pol,'update_month']; assert (pd.isna(recorded) and selected is None) or recorded==selected
        schedule=next(p for p,t in schedules.items() if t==selected)
        subset=a[(a.scenario==name)&(a.seed==seed)&(a.delay==delay)]
        aa=subset[subset.policy==pol].sort_values('month'); bb=subset[subset.policy==schedule].sort_values('month')
        assert np.array_equal(aa[metrics].to_numpy(),bb[metrics].to_numpy())
        reconstructed+=1
cols=['mean_ap','regret','gain_vs_static','updates','fit_seconds']; computed=s.groupby(['delay','policy'])[cols].mean().reset_index().merge(g,on=['delay','policy'],suffixes=('','_archive'))
for c in cols: assert np.allclose(computed[c],computed[c+'_archive'],rtol=0,atol=1e-10)
assert all(json.loads((R/stage/'experiment_manifest.json').read_text())['dataset_sha256']==cfg['dataset_sha256'] for stage in ['E01-E08','E09','E10'])
print(f'PASS E11: {len(s)} paths, {len(a)} monthly records, {reconstructed} adaptive decisions reconstructed, masks, oracle, regret, update budgets, fit costs and common digest')
print('Scope: archived metrics and logs only; no raw E11 predictions or independent dataset run.')
