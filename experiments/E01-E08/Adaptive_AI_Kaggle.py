# %% [markdown]
# Resource-Bounded Adaptive AI — BAF experiment protocol v2.0
# Kaggle: attach Bank Account Fraud (BAF) Base dataset, CPU, Run All.
# No network or credentials required once dataset is attached.
# %%
import os, sys, json, time, hashlib, platform, subprocess, math, gc, shutil
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEEDS = [42,123,2026]
DELAYS = [0,1]
POLICIES = ['static','periodic','rolling','adaptive05','adaptive10','adaptive15','budget_adaptive10','budget_fixed_m6']
BOOTSTRAPS = 1000
CONFIG = dict(objective='binary', boosting_type='gbdt', n_estimators=300, learning_rate=.05, num_leaves=31, max_depth=-1, min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_alpha=.1, reg_lambda=1., deterministic=True, force_col_wise=True, n_jobs=4, verbosity=-1)
EXCLUDED = ['fraud_bool','month','row_id','device_fraud_count']
ROOT = Path('/kaggle/working/adaptive_ai_results') if Path('/kaggle/working').exists() else Path('adaptive_ai_results')
R = ROOT/'results'; F = ROOT/'figures'; M = ROOT/'models'
for p in (R,F,M): p.mkdir(parents=True,exist_ok=True)
def dump(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=str,allow_nan=False))
def csv(name, df): df.to_csv(R/name,index=False)

# %% [markdown]
# 1. Replay engine and tests (run before reading the benchmark)
# %%
def eligible(t,d): return tuple(s for s in range(t) if s<=3 or s+1+d<=t)
def choose(policy,t,months,observed,ref,budget):
    if t==4 or policy=='static': return None,'initial_or_static'
    if policy=='periodic': return months,'scheduled'
    if policy=='rolling': return months[-3:],'scheduled_rolling'
    if policy=='budget_fixed_m6':
        return (months,'fixed_budget_schedule') if t==6 and budget else (None,'outside_schedule_or_exhausted')
    if policy=='budget_adaptive10' and not budget: return None,'budget_exhausted'
    delta={'adaptive05':.05,'adaptive10':.10,'adaptive15':.15,'budget_adaptive10':.10}[policy]
    if observed is None or not np.isfinite(observed): return None,'no_valid_new_feedback'
    return (months,'ap_decline') if observed < (1-delta)*ref else (None,'within_tolerance')

def ap(y,p): return float(average_precision_score(y,p)) if len(np.unique(y))==2 else np.nan

def threshold_at_fpr(y,p,target=.05):
    neg=np.sort(p[y==0])[::-1]; k=int(np.floor(target*len(neg)))
    if not len(neg): raise ValueError('No negatives in validation')
    candidates=np.r_[np.unique(p),np.inf]
    # lowest observed score with no more than k negatives at or above it
    counts=len(neg)-np.searchsorted(neg[::-1],candidates,side='left')
    return float(candidates[np.flatnonzero(counts<=k)[0]])

def metrics(y,p,ids,threshold):
    pred=p>=threshold; pos=y==1; neg=~pos; tp=int((pred&pos).sum()); fp=int((pred&neg).sum())
    k=math.ceil(.01*len(y)); order=np.lexsort((ids,-p))[:k]
    return dict(average_precision=ap(y,p),roc_auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan,precision=tp/int(pred.sum()) if pred.any() else 0.,recall=tp/int(pos.sum()) if pos.any() else np.nan,false_positive_rate=fp/int(neg.sum()) if neg.any() else np.nan,recall_at_top_1_percent=float(y[order].sum()/pos.sum()) if pos.any() else np.nan,zero_alerts=not pred.any(),applications=len(y),fraud_cases=int(pos.sum()),prevalence=float(y.mean()))

@dataclass
class Bundle:
    model: object
    categories: dict
    months: tuple
    seconds: float
    rows: int
    fraud: int

def transform(frame,categories):
    out=frame.copy()
    for c,levels in categories.items(): out[c]=pd.Categorical(out[c],categories=levels)
    return out

def fit_model(X, labels, months, seed, config=CONFIG):
    start=time.perf_counter(); x=pd.concat([X[m] for m in months],ignore_index=True); y=np.concatenate([labels[m] for m in months]);
    cats={c:sorted(x[c].dropna().unique().tolist()) for c in x.select_dtypes(include=['object','string','category']).columns}
    x=transform(x,cats); model=lgb.LGBMClassifier(**config,random_state=seed); model.fit(x,y)
    return Bundle(model,cats,tuple(months),time.perf_counter()-start,len(y),int(y.sum()))
def score(bundle,x): return bundle.model.predict_proba(transform(x,bundle.categories))[:,1]

def replay(X, label_store, initial, ref, policy, delay, seed, config=CONFIG):
    current=initial; history={}; seen=set(); decisions=[]; version=0; budget=1 if policy.startswith('budget_') else None
    for t in range(4,8):
        start=time.perf_counter(); allowed=eligible(t,delay)
        # This dictionary is the only label input to the policy and fitting functions.
        available={s:label_store[s] for s in allowed}
        matured=sorted(set(history)&set(allowed)-seen); feedback=max(matured) if matured else None
        observed=ap(available[feedback],history[feedback][0]) if feedback is not None else None
        seen.update(matured); before=budget
        desired,reason=choose(policy,t,allowed,observed,ref,budget)
        if desired==current.months: desired=None; reason='unchanged_training_set'
        monitoring=time.perf_counter()-start; update=desired is not None; fit_seconds=0.; training_rows=0; training_fraud=0
        if update:
            assert set(desired)<=set(allowed) and max(desired)<t and t>4
            current=fit_model(X,available,desired,seed,config); version+=1
            fit_seconds=current.seconds; training_rows=current.rows; training_fraud=current.fraud
            if budget is not None: budget-=1; assert budget>=0
        start=time.perf_counter(); p=score(current,X[t]); inference=time.perf_counter()-start
        p.setflags(write=False); history[t]=(p,version)
        decisions.append(dict(seed=seed,delay=delay,policy=policy,month=t,model_version=version,eligible_months=','.join(map(str,allowed)),training_months=','.join(map(str,current.months)),feedback_month=feedback,observed_ap=observed,reference_ap=ref,action='RETRAIN' if update else 'RETAIN',reason=reason,budget_before=before,budget_after=budget,training_seconds=fit_seconds,training_rows=training_rows,training_fraud_rows=training_fraud,monitoring_seconds=monitoring,inference_seconds=inference))
    return history,decisions

# Test actual replay on small deterministic fixture, not benchmark test labels.
def run_tests():
    assert eligible(5,0)==tuple(range(5)) and eligible(5,1)==tuple(range(4))
    assert eligible(7,1)==tuple(range(6)) and eligible(4,0)==tuple(range(4))
    assert choose('adaptive10',5,(0,1,2,3,4),.45,.5,None)[0] is None
    assert choose('adaptive10',5,(0,1,2,3,4),.449,.5,None)[0] is not None
    assert choose('budget_adaptive10',6,(0,1,2,3,4,5),.1,.5,0)[0] is None
    assert choose('budget_adaptive10',5,(0,1,2,3,4),None,.5,1)[0] is None
    rng=np.random.default_rng(42); X={m:pd.DataFrame({'x':rng.normal(size=100),'c':['a','b']*50}) for m in range(8)}; Y={m:np.array([0]*80+[1]*20) for m in range(8)}
    cfg=dict(CONFIG,n_estimators=3,n_jobs=1,min_child_samples=5); init=fit_model(X,Y,(0,1,2),42,cfg); val=score(init,X[3]); ref=ap(Y[3],val)
    assert np.mean(val[Y[3]==0]>=threshold_at_fpr(Y[3],val))<=.05
    assert pd.isna(transform(pd.DataFrame({'x':[1.],'c':['unknown']}),init.categories)['c'].iloc[0])
    base=None
    for d in DELAYS:
        for pol in POLICIES:
            h,logs=replay(X,Y,init,ref,pol,d,42,cfg)
            assert np.array_equal(h[4][0],score(init,X[4]))
            assert all(set(map(int,a['training_months'].split(',')))<=set(eligible(a['month'],d)) for a in logs)
            assert len(h)==4 and all(not x[0].flags.writeable for x in h.values())
            if pol.startswith('budget_'): assert sum(a['action']=='RETRAIN' for a in logs)<=1
            if pol=='budget_fixed_m6': assert [a['month'] for a in logs if a['action']=='RETRAIN']==[6]
            if pol=='rolling': assert all(len(a['training_months'].split(','))<=3 for a in logs)
            if pol=='static':
                if base is None: base=h
                else: assert all(np.array_equal(base[m][0],h[m][0]) for m in h)
    Y2=dict(Y); Y2[7]=1-Y[7]; h1,l1=replay(X,Y,init,ref,'adaptive10',0,42,cfg); h2,l2=replay(X,Y2,init,ref,'adaptive10',0,42,cfg)
    assert all(np.array_equal(h1[m][0],h2[m][0]) for m in h1)
    assert [(a['action'],a['training_months']) for a in l1]==[(a['action'],a['training_months']) for a in l2]
    assert metrics(np.array([0,1]),np.array([.2,.2]),np.arange(2),np.inf)['zero_alerts']
    assert np.isnan(ap(np.zeros(3),np.ones(3)))
    print('Synthetic replay and metric tests passed')
    (R/'test_log.txt').write_text('PASS: synthetic replay, eligibility, budget, fixed schedule, threshold, unseen category, future label perturbation, static invariance, immutable scores and metric edge cases.\n')
run_tests()

# %% [markdown]
# 2. E01: Locate Base.csv, audit schema and prepare feature batches.
# Before executing, review feature definitions: https://github.com/feedzai/bank-account-fraud
# The protocol excludes device_fraud_count conservatively. Other engineered feature provenance remains a limitation.
# %%
paths=list(Path('/kaggle/input').rglob('Base.csv')) if Path('/kaggle/input').exists() else []
if os.getenv('BAF_PATH'): paths=[Path(os.environ['BAF_PATH'])]
if len(paths)!=1: raise RuntimeError(f'Attach exactly one BAF Base.csv dataset; found {paths}. Or set BAF_PATH.')
path=paths[0]; digest=hashlib.sha256()
with path.open('rb') as f:
    for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
df=pd.read_csv(path); assert len(df)==1_000_000 and set(df.month.unique())==set(range(8)) and set(df.fraud_bool.unique())=={0,1}
assert {'device_fraud_count','credit_risk_score','name_email_similarity','velocity_24h','income','session_length_in_minutes'}<=set(df.columns)
assert df.columns.is_unique and not df[['month','fraud_bool']].isna().any().any()
features=[c for c in df.columns if c not in EXCLUDED]
expected={'income','name_email_similarity','prev_address_months_count','current_address_months_count','customer_age','days_since_request','intended_balcon_amount','payment_type','zip_count_4w','velocity_6h','velocity_24h','velocity_4w','bank_branch_count_8w','date_of_birth_distinct_emails_4w','employment_status','credit_risk_score','email_is_free','housing_status','phone_home_valid','phone_mobile_valid','bank_months_count','has_other_cards','proposed_credit_limit','foreign_request','source','session_length_in_minutes','device_os','keep_alive_session','device_distinct_emails_8w'}
assert set(features)==expected, f'Unexpected schema: {set(features)^expected}'
summary=dict(dataset='BAF Base',source='https://github.com/feedzai/bank-account-fraud',path=str(path),sha256=digest.hexdigest(),bytes=path.stat().st_size,rows=len(df),columns=len(df.columns),fraud_cases=int(df.fraud_bool.sum()),fraud_prevalence=float(df.fraud_bool.mean()),exact_duplicates=int(df.duplicated().sum()),features=features,excluded=EXCLUDED,terms='Check attached Kaggle dataset license before redistributing; raw dataset not exported.',provenance='Remaining engineered inputs assumed available at scoring; independent causal provenance not established.')
# Record label-free diagnostics now; defer test-label summaries until after replay.
audit=pd.DataFrame([dict(feature=c,dtype=str(df[c].dtype),included=c in features,nulls=int(df[c].isna().sum()),negative_one_count=int((df[c]==-1).sum()),unique_count=int(df[c].nunique()),provenance='Excluded by protocol' if c in EXCLUDED else 'Retained under documented benchmark assumption; author to verify feature provenance') for c in df.columns])
csv('feature_audit.csv',audit)
# Number of rows belonging to feature tuples observed across multiple months.
hashvals=pd.util.hash_pandas_object(df[features],index=False); pair=pd.DataFrame({'hash':hashvals,'month':df.month}); cross=pair.groupby('hash').month.nunique(); summary['cross_month_feature_duplicate_rows_hash_based']=int(hashvals.isin(cross[cross>1].index).sum()); del pair,cross,hashvals
X={m:df.loc[df.month==m,features].reset_index(drop=True) for m in range(8)}
Y={m:df.loc[df.month==m,'fraud_bool'].to_numpy(dtype=np.int8) for m in range(8)}
IDS={m:df.index[df.month==m].to_numpy() for m in range(8)}
del df; gc.collect()
assert not set(features)&set(EXCLUDED)
psi=[]
for c in ['credit_risk_score','name_email_similarity','velocity_24h','income','session_length_in_minutes']:
    train=pd.concat([X[m][c] for m in (0,1,2)]).to_numpy(); finite=train[np.isfinite(train)]; edges=np.unique(np.quantile(finite,np.linspace(0,1,11))[1:-1]); edges=np.r_[-np.inf,edges,np.inf]
    def hist(a):
        valid=np.isfinite(a); h=np.r_[np.histogram(a[valid],bins=edges)[0],(~valid).sum()].astype(float); p=h/h.sum()+1e-6; return p/p.sum()
    p=hist(train)
    for m in range(8):
        q=hist(X[m][c].to_numpy()); psi.append(dict(feature=c,month=m,psi=float(np.sum((p-q)*np.log(p/q)))))
psi=pd.DataFrame(psi); csv('feature_psi.csv',psi)
print('Dataset validated:',len(features),'predictors; SHA256',summary['sha256'])

# %% [markdown]
# 3. E02–E08: Fit and replay all 48 paths sequentially. No cached fits for timing.
# %%
all_logs=[]; validation=[]; monthly=[]; initial_predictions=[]; prediction_frames=[]
for seed in SEEDS:
    initial=fit_model(X,{m:Y[m] for m in (0,1,2)},(0,1,2),seed)
    vp=score(initial,X[3]); ref=ap(Y[3],vp); threshold=threshold_at_fpr(Y[3],vp)
    assert np.mean(vp[Y[3]==0]>=threshold)<=.05+1e-12 and np.isfinite(ref)
    initial.model.booster_.save_model(str(M/f'initial_{seed}.txt')); dump(M/f'categories_{seed}.json',initial.categories)
    validation.append(dict(seed=seed,reference_ap=ref,threshold=threshold,initial_training_seconds=initial.seconds,**metrics(Y[3],vp,IDS[3],threshold)))
    initial_predictions.append(pd.DataFrame(dict(seed=seed,row_id=IDS[3],score=vp)))
    static_reference=None
    for d in DELAYS:
        for pol in POLICIES:
            h,logs=replay(X,Y,initial,ref,pol,d,seed)
            assert np.array_equal(h[4][0],score(initial,X[4]))
            if pol=='static':
                if static_reference is None: static_reference=h
                else: assert all(np.array_equal(h[m][0],static_reference[m][0]) for m in h)
            all_logs.extend(logs)
            for m,(p,v) in h.items():
                prediction_frames.append(pd.DataFrame(dict(seed=seed,delay=d,policy=pol,month=m,row_id=IDS[m],score=p,model_version=v)))
                # Retrospective evaluation: only after this path's decisions are complete.
                monthly.append(dict(seed=seed,delay=d,policy=pol,month=m,**metrics(Y[m],p,IDS[m],threshold)))
            print(f'Completed seed={seed}, delay={d}, {pol}; updates={logs[-1]["model_version"]}',flush=True)
    del initial; gc.collect()
logs=pd.DataFrame(all_logs); met=pd.DataFrame(monthly); val=pd.DataFrame(validation)
assert len(logs)==len(met)==192 and len(met.groupby(['seed','delay','policy']))==48
assert logs.query("action == 'RETRAIN'").month.min()>=5 if (logs.action=='RETRAIN').any() else True
csv('retraining_events.csv',logs); csv('monthly_model_metrics.csv',met); csv('validation_metrics.csv',val)
pd.concat(initial_predictions,ignore_index=True).to_parquet(R/'validation_predictions.parquet',index=False)
# Write predictions to disk before releasing memory. Keep local; do not publish automatically.
pred=pd.concat(prediction_frames,ignore_index=True); del prediction_frames; gc.collect()
pred['policy']=pred.policy.astype('category'); pred.to_parquet(R/'predictions.parquet',index=False)
assert len(pred)==len(SEEDS)*len(DELAYS)*len(POLICIES)*sum(len(IDS[m]) for m in range(4,8))
counts=pd.DataFrame([dict(month=m,applications=len(Y[m]),fraud_cases=int(Y[m].sum()),prevalence=float(Y[m].mean())) for m in range(8)])
csv('monthly_fraud_distribution.csv',counts); dump(R/'dataset_summary.json',summary)

# %% [markdown]
# 4. Aggregate results and conditional paired bootstrap intervals (seed 42).
# %%
keys=['seed','delay','policy']; numeric=['average_precision','roc_auc','precision','recall','false_positive_rate','recall_at_top_1_percent']
assert met[numeric].notna().all().all(), 'Undefined evaluation metric: inspect and document before aggregation'
agg=met.groupby(keys)[numeric].mean().reset_index(); agg=agg.rename(columns={c:'mean_'+c for c in numeric})
eff=logs.assign(update=logs.action.eq('RETRAIN').astype(int)).groupby(keys).agg(retraining_count=('update','sum'),total_retraining_seconds=('training_seconds','sum'),total_training_rows=('training_rows','sum'),monitoring_seconds=('monitoring_seconds','sum'),inference_seconds=('inference_seconds','sum')).reset_index()
eff['mean_retraining_seconds']=eff.total_retraining_seconds/eff.retraining_count.replace(0,np.nan)
agg=agg.merge(eff,on=keys); csv('seed_level_comparison.csv',agg); csv('computational_efficiency.csv',eff)
measure=[c for c in agg if c not in keys]; overall=agg.groupby(['delay','policy'])[measure].agg(['mean','std']); overall.columns=['_'.join(c) for c in overall.columns]; overall=overall.reset_index(); csv('overall_model_comparison.csv',overall)
primary=agg[agg.policy=='adaptive10'].merge(agg[agg.policy=='periodic'],on=['seed','delay'],suffixes=('_adaptive','_periodic'))
primary['ap_ratio']=primary.mean_average_precision_adaptive/primary.mean_average_precision_periodic
primary['ap_difference']=primary.mean_average_precision_adaptive-primary.mean_average_precision_periodic
primary['count_reduction']=1-primary.retraining_count_adaptive/primary.retraining_count_periodic.replace(0,np.nan)
primary['time_reduction']=1-primary.total_retraining_seconds_adaptive/primary.total_retraining_seconds_periodic.replace(0,np.nan)
primary['meets_descriptive_goal']=(primary.ap_ratio>=.95)&(primary.count_reduction>0)&(primary.time_reduction>0)
csv('adaptive_vs_periodic.csv',primary)
delay=agg.pivot(index=['seed','policy'],columns='delay',values='mean_average_precision').reset_index().rename(columns={0:'delay0_ap',1:'delay1_ap'}); delay['ap_change']=delay.delay1_ap-delay.delay0_ap; csv('delayed_label_comparison.csv',delay)
csv('threshold_sensitivity.csv',agg[agg.policy.isin(['adaptive05','adaptive10','adaptive15'])]); budget=agg[agg.policy.str.startswith('budget_')].copy(); budget['unused_allowance']=1-budget.retraining_count; csv('budget_policy_comparison.csv',budget); csv('budget_decisions.csv',logs[logs.policy.str.startswith('budget_')]); assert budget.retraining_count.max()<=1
# Weighted AP on presorted score groups is equivalent to AP on resampled rows.
def prepare_ap(y,p):
    order=np.argsort(-p,kind='stable'); ends=np.r_[np.flatnonzero(np.diff(p[order])!=0),len(y)-1]; return order,ends,y[order]
def weighted_ap(prep,w):
    order,ends,y_sorted=prep; ww=w[order]; tp=np.cumsum(ww*y_sorted)[ends]; total=np.cumsum(ww)[ends]; increments=np.diff(np.r_[0,tp]); precision=np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total>0); return float(np.sum(increments*precision)/tp[-1])
# Exact tie-aware calculation sanity check.
y=np.array([1,0,1,0]); p=np.array([.5,.5,.3,.1]); w=np.array([2,1,3,1]); assert np.isclose(weighted_ap(prepare_ap(y,p),w),average_precision_score(y,p,sample_weight=w))
ci=[]
for d in DELAYS:
    for m in range(4,8):
        y=Y[m]; n=len(y); pos=np.flatnonzero(y); neg=np.flatnonzero(y==0)
        def get(pol):
            rows=pred[(pred.seed==42)&(pred.delay==d)&(pred.month==m)&(pred.policy==pol)].sort_values('row_id'); assert np.array_equal(rows.row_id.to_numpy(),IDS[m]); return rows.score.to_numpy()
        a=get('adaptive10'); b=get('periodic'); pa=prepare_ap(y,a); pb=prepare_ap(y,b); rng=np.random.default_rng(42); diffs=[]
        for _ in range(BOOTSTRAPS):
            w=np.bincount(rng.choice(pos,len(pos),replace=True),minlength=n)+np.bincount(rng.choice(neg,len(neg),replace=True),minlength=n)
            diffs.append(weighted_ap(pa,w)-weighted_ap(pb,w))
        low,high=np.percentile(diffs,[2.5,97.5]); ci.append(dict(seed=42,delay=d,month=m,replicates=BOOTSTRAPS,ap_difference=ap(y,a)-ap(y,b),lower=low,upper=high)); print('Bootstrap complete',d,m,flush=True)
csv('confidence_intervals.csv',pd.DataFrame(ci)); del pred; gc.collect()

# %% [markdown]
# 5. Figures, reproducibility manifest, paper-ready summary and ZIP.
# %%
def savefig(name): plt.tight_layout(); plt.savefig(F/name,dpi=180,bbox_inches='tight'); plt.close()
plt.figure(figsize=(7,4)); plt.bar(counts.month,counts.prevalence*100); plt.xlabel('Application month'); plt.ylabel('Fraud prevalence (%)'); savefig('fraud_prevalence.png')
mat=psi.pivot(index='feature',columns='month',values='psi'); plt.figure(figsize=(8,4)); plt.imshow(mat,aspect='auto'); plt.yticks(range(len(mat)),mat.index); plt.xticks(range(8)); plt.colorbar(label='PSI'); plt.xlabel('Month'); savefig('feature_drift_heatmap.png')
main=['static','periodic','rolling','adaptive10']
for d in DELAYS:
    plt.figure(figsize=(7,4));
    for pol in main:
        q=met[(met.delay==d)&(met.policy==pol)].groupby('month').average_precision.agg(['mean','std']); plt.errorbar(q.index,q['mean'],yerr=q['std'],marker='o',label=pol)
    plt.xlabel('Evaluation month'); plt.ylabel('Average precision'); plt.legend(); savefig(f'monthly_average_precision_delay{d}.png')
plt.figure(figsize=(8,5));
for d in DELAYS:
    for pol in main:
        q=agg[(agg.delay==d)&(agg.policy==pol)]; x=q.total_retraining_seconds.mean(); y=q.mean_average_precision.mean(); plt.scatter(x,y,marker='o' if d==0 else 'x'); plt.annotate(f'{pol}, d={d}',(x,y),fontsize=8)
plt.xlabel('Cumulative retraining time (seconds)'); plt.ylabel('Mean monthly AP'); savefig('performance_vs_retraining.png')
q=delay[delay.policy.isin(main)].groupby('policy')[['delay0_ap','delay1_ap']].mean(); q.plot.bar(figsize=(8,4)); plt.ylabel('Mean monthly AP'); plt.xticks(rotation=15); savefig('delayed_label_sensitivity.png')
for d in DELAYS:
    plt.figure(figsize=(7,4));
    for pol in ['budget_adaptive10','budget_fixed_m6']:
        q=met[(met.delay==d)&(met.policy==pol)].groupby('month').average_precision.mean(); plt.plot(q.index,q,marker='o',label=pol)
    plt.xlabel('Evaluation month'); plt.ylabel('Mean AP'); plt.legend(); savefig(f'budget_comparison_delay{d}.png')
versions={'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'pandas':pd.__version__,'numpy':np.__version__,'lightgbm':lgb.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__}
try:
    import psutil
    versions['ram_bytes']=psutil.virtual_memory().total
except ImportError: pass
if Path('/proc/cpuinfo').exists(): versions['cpu_model']=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), 'unknown')
dump(R/'environment.json',versions); (R/'requirements.lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
dump(R/'experiment_manifest.json',dict(protocol='2.0',dataset_sha256=summary['sha256'],config=CONFIG,seeds=SEEDS,delays=DELAYS,policies=POLICIES,bootstrap_replicates=BOOTSTRAPS,paths=48,batches=192,tests='synthetic tests and runtime assertions passed',development_labels='months 0–3 available before deployment',excluded=EXCLUDED,environment=versions,deviations=['Notebook replaces CLI/GitHub workflow; figures split by delay; causal feature provenance requires author audit.']))
def table(frame): return '```text\n'+frame.to_string(index=False,float_format=lambda x:f'{x:.5f}')+'\n```\n'
report='# Experiment results — Resource-Bounded Adaptive AI\n\nActual outputs from protocol v2.0. No guarantee of adaptive superiority.\n\n## Dataset\n'+table(counts)+f'\nSHA256: `{summary["sha256"]}`.\n\n## RQ1 — static monthly performance\n'+table(met[met.policy=='static'].groupby(['delay','month']).average_precision.mean().reset_index())+'\n## RQ2 — adaptive versus periodic\n'+table(primary[['seed','delay','ap_ratio','ap_difference','count_reduction','time_reduction','meets_descriptive_goal']])+'\n## RQ3 — label delay\n'+table(delay)+'\n## RQ4 — one-update budget\n'+table(budget[['seed','delay','policy','mean_average_precision','retraining_count','total_retraining_seconds','unused_allowance']])+'\n## Main aggregate metrics\n'+table(overall[['delay','policy','mean_average_precision_mean','mean_average_precision_std','retraining_count_mean','total_retraining_seconds_mean']])+'\n## Uncertainty\n'+table(pd.DataFrame(ci))+'\n## Limitations\nBAF is synthetic, month-level, with four evaluation months. Label delays are simulated. AP changes do not prove concept drift. Bootstrap intervals are conditional on rows, fixed prevalence and fitted models; seeds are not independent temporal replications. No actual monetary fraud prevention is measured. Review feature provenance and dataset terms before submission.\n\n## Reproduction\nAttach BAF Base.csv to a Kaggle CPU notebook and run all cells in order. See experiment_manifest.json and requirements.lock.txt.\n'
(R/'experiment_summary.md').write_text(report)
# Export aggregate artifacts only; raw data, predictions and model files stay local.
zip_path=ROOT.parent/'adaptive_ai_paper_results.zip'
import zipfile
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for folder in (R,F):
        for f in folder.iterdir():
            if f.is_file() and f.suffix!='.parquet': z.write(f,f.relative_to(ROOT))
print(report); print('DOWNLOAD:',zip_path)
