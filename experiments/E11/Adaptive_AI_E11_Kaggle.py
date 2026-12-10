# %% [markdown]
# E11 — Value of adaptive update timing (exploratory)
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
ROOT = Path('/kaggle/working/adaptive_ai_e11') if Path('/kaggle/working').exists() else Path('adaptive_ai_e11')
R = ROOT/'results'; F = ROOT/'figures'; M = ROOT/'models'
for p in (R,F,M): p.mkdir(parents=True,exist_ok=True)
def dump(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=str,allow_nan=False))
def csv(name, df): df.to_csv(R/name,index=False)

# %% [markdown]
# 1. Replay engine and tests (run before reading the benchmark)
# %%
def eligible(t,d): return tuple(s for s in range(t) if s<=3 or s+1+d<=t)
def choose(policy,t,months,observed,ref,budget, observed_auc=None, auc_floor=None):
    if t==4 or policy=='static': return None,'initial_or_static'
    if policy=='periodic': return months,'scheduled'
    if policy=='rolling': return months[-3:],'scheduled_rolling'
    if policy=='budget_fixed_m6':
        return (months,'fixed_budget_schedule') if t==6 and budget else (None,'outside_schedule_or_exhausted')
    if policy.startswith('budget_') and not budget: return None,'budget_exhausted'
    if policy in ('budget_auc','budget_combined'):
        auc_bad = observed_auc is not None and np.isfinite(observed_auc) and observed_auc < auc_floor
        ap_bad = observed is not None and np.isfinite(observed) and observed < .90*ref
        if auc_bad or (policy=='budget_combined' and ap_bad): return months, 'auc_decline' if auc_bad else 'ap_decline'
        return None, 'within_tolerance_or_no_feedback'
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

def replay(X, label_store, initial, ref, policy, delay, seed, config=CONFIG, auc_floor=None):
    current=initial; history={}; seen=set(); decisions=[]; version=0; budget=1 if policy.startswith('budget_') else None
    for t in range(4,8):
        start=time.perf_counter(); allowed=eligible(t,delay)
        # This dictionary is the only label input to the policy and fitting functions.
        available={s:label_store[s] for s in allowed}
        matured=sorted(set(history)&set(allowed)-seen); feedback=max(matured) if matured else None
        observed=ap(available[feedback],history[feedback][0]) if feedback is not None else None
        observed_auc=float(roc_auc_score(available[feedback],history[feedback][0])) if feedback is not None and len(np.unique(available[feedback]))==2 else None
        seen.update(matured); before=budget
        desired,reason=choose(policy,t,allowed,observed,ref,budget,observed_auc,auc_floor)
        if desired==current.months: desired=None; reason='unchanged_training_set'
        monitoring=time.perf_counter()-start; update=desired is not None; fit_seconds=0.; training_rows=0; training_fraud=0
        if update:
            assert set(desired)<=set(allowed) and max(desired)<t and t>4
            current=fit_model(X,available,desired,seed,config); version+=1
            fit_seconds=current.seconds; training_rows=current.rows; training_fraud=current.fraud
            if budget is not None: budget-=1; assert budget>=0
        start=time.perf_counter(); p=score(current,X[t]); inference=time.perf_counter()-start
        p.setflags(write=False); history[t]=(p,version)
        decisions.append(dict(seed=seed,delay=delay,policy=policy,month=t,model_version=version,eligible_months=','.join(map(str,allowed)),training_months=','.join(map(str,current.months)),feedback_month=feedback,observed_ap=observed,reference_ap=ref,observed_auc=observed_auc,auc_floor=auc_floor,action='RETRAIN' if update else 'RETAIN',reason=reason,budget_before=before,budget_after=budget,training_seconds=fit_seconds,training_rows=training_rows,training_fraud_rows=training_fraud,monitoring_seconds=monitoring,inference_seconds=inference))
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
# New controller unit tests, independent of benchmark outcomes.
assert choose('budget_auc',5,(0,1,2,3,4),.50,.50,1,.88,.90)[0] is not None
assert choose('budget_auc',5,(0,1,2,3,4),.10,.50,1,.91,.90)[0] is None
assert choose('budget_combined',5,(0,1,2,3,4),.40,.50,1,.91,.90)[0] is not None
assert choose('budget_combined',6,(0,1,2,3,4,5),.10,.50,0,.70,.90)[0] is None
assert choose('budget_auc',5,(0,1,2,3,4),None,.50,1,None,.90)[0] is None
assert choose('budget_auc',5,(0,1,2,3,4),.50,.50,1,.90,.90)[0] is None
with (R/'test_log.txt').open('a') as f: f.write('PASS: E10 AUC and combined decision rules, equality, missing feedback and budget exhaustion.\n')


import zipfile
paths = [p for p in Path('/kaggle/input').rglob('*') if p.is_file() and p.name.lower() == 'base.csv']
if os.getenv('BAF_PATH'):
    paths = [Path(os.environ['BAF_PATH'])]
if not paths:
    import kagglehub
    downloaded = Path(kagglehub.dataset_download('sgpjesus/bank-account-fraud-dataset-neurips-2022', path='Base.csv'))
    paths = [downloaded] if downloaded.is_file() else list(downloaded.rglob('Base.csv'))
assert len(paths)==1 and paths[0].is_file(), f'Attach BAF Base.csv: {paths}'
path=paths[0]
digest=hashlib.sha256()
with path.open('rb') as f:
    for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
sha=digest.hexdigest()
assert sha=='7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809', 'Dataset differs from E01–E08; investigate before proceeding'
df=pd.read_csv(path)
assert df.shape==(1000000,32) and df.fraud_bool.sum()==11029 and set(df.month)==set(range(8))
features=[c for c in df.columns if c not in EXCLUDED]
X={m:df.loc[df.month==m,features].reset_index(drop=True) for m in range(8)}
Y={m:df.loc[df.month==m,'fraud_bool'].to_numpy(dtype=np.int8) for m in range(8)}
IDS={m:df.index[df.month==m].to_numpy() for m in range(8)}
del df; gc.collect()
print('Dataset matches original run:',sha)


# Post-hoc stress protocol; freeze before running; no test-label-based selection.
SEVERITIES=[0.0,0.1,0.3,0.5]
STRESS_POLICIES=['static','periodic','adaptive10','budget_fixed_m6','budget_adaptive10','budget_auc','budget_combined']
STRESS_SEED=9017
ONSET=5
initials={s:fit_model(X,{m:Y[m] for m in (0,1,2)},(0,1,2),s) for s in SEEDS}
# Rank numeric predictors by training-only gain from seed 42; alphabetical tie-break.
gains=initials[42].model.booster_.feature_importance(importance_type='gain')
ranked=sorted([(c,float(g)) for c,g in zip(features,gains) if pd.api.types.is_numeric_dtype(X[0][c])],key=lambda a:(-a[1],a[0]))
STRESS_FEATURES=[c for c,g in ranked[:5]]
assert len(STRESS_FEATURES)==5
csv('training_feature_gain.csv',pd.DataFrame(ranked,columns=['feature','gain']))
print('Training-only selected features:',STRESS_FEATURES)
# Nested masks: identical affected rows for all policies, seeds and delays.
def mask_indices(n,m,severity):
    return np.random.default_rng(np.random.SeedSequence([STRESS_SEED,m])).permutation(n)[:int(np.floor(n*severity))]
def stress_batches(base,severity):
    out=dict(base); audit=[]
    for m in range(4,8):
        ids=mask_indices(len(base[m]),m,severity) if m>=ONSET else np.array([],dtype=int)
        if len(ids):
            out[m]=base[m].copy()
            for c in STRESS_FEATURES:
                # Cast numeric columns explicitly to support NaN across pandas versions.
                out[m][c]=out[m][c].astype(float)
                out[m].loc[ids,c]=np.nan
            assert out[m].loc[ids,STRESS_FEATURES].isna().all().all()
            unaffected=np.ones(len(base[m]),dtype=bool); unaffected[ids]=False
            for c in STRESS_FEATURES:
                assert np.array_equal(out[m].loc[unaffected,c].to_numpy(),base[m].loc[unaffected,c].to_numpy(),equal_nan=True)
        audit.append(dict(severity=severity,month=m,applications=len(base[m]),affected_rows=len(ids),affected_fraction=len(ids)/len(base[m]),newly_missing_cells=int(base[m].loc[ids,STRESS_FEATURES].notna().sum().sum()),mask_sha256=hashlib.sha256(np.sort(ids).astype('<i8').tobytes()).hexdigest()))
    return out,audit
for m in range(5,8):
    assert set(mask_indices(len(X[m]),m,.1)) <= set(mask_indices(len(X[m]),m,.3)) <= set(mask_indices(len(X[m]),m,.5))
refs={}; thresholds={}; validation=[]; auc_floors={}
for s,model in initials.items():
    vp=score(model,X[3]); refs[s]=ap(Y[3],vp); thresholds[s]=threshold_at_fpr(Y[3],vp)
    # Development-only calibration: stratified bootstrap of validation scores.
    # Lower 5th percentile, with a minimum 0.01 absolute tolerance.
    # This is a heuristic, not a calibrated sequential false-alarm guarantee.
    vy=Y[3]; va=float(roc_auc_score(vy,vp)); pos=np.flatnonzero(vy==1); neg=np.flatnonzero(vy==0)
    rng=np.random.default_rng(np.random.SeedSequence([s,1010])); boot=[]
    for _ in range(200):
        ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        boot.append(roc_auc_score(vy[ix],vp[ix]))
    lower=float(np.quantile(boot,.05)); auc_floors[s]=min(lower,va-.01)
    validation.append(dict(seed=s,reference_ap=refs[s],reference_auc=va,auc_bootstrap_p05=lower,auc_floor=auc_floors[s],threshold=thresholds[s],initial_training_seconds=model.seconds))
    assert np.isfinite(refs[s])
csv('validation_metrics.csv',pd.DataFrame(validation))
# Reference from original archive; allow version-dependent numeric changes but report them.
orig={42:0.1541801930520283,123:0.15415256654858486,2026:0.15384407200124883}
for s in SEEDS:
    if abs(refs[s]-orig[s])>1e-6: print('WARNING: validation AP differs from original run',s,refs[s],orig[s])



# %% [markdown]
# E11: exploratory timing test. Freeze the policy and scenario grid before running.
# Each schedule is evaluated using only eligible labels; the oracle is retrospective.
# Current batch covariates are assumed available before batch scoring, not labels.
# %%
from itertools import product
SCENARIOS=[('clean',None,0,0.)]+[(f'{kind}_m{onset}_s{sev}',onset,1 if kind=='transient' else 8-onset,sev) for kind,onset,sev in product(['persistent','transient'],[4,5,6],[.3,.5])]
SCHEDULES=[None,5,6,7]
POLICY_NAMES=['static','fixed_m5','fixed_m6','fixed_m7','ap_trigger','auc_trigger','availability_ready']
MISSING_MARGIN=.10  # absolute increase over M3 row-level any-missing rate; fixed now, not fitted to E11 outcomes

def scenario_batches(base,onset,duration,severity):
    out=dict(base); audit=[]
    for m in range(4,8):
        ix=mask_indices(len(base[m]),m,severity) if onset is not None and onset<=m<onset+duration else np.array([],dtype=int)
        if len(ix):
            out[m]=base[m].copy()
            for c in STRESS_FEATURES:
                out[m][c]=out[m][c].astype(float); out[m].loc[ix,c]=np.nan
            assert out[m].loc[ix,STRESS_FEATURES].isna().all().all()
        audit.append(dict(month=m,affected_rows=len(ix),applications=len(base[m]),mask_sha256=hashlib.sha256(np.sort(ix).astype('<i8').tobytes()).hexdigest()))
    return out,audit

def missing_rate(frame,cols):
    return float(frame[cols].isna().any(axis=1).mean())

def select_update(policy, delay, scores, labels, ap_ref, auc_floor, missing, missing_floor):
    # Until the first update, all scores are from the initial model. Never access a
    # feedback cohort before it becomes eligible. Missingness uses covariates only.
    for t in (5,6,7):
        feedback=t-1-delay
        if feedback<4: continue
        assert feedback+1+delay<=t
        if policy=='availability_ready':
            # Both current batch and newly eligible training cohort show unavailability.
            # No knowledge of scenario name/onset or injected mask is supplied.
            fire=missing[t]>missing_floor and missing[feedback]>missing_floor
        elif policy=='ap_trigger':
            fire=ap(labels[feedback],scores[feedback])<.90*ap_ref
        elif policy=='auc_trigger':
            fire=roc_auc_score(labels[feedback],scores[feedback])<auc_floor
        else: raise ValueError(policy)
        if fire: return t
    return None

def schedule_path(xs,ys,initial,seed,delay,update_month,config=CONFIG):
    model=initial; predictions={}; logs=[]
    for t in range(4,8):
        allowed=eligible(t,delay); updated=t==update_month
        if updated:
            assert set(allowed)<=set(range(t)) and t>4
            model=fit_model(xs,{m:ys[m] for m in allowed},allowed,seed,config)
        predictions[t]=score(model,xs[t]); predictions[t].setflags(write=False)
        logs.append(dict(month=t,updated=int(updated),eligible_months=','.join(map(str,allowed)),training_months=','.join(map(str,model.months)),fit_seconds=model.seconds if updated else 0.))
    assert sum(r['updated'] for r in logs)<=1
    return predictions,logs

# Test decision timing and no future-label access with a tiny fixture.
class GuardedLabels(dict):
    def __getitem__(self,k):
        assert k in (4,5,6), 'Future/unavailable label access'; return super().__getitem__(k)
fixture={m:np.array([0,1,0,1]) for m in (4,5,6)}
perfect={m:np.array([.1,.9,.2,.8]) for m in (4,5,6)}
assert select_update('ap_trigger',0,perfect,GuardedLabels(fixture),1.,.9,{m:0 for m in range(4,8)},.1) is None
assert select_update('availability_ready',0,{},GuardedLabels(),1.,.9,{4:0,5:.3,6:.3,7:.3},.1)==6
assert select_update('availability_ready',1,{},GuardedLabels(),1.,.9,{4:0,5:.3,6:.3,7:.3},.1)==7
assert select_update('availability_ready',0,{},GuardedLabels(),1.,.9,{4:0,5:.3,6:0,7:0},.1) is None

missing_floor=missing_rate(X[3],STRESS_FEATURES)+MISSING_MARGIN
monthly=[]; decisions=[]; audits=[]; summaries=[]
for name,onset,duration,sev in SCENARIOS:
    xs,aa=scenario_batches(X,onset,duration,sev)
    missing={m:missing_rate(xs[m],STRESS_FEATURES) for m in range(4,8)}
    audits.extend(dict(scenario=name,**a,observed_missing_rate=missing[a['month']]) for a in aa)
    for seed,delay in product(SEEDS,DELAYS):
        # Cache all four feasible schedules. Selecting a schedule from past initial
        # predictions is equivalent to executing a one-update controller online.
        paths={t:schedule_path(xs,Y,initials[seed],seed,delay,t) for t in SCHEDULES}
        initial_scores=paths[None][0]
        selected={'static':None,'fixed_m5':5,'fixed_m6':6,'fixed_m7':7}
        for pol in POLICY_NAMES[4:]:
            selected[pol]=select_update(pol,delay,initial_scores,Y,refs[seed],auc_floors[seed],missing,missing_floor)
        schedule_ap={t:np.mean([ap(Y[m],p[m]) for m in range(4,8)]) for t,(p,_) in paths.items()}
        # Offline upper bound ONLY. Never supplied to any online controller.
        oracle=max(schedule_ap.values())
        best_t=max(SCHEDULES,key=lambda t:schedule_ap[t])
        for pol,t in selected.items():
            preds,logs=paths[t]
            key=dict(scenario=name,onset=onset,duration=duration,severity=sev,seed=seed,delay=delay,policy=pol)
            for m in range(4,8):
                monthly.append(dict(**key,month=m,**metrics(Y[m],preds[m],IDS[m],thresholds[seed])))
            decisions.extend(dict(**key,**l) for l in logs)
            summaries.append(dict(**key,update_month=t,updates=int(t is not None),mean_ap=schedule_ap[t],oracle_ap=oracle,oracle_month=best_t,regret=oracle-schedule_ap[t],gain_vs_static=schedule_ap[t]-schedule_ap[None],fit_seconds=sum(l['fit_seconds'] for l in logs)))
        print(name,seed,delay,'completed',flush=True)
        csv('monthly_metrics.csv',pd.DataFrame(monthly)); csv('decisions.csv',pd.DataFrame(decisions)); csv('policy_summary.csv',pd.DataFrame(summaries))
    del xs; gc.collect()
summary=pd.DataFrame(summaries); met=pd.DataFrame(monthly); logs=pd.DataFrame(decisions)
assert len(summary)==len(SCENARIOS)*len(SEEDS)*len(DELAYS)*len(POLICY_NAMES)
assert len(met)==len(logs)==4*len(summary)
assert not met.duplicated(['scenario','seed','delay','policy','month']).any()
assert (summary.regret>=-1e-12).all() and (summary.updates<=1).all()
for r in logs.itertuples():
    assert set(map(int,r.training_months.split(',')))<=set(eligible(r.month,r.delay))
# Equal weight for scenarios and seeds; no inferential claim of independent replications.
agg=summary.groupby(['delay','policy'])[['mean_ap','regret','gain_vs_static','updates','fit_seconds']].mean().reset_index()
csv('aggregate.csv',agg); csv('mask_audit.csv',pd.DataFrame(audits))
wide=summary.pivot(index=['scenario','seed','delay'],columns='policy',values='mean_ap')
for pol in POLICY_NAMES[4:]:
    for fixed in POLICY_NAMES[:4]: wide[f'{pol}_minus_{fixed}']=wide[pol]-wide[fixed]
csv('paired_comparisons.csv',wide.reset_index())
# Best single schedule across all scenarios is also a retrospective benchmark, not a deployable tuned policy.
fixed_best=agg[agg.policy.isin(POLICY_NAMES[:4])].sort_values('mean_ap').groupby('delay').tail(1)
csv('retrospective_best_constant_schedule.csv',fixed_best)
dump(R/'manifest.json',dict(protocol='E11 exploratory; designed after E10',dataset_sha256=sha,scenarios=SCENARIOS,seeds=SEEDS,delays=DELAYS,policies=POLICY_NAMES,config=CONFIG,stress_features=STRESS_FEATURES,stress_seed=STRESS_SEED,missing_floor=missing_floor,missing_margin=MISSING_MARGIN,auc_floors=auc_floors,objective='mean monthly AP over M4-M7',oracle='retrospective best of no update and M5/M6/M7 per scenario/seed/delay; not deployable',cost_note='fit times are cached schedule fit measurements; exclude initial training and controller/inference overhead',limitations=['same BAF benchmark and evaluation months','artificial missingness','batch covariates visible before scoring','exploratory not independent confirmation']))
with zipfile.ZipFile(ROOT.parent/'adaptive_ai_e11_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in R.iterdir():
        if f.is_file(): z.write(f,f.relative_to(ROOT))
print(agg.to_string(index=False)); print('DOWNLOAD:',ROOT.parent/'adaptive_ai_e11_results.zip')
