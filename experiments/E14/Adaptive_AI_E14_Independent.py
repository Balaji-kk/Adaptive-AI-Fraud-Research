"""E14: frozen E13 controller on a separate synthetic transaction benchmark.
Protocol fixed before evaluation; no tuning on test blocks. Run from Colab or CLI.
"""
import argparse, hashlib, json, math, platform, time, zipfile, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

COMMIT='6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a'
REPO='https://github.com/Fraud-Detection-Handbook/simulated-data-raw.git'
SEEDS=[42,123,2026]; DELAYS=[0,1]; DECLINE=.10; TOL=1e-10
STRESS_SEED=9017; MISSING_MARGIN=.10
CONFIG=dict(objective='binary',boosting_type='gbdt',n_estimators=300,learning_rate=.05,num_leaves=31,max_depth=-1,min_child_samples=50,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_alpha=.1,reg_lambda=1.,deterministic=True,force_col_wise=True,n_jobs=4,verbosity=-1)
SCENARIOS=[('clean',None,0,0.)]+[(f'{kind}_m{m}_s{s}',m,8-m if kind=='persistent' else 1,s) for kind in ['persistent','transient'] for m in [4,5,6] for s in [.3,.5]]
FEATURES=['amount','hour_sin','hour_cos','weekend','customer_prior_count','customer_prior_mean','terminal_prior_count','terminal_prior_mean']
STRESS=['amount','customer_prior_count','customer_prior_mean','terminal_prior_count','terminal_prior_mean']
METRICS=['average_precision','roc_auc','precision','recall','false_positive_rate','recall_at_top_1_percent']
SCHEDULES={'static':None,'fixed_m5':5,'fixed_m6':6,'fixed_m7':7}
CONTROLLERS=['ap_trigger','auc_trigger','availability_ready','standardized_ap','raw_ap_compatible','auc_compatible','paar']
POLICIES=list(SCHEDULES)+CONTROLLERS

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def close(a,b,context):
    if not np.allclose(a,b,rtol=0,atol=TOL,equal_nan=False):raise RuntimeError(context)

def standardized_ap(y,p,pi0):
    pi=float(np.mean(y))
    if not 0<pi<1 or not 0<pi0<1: raise ValueError('Both classes required')
    w=np.where(y==1,pi0/pi,(1-pi0)/(1-pi))
    return float(average_precision_score(y,p,sample_weight=w))

def calc(y,p,ids,threshold,pi0):
    pos=y==1; neg=~pos; alert=p>=threshold; tp=int((alert&pos).sum()); fp=int((alert&neg).sum())
    order=np.lexsort((ids,-p))[:math.ceil(.01*len(y))]
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),precision=tp/int(alert.sum()) if alert.any() else 0.,recall=tp/int(pos.sum()),false_positive_rate=fp/int(neg.sum()),recall_at_top_1_percent=float(y[order].sum()/pos.sum()),standardized_ap=standardized_ap(y,p,pi0),prevalence=float(y.mean()))

def choose(policy,delay,feedback_lookup,missing_lookup,ref_ap,auc_floor,missing_floor):
    # Each call to feedback_lookup is strictly limited to a newly mature cohort.
    # Current-batch missingness is observed before scoring; no current labels.
    logs=[]; selected=None
    for t in (5,6,7):
        h=t-1-delay
        if h<4:
            logs.append(dict(month=t,feedback_month=None,action='RETAIN',reason='no_new_mature_feedback'))
            continue
        if selected is not None:
            logs.append(dict(month=t,feedback_month=h,action='RETAIN',reason='budget_exhausted'))
            continue
        q=feedback_lookup(h)
        raw_bad=q['average_precision']<(1-DECLINE)*ref_ap
        std_bad=q['standardized_ap']<(1-DECLINE)*ref_ap
        auc_bad=q['roc_auc']<auc_floor
        cur=missing_lookup(t); prev=missing_lookup(h)
        compatible=(cur>missing_floor)==(prev>missing_floor)
        # Same-regime gate: clean-to-clean OR outage-to-outage. Not a forecast of persistence.
        fire={'ap_trigger':raw_bad,'auc_trigger':auc_bad,'availability_ready':cur>missing_floor and prev>missing_floor,
              'standardized_ap':std_bad,'raw_ap_compatible':raw_bad and compatible,
              'auc_compatible':auc_bad and compatible,'paar':std_bad and compatible}[policy]
        if fire: selected=t
        logs.append(dict(month=t,feedback_month=h,action='RETRAIN' if fire else 'RETAIN',reason='criteria_met' if fire else 'criteria_not_met',raw_ap=q['average_precision'],standardized_ap=q['standardized_ap'],roc_auc=q['roc_auc'],current_missing=cur,feedback_missing=prev,raw_decline=raw_bad,standardized_decline=std_bad,auc_decline=auc_bad,compatible=compatible))
    return selected,logs

def tests():
    y=np.array([0,1,0,1]); p=np.array([.1,.8,.2,.8]); close(standardized_ap(y,p,.5),average_precision_score(y,p),'same prevalence'); close(standardized_ap(y,p,.01),1.,'perfect scores')
    close(standardized_ap(y,np.ones(4),.01),.01,'constant scores')
    def f(h):
        assert h in [4,5,6],h
        return dict(average_precision=.18,standardized_ap=.10,roc_auc=.88)
    m={4:.3,5:0.,6:0.,7:0.}
    assert choose('paar',0,f,m.__getitem__,.15,.90,.1)[0]==6
    assert choose('standardized_ap',0,f,m.__getitem__,.15,.90,.1)[0]==5
    assert choose('paar',1,f,m.__getitem__,.15,.90,.1)[0]==7
    assert choose('raw_ap_compatible',0,f,m.__getitem__,.15,.90,.1)[0] is None
    assert choose('paar',0,f,{i:.3 for i in range(4,8)}.__getitem__,.15,.90,.1)[0]==5
    assert choose('paar',0,lambda h:dict(average_precision=.1,standardized_ap=.135,roc_auc=.88),{i:0 for i in range(4,8)}.__getitem__,.15,.90,.1)[0] is None


def threshold_at_fpr(y,p):
    neg=np.sort(p[y==0]); k=int(np.floor(.05*len(neg))); candidates=np.r_[np.unique(p),np.inf]
    return float(candidates[np.flatnonzero(len(neg)-np.searchsorted(neg,candidates,side='left')<=k)[0]])

def get_data(path):
    path=Path(path)
    if not path.exists():
        path.mkdir(parents=True); subprocess.run(['git','init',str(path)],check=True)
        subprocess.run(['git','-C',str(path),'remote','add','origin',REPO],check=True)
        subprocess.run(['git','-C',str(path),'fetch','--depth','1','origin',COMMIT],check=True)
        subprocess.run(['git','-C',str(path),'checkout','--detach','FETCH_HEAD'],check=True)
    actual=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    assert actual==COMMIT,(actual,COMMIT)
    # Only deserialize the pinned, official benchmark files, not arbitrary uploads.
    dates=pd.date_range('2018-04-01','2018-09-30'); files=[path/'data'/(d.strftime('%Y-%m-%d')+'.pkl') for d in dates]
    assert all(p.is_file() for p in files),'Pinned dataset incomplete'
    hashes={p.name:sha(p) for p in files}; parts=[]
    for d,p in zip(dates,files):
        df=pd.read_pickle(p); assert (pd.to_datetime(df.TX_DATETIME).dt.normalize()==d).all(); parts.append(df[['TRANSACTION_ID','TX_DATETIME','CUSTOMER_ID','TERMINAL_ID','TX_AMOUNT','TX_FRAUD']])
    df=pd.concat(parts,ignore_index=True); assert len(df)==1754155 and df.TRANSACTION_ID.is_unique and set(df.TX_FRAUD.unique())=={0,1}
    return df,hashes

def features(df):
    # Group by entity/day. Prior-day counts and amounts exclude the entire current day.
    # No fraud labels or fraud-scenario fields are used in the features.
    df=df.copy(); dt=pd.to_datetime(df.TX_DATETIME); df['day']=(dt.dt.normalize()-pd.Timestamp('2018-04-01')).dt.days
    assert df.day.min()>=0 and df.day.max()<183
    df['block']=np.searchsorted(np.floor(np.arange(9)*183/8).astype(int)[1:],df.day,side='right')
    df['amount']=df.TX_AMOUNT.astype(float); hour=dt.dt.hour+dt.dt.minute/60+dt.dt.second/3600
    df['hour_sin']=np.sin(hour*2*np.pi/24); df['hour_cos']=np.cos(hour*2*np.pi/24);df['weekend']=(dt.dt.dayofweek>=5).astype(float)
    for idcol,prefix in [('CUSTOMER_ID','customer'),('TERMINAL_ID','terminal')]:
        g=df.groupby([idcol,'day'],sort=True).TX_AMOUNT.agg(n='size',total='sum').reset_index()
        g['prior_n']=g.groupby(idcol).n.cumsum()-g.n; g['prior_total']=g.groupby(idcol).total.cumsum()-g.total
        g[prefix+'_prior_count']=g.prior_n.astype(float);g[prefix+'_prior_mean']=g.prior_total/g.prior_n.replace(0,np.nan)
        df=df.merge(g[[idcol,'day',prefix+'_prior_count',prefix+'_prior_mean']],on=[idcol,'day'],how='left',validate='many_to_one',sort=False)
    return df

def evaluate(df,out,hashes,smoke=False):
    tests(); out=Path(out);out.mkdir(parents=True,exist_ok=True); f=features(df)
    X={b:f.loc[f.block==b,FEATURES].reset_index(drop=True) for b in range(8)}
    Y={b:f.loc[f.block==b,'TX_FRAUD'].to_numpy(dtype=np.int8) for b in range(8)}
    ids={b:f.loc[f.block==b,'TRANSACTION_ID'].to_numpy() for b in range(8)}
    assert all(set(y)=={0,1} for y in Y.values()); pi0=float(Y[3].mean()); floor=float(X[3][STRESS].isna().any(axis=1).mean()+MISSING_MARGIN); assert floor<1
    blocks=pd.DataFrame([dict(block=b,rows=len(Y[b]),fraud=int(Y[b].sum()),prevalence=Y[b].mean()) for b in range(8)])
    del f
    # Freeze every mask before fitting. Causal features reflect complete raw history;
    # missingness is a simulated scoring-table outage, not a raw-ingestion outage.
    xx={}; missing={}; masks=[]; variants={b:[0.] for b in range(8)}
    for b in range(4,8):variants[b]=[0.,.3,.5]
    for b,vs in variants.items():
        perm=np.random.default_rng(np.random.SeedSequence([STRESS_SEED,b])).permutation(len(X[b]))
        for s in vs:
            x=X[b].copy(); idx=perm[:int(np.floor(len(x)*s))];x.loc[idx,STRESS]=np.nan
            xx[b,s]=x;missing[b,s]=float(x[STRESS].isna().any(axis=1).mean());masks.append(dict(block=b,severity=s,affected_rows=len(idx),missing_rate=missing[b,s],mask_sha256=hashlib.sha256(np.sort(idx).astype('<i8').tobytes()).hexdigest()))
    scenario_sig={name:tuple(sev if start is not None and start<=b<start+duration else 0. for b in range(8)) for name,start,duration,sev in SCENARIOS}
    summary=[]; monthly=[]; logs=[]; val=[]; fits=[]; static_monitor=[]; config=dict(CONFIG)
    seeds=SEEDS if not smoke else [42]
    if smoke:config.update(n_estimators=5,min_child_samples=5,n_jobs=2)
    for seed in seeds:
        # A key fully specifies the eligible expanding training cohorts and their masks.
        # Train each unique key once per seed; evaluate all required test variants;
        # discard model after scoring. Cost is schedule fit time, not total experiment cost.
        tasks=defaultdict(set); initial=((0,0.),(1,0.),(2,0.))
        for sig in scenario_sig.values():
            for b in range(4,8):tasks[initial].add((b,sig[b]))
            for d in DELAYS:
                for t in [5,6,7]:
                    key=tuple((b,sig[b]) for b in range(t-d))
                    assert max(b for b,s in key)+1+d<=t
                    for b in range(t,8):tasks[key].add((b,sig[b]))
        q={}; cost={}
        def fit(key):
            train=pd.concat([xx[k] for k in key],ignore_index=True); y=np.concatenate([Y[b] for b,s in key]); start=time.perf_counter(); model=lgb.LGBMClassifier(**config,random_state=seed);model.fit(train,y);sec=time.perf_counter()-start
            cost[key]=sec; fits.append(dict(seed=seed,training_key=json.dumps(key),training_rows=len(y),training_fraud=int(y.sum()),fit_seconds=sec));return model
        model=fit(initial);vp=model.predict_proba(X[3])[:,1];ref=float(average_precision_score(Y[3],vp));va=float(roc_auc_score(Y[3],vp));thr=threshold_at_fpr(Y[3],vp); assert (vp[Y[3]==0]>=thr).mean()<=.05+TOL
        pos=np.flatnonzero(Y[3]==1);neg=np.flatnonzero(Y[3]==0);rng=np.random.default_rng(np.random.SeedSequence([seed,1010]));boot=[]
        for _ in range(200 if not smoke else 5):
            ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)];boot.append(roc_auc_score(Y[3][ix],vp[ix]))
        auc_floor=min(float(np.quantile(boot,.05)),va-.01);val.append(dict(seed=seed,reference_ap=ref,reference_auc=va,auc_floor=auc_floor,reference_prevalence=pi0,missing_floor=floor,threshold=thr))
        for key,targets in tasks.items():
            if key!=initial:model=fit(key)
            for b,s in sorted(targets):
                p=model.predict_proba(xx[b,s])[:,1]; q[key,b,s]=calc(Y[b],p,ids[b],thr,pi0)
            del model
        for name,sig in scenario_sig.items():
            lookup=lambda b:q[initial,b,sig[b]]
            miss=lambda b:missing[b,sig[b]]
            for b in range(4,8):static_monitor.append(dict(scenario=name,seed=seed,month=b,missing_rate=miss(b),**lookup(b)))
            for d in DELAYS:
                selected=dict(SCHEDULES)
                for pol in CONTROLLERS:
                    t,decisions=choose(pol,d,lookup,miss,ref,auc_floor,floor);selected[pol]=t
                    logs.extend(dict(scenario=name,seed=seed,delay=d,policy=pol,**row) for row in decisions)
                def schedule(t):
                    key=initial if t is None else tuple((b,sig[b]) for b in range(t-d))
                    rows=[q[initial if t is None or b<t else key,b,sig[b]] for b in range(4,8)]
                    return rows,0. if t is None else cost[key]
                cached={t:schedule(t) for t in SCHEDULES.values()}; mean={t:np.mean([r['average_precision'] for r in rows]) for t,(rows,sec) in cached.items()}; oracle=max(mean.values())
                for pol,t in selected.items():
                    rows,sec=cached[t]; summary.append(dict(scenario=name,seed=seed,delay=d,policy=pol,update_month=t,updates=int(t is not None),mean_ap=mean[t],regret=oracle-mean[t],gain_vs_static=mean[t]-mean[None],fit_seconds=sec))
                    monthly.extend(dict(scenario=name,seed=seed,delay=d,policy=pol,month=b,**r) for b,r in zip(range(4,8),rows))
        print('Finished seed',seed,'unique fits',len(tasks),flush=True)
    s=pd.DataFrame(summary); m=pd.DataFrame(monthly); d=pd.DataFrame(logs); keys=['scenario','seed','delay','policy']; assert len(s)==len(seeds)*2*13*11 and len(m)==4*len(s);assert not s.duplicated(keys).any() and not m.duplicated(keys+['month']).any(); assert (s.regret>=-TOL).all() and (s.updates<=1).all()
    u=d[d.action=='RETRAIN'];assert (u.feedback_month+1+u.delay<=u.month).all() and not u.duplicated(keys).any()
    close(s.set_index(keys).mean_ap.sort_index(),m.groupby(keys).average_precision.mean().sort_index(),'aggregate')
    agg=s.groupby(['delay','policy'])[['mean_ap','regret','gain_vs_static','updates','fit_seconds']].mean().reset_index();by_kind=s.assign(kind=s.scenario.str.split('_').str[0]).groupby(['delay','kind','policy'])[['mean_ap','regret','updates','fit_seconds']].mean().reset_index();wide=s.pivot(index=['scenario','seed','delay'],columns='policy',values='mean_ap').reset_index()
    for pol in POLICIES:
        if pol!='paar':wide['paar_minus_'+pol]=wide.paar-wide[pol]
    for name,t in [('blocks',blocks),('validation',pd.DataFrame(val)),('mask_audit',pd.DataFrame(masks)),('unique_fits',pd.DataFrame(fits)),('static_monitor_metrics',pd.DataFrame(static_monitor)),('decision_trace',d),('policy_summary',s),('monthly_metrics',m),('aggregate',agg),('by_scenario_kind',by_kind),('paired_comparisons',wide)]:t.to_csv(out/(name+'.csv'),index=False)
    manifest=dict(status='PASS_SMOKE' if smoke else 'PASS_E14',dataset='Fraud Detection Handbook simulated raw',source_commit=COMMIT,daily_sha256=hashes,block_edges=np.floor(np.arange(9)*183/8).astype(int).tolist(),features=FEATURES,stress_features=STRESS,scenarios=SCENARIOS,seeds=seeds,delays=DELAYS,policies=POLICIES,config=config,relative_ap_decline=DECLINE,missing_margin=MISSING_MARGIN,policy_paths=len(s),monthly_records=len(m),unique_fits=len(fits),reference_prevalence=pi0,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,lightgbm=lgb.__version__),scope='Independent synthetic benchmark; frozen E13 controller and thresholds except dataset-specific validation calibration; no test tuning; 22–23 day blocks; modeled label delay; no published optimizer implementation; no raw data redistributed.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));dest=out.parent/('adaptive_ai_e14_smoke.zip' if smoke else 'adaptive_ai_e14_results.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*.csv'))+[out/'manifest.json']:z.write(p,'results/'+p.name)
    print(agg.to_string(index=False));print(manifest['status'],len(s),len(m),'Archive:',dest);return dest

def run(data,out):
    df,hashes=get_data(data);return evaluate(df,out,hashes)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--out',required=True);args=parser.parse_args();run(args.data,args.out)
