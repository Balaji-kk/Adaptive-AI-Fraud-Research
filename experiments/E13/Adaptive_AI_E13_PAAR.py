"""E13: exploratory PAAR decision replay using E11 cached one-update paths.
Re-fit only three initial BAF models. Stop if regenerated static metrics differ.
No test-outcome-based threshold tuning; E14 is needed for independent validation.
"""
import argparse, hashlib, io, json, math, platform, time, zipfile
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

DIGEST = '7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809'
TOL=1e-10
DECLINE=.10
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
    if not np.allclose(a,b,rtol=0,atol=TOL,equal_nan=False):
        raise RuntimeError(f'{context}: mismatch (max abs error {np.max(np.abs(np.asarray(a)-np.asarray(b)))}) — do not reuse E11 cached paths until resolved')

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

def read_archive(path):
    z=zipfile.ZipFile(path)
    assert z.testzip() is None,'Corrupt ZIP'
    prefix='results/E11/' if 'results/E11/manifest.json' in z.namelist() else 'results/'
    def read(n):return z.read(prefix+n)
    man=json.loads(read('manifest.json'))
    tables={k:pd.read_csv(io.BytesIO(read(k+'.csv'))) for k in ['monthly_metrics','validation_metrics','mask_audit','policy_summary']}
    return man,tables

def run(baf,archive,out):
    tests(); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    man,a=read_archive(archive)
    assert man['dataset_sha256']==DIGEST and sha(baf)==DIGEST,'Wrong BAF dataset version'
    seeds=man['seeds']; delays=man['delays']; scenarios=man['scenarios']; cols=man['stress_features']; floor=man['missing_floor']; config=man['config']
    assert seeds==[42,123,2026] and delays==[0,1] and len(scenarios)==13
    df=pd.read_csv(baf); assert df.shape==(1000000,32) and df.fraud_bool.sum()==11029 and set(df.month)==set(range(8))
    features=[c for c in df if c not in ['fraud_bool','month','row_id','device_fraud_count']]
    X={m:df.loc[df.month==m,features].reset_index(drop=True) for m in range(8)}
    Y={m:df.loc[df.month==m,'fraud_bool'].to_numpy(dtype=np.int8) for m in range(8)}
    ids={m:df.index[df.month==m].to_numpy() for m in range(8)}; del df
    pi0=float(Y[3].mean()); close(pi0,1392/150936,'reference prevalence')
    v=a['validation_metrics'].set_index('seed',verify_integrity=True)
    archived=a['monthly_metrics'].set_index(['scenario','seed','delay','policy','month'],verify_integrity=True)
    archived_s=a['policy_summary'].set_index(['scenario','seed','delay','policy'],verify_integrity=True)
    masks=a['mask_audit'].set_index(['scenario','month'],verify_integrity=True)
    assert len(archived)==2184 and len(archived_s)==546 and len(masks)==52
    train=pd.concat([X[m] for m in (0,1,2)],ignore_index=True); ytrain=np.concatenate([Y[m] for m in (0,1,2)])
    categories={c:sorted(train[c].dropna().unique().tolist()) for c in train.select_dtypes(include=['object','string','category']).columns}
    def transform(x):
        x=x.copy()
        for c,levels in categories.items():x[c]=pd.Categorical(x[c],categories=levels)
        return x
    train=transform(train); models={}; val=[]
    for seed in seeds:
        start=time.perf_counter(); model=lgb.LGBMClassifier(**config,random_state=seed); model.fit(train,ytrain); models[seed]=model
        vp=model.predict_proba(transform(X[3]))[:,1]; raw=average_precision_score(Y[3],vp); auc=roc_auc_score(Y[3],vp)
        close([raw,auc],[v.loc[seed,'reference_ap'],v.loc[seed,'reference_auc']],f'validation seed {seed}')
        close(standardized_ap(Y[3],vp,pi0),raw,'validation standardization')
        val.append(dict(seed=seed,reference_ap=raw,reference_auc=auc,initial_fit_seconds=time.perf_counter()-start))
    del train
    close(X[3][cols].isna().any(axis=1).mean()+man['missing_margin'],floor,'missingness threshold')
    static_rows=[]; logs=[]; summary=[]; monthly=[]; verified=0; reconstructed=0
    for scenario,onset,duration,severity in scenarios:
        xs={}; missing={}
        for m in range(4,8):
            x=X[m].copy(); idx=(np.random.default_rng(np.random.SeedSequence([man['stress_seed'],m])).permutation(len(x))[:int(np.floor(len(x)*severity))] if onset is not None and onset<=m<onset+duration else np.array([],dtype=int))
            for c in cols:
                if len(idx): x[c]=x[c].astype(float); x.loc[idx,c]=np.nan
            digest=hashlib.sha256(np.sort(idx).astype('<i8').tobytes()).hexdigest(); expected=masks.loc[(scenario,m)]
            assert digest==expected.mask_sha256 and len(idx)==expected.affected_rows
            missing[m]=float(x[cols].isna().any(axis=1).mean()); close(missing[m],expected.observed_missing_rate,'mask missing rate')
            xs[m]=transform(x)
        for seed in seeds:
            q={m:calc(Y[m],models[seed].predict_proba(xs[m])[:,1],ids[m],v.loc[seed,'threshold'],pi0) for m in range(4,8)}
            for m in range(4,8):static_rows.append(dict(scenario=scenario,seed=seed,month=m,**q[m],missing_rate=missing[m]))
            for delay in delays:
                for m in range(4,8):
                    old=archived.loc[(scenario,seed,delay,'static',m)]
                    close([q[m][k] for k in METRICS],old[METRICS].to_numpy(dtype=float),f'{scenario}/{seed}/{delay}/{m} static'); verified+=6
                selected=dict(SCHEDULES)
                for pol in CONTROLLERS:
                    t,decisions=choose(pol,delay,q.__getitem__,missing.__getitem__,v.loc[seed,'reference_ap'],v.loc[seed,'auc_floor'],floor)
                    selected[pol]=t
                    logs.extend(dict(scenario=scenario,seed=seed,delay=delay,policy=pol,**row) for row in decisions)
                    if pol in ['ap_trigger','auc_trigger','availability_ready']:
                        prior=archived_s.loc[(scenario,seed,delay,pol),'update_month']; assert (pd.isna(prior) and t is None) or prior==t, (scenario,seed,delay,pol,prior,t); reconstructed+=1
                # This is the retrospective outcome evaluation, after all policy decisions are fixed.
                scores={pol:float(archived_s.loc[(scenario,seed,delay,pol),'mean_ap']) for pol in SCHEDULES}
                oracle=max(scores.values())
                for pol,t in selected.items():
                    chosen='static' if t is None else f'fixed_m{t}'
                    record=archived_s.loc[(scenario,seed,delay,chosen)]
                    rows=archived.loc[(scenario,seed,delay,chosen)].reset_index()
                    assert set(rows.month)=={4,5,6,7}
                    close(rows.average_precision.mean(),record.mean_ap,'cached aggregate AP')
                    assert int(record.updates)==int(t is not None)
                    summary.append(dict(scenario=scenario,seed=seed,delay=delay,policy=pol,selected_schedule=chosen,update_month=t,updates=int(t is not None),mean_ap=record.mean_ap,regret=oracle-record.mean_ap,gain_vs_static=record.mean_ap-scores['static'],fit_seconds=record.fit_seconds))
                    for row in rows.to_dict('records'):
                        monthly.append(dict(scenario=scenario,seed=seed,delay=delay,policy=pol,selected_schedule=chosen,month=row['month'],**{k:row[k] for k in METRICS}))
        print('Verified and replayed',scenario,flush=True)
    s=pd.DataFrame(summary); ml=pd.DataFrame(monthly); decision=pd.DataFrame(logs)
    assert len(s)==78*len(POLICIES) and len(ml)==4*len(s) and verified==78*4*6 and reconstructed==234
    assert not s.duplicated(['scenario','seed','delay','policy']).any() and not ml.duplicated(['scenario','seed','delay','policy','month']).any()
    assert (s.regret>=-TOL).all() and (s.updates<=1).all()
    for r in decision[decision.action=='RETRAIN'].itertuples():assert r.feedback_month+1+r.delay<=r.month
    agg=s.groupby(['delay','policy'])[['mean_ap','regret','gain_vs_static','updates','fit_seconds']].mean().reset_index()
    by_kind=s.assign(kind=s.scenario.str.split('_').str[0]).groupby(['delay','kind','policy'])[['mean_ap','regret','updates','fit_seconds']].mean().reset_index()
    wide=s.pivot(index=['scenario','seed','delay'],columns='policy',values='mean_ap').reset_index()
    for p in POLICIES:
        if p!='paar':wide['paar_minus_'+p]=wide.paar-wide[p]
    for name,table in [('validation_regeneration',pd.DataFrame(val)),('static_monitor_metrics',pd.DataFrame(static_rows)),('decision_trace',decision),('policy_summary',s),('monthly_metrics',ml),('aggregate',agg),('by_scenario_kind',by_kind),('paired_comparisons',wide)]:table.to_csv(out/(name+'.csv'),index=False)
    manifest=dict(status='PASS_E13_REPLAY',scope='Exploratory controller and ablation replay on E11 scenarios and cached outcomes; three initial models regenerated, no new post-update fits; not independent validation',dataset_sha256=DIGEST,e11_archive_sha256=sha(archive),reference_prevalence=pi0,relative_ap_decline=DECLINE,missing_floor=floor,controller='first eligible standardized AP decline AND same missingness regime as current batch, one update maximum',policies=POLICIES,scenario_seed_delay_paths=78,policy_paths=len(s),monthly_records=len(ml),static_metric_comparisons=verified,original_decisions_reconstructed=reconstructed,absolute_tolerance=TOL,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,lightgbm=lgb.__version__),limitations=['Same synthetic BAF benchmark and months as E11/E12; post-hoc exploratory','Cached post-update metrics not independently re-fitted or verified at raw-score level','Missingness regime match is a heuristic, not a guarantee of persistence or retraining benefit','No claim of superiority over published cost-aware algorithms; literature baselines and independent dataset validation remain pending'])
    (out/'e13_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    (out/'test_log.txt').write_text('PASS: standardized AP fixtures, policy decisions, eligibility, budget, BAF digest, 52 mask digests, validation reference metrics, 1872 static metric comparisons and 234 original controller decisions, cached aggregate consistency.\n')
    dest=out.parent/'adaptive_ai_e13_results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():z.write(p,'results/'+p.name)
    print(agg.to_string(index=False)); print('PASS_E13_REPLAY',len(s),'policy paths;',len(ml),'monthly records'); print('Archive:',dest)
    return dest

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--baf',required=True); parser.add_argument('--e11',required=True); parser.add_argument('--out',required=True); args=parser.parse_args(); run(args.baf,args.e11,args.out)
