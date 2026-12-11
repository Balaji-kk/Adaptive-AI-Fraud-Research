"""E12: exploratory prevalence-standardized AP and first-trigger replay.
No model training. Requires original E10 results and all 168 prediction files.
"""
import argparse, hashlib, itertools, json, platform, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEYS=['severity','seed','delay','policy','month']
MONTHS=[4,5,6,7]
# Original E01-E08 results/monthly_fraud_distribution.csv, month 3.
REF_N,REF_POS=150936,1392
PI0=REF_POS/REF_N
TOLS=[.05,.10,.15] # .10 primary, others exploratory sensitivity
PRIORS=[.005,.01,.02]
ATOL=1e-10

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def curve(y,s):
    assert y.ndim==s.ndim==1 and y.shape==s.shape and np.isfinite(s).all()
    assert set(np.unique(y))=={0,1}
    ix=np.argsort(-s,kind='stable'); ordered=y[ix]; scores=s[ix]
    ends=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(y)-1]
    tp=np.cumsum(ordered,dtype=np.int64)[ends]; fp=ends+1-tp
    tpr=tp/tp[-1]; fpr=fp/fp[-1]; dr=np.diff(np.r_[0.,tpr])
    auc=float(np.sum(np.diff(np.r_[0.,fpr])*(np.r_[0.,tpr][:-1]+tpr)/2))
    return tpr,fpr,dr,auc

def ap_at_prior(tpr,fpr,dr,pi):
    assert 0<pi<1
    num=pi*tpr; den=num+(1-pi)*fpr
    return float(np.dot(dr,np.divide(num,den,out=np.ones_like(num),where=den>0)))

def compute(y,s):
    tpr,fpr,dr,auc=curve(y,s); pi=float(y.mean())
    raw=ap_at_prior(tpr,fpr,dr,pi); adj=ap_at_prior(tpr,fpr,dr,PI0)
    w=np.where(y==1,PI0/pi,(1-PI0)/(1-pi))
    error=abs(adj-average_precision_score(y,s,sample_weight=w)); assert error<=ATOL
    return dict(prevalence=pi,raw_ap=raw,standardized_ap=adj,roc_auc=auc,prevalence_component=raw-adj,weighted_ap_error=error,**{f'ap_prior_{int(p*10000):04d}bp':ap_at_prior(tpr,fpr,dr,p) for p in PRIORS})

def test():
    y=np.array([0,1,0,1,0,0,1,0],dtype=np.int8)
    for s in [np.array([.5,.5,.3,.3,.2,.1,.1,.1]),y.astype(float),1.-y,np.ones(len(y))]:
        tpr,fpr,dr,auc=curve(y,s)
        assert abs(auc-roc_auc_score(y,s))<=ATOL
        for p in [y.mean(),PI0,*PRIORS,.5]:
            w=np.where(y==1,p/y.mean(),(1-p)/(1-y.mean()))
            assert abs(ap_at_prior(tpr,fpr,dr,p)-average_precision_score(y,s,sample_weight=w))<=ATOL
            assert abs(auc-roc_auc_score(y,s,sample_weight=w))<=ATOL
    assert abs(compute(y,np.ones(len(y)))['standardized_ap']-PI0)<=ATOL
    return 'PASS: ties, perfect/reversed/constant scores, weighted AP equivalence and ROC-AUC invariance'

def run(predictions,results,output,verification_report=None):
    predictions,results,output=map(Path,(predictions,results,output)); output.mkdir(parents=True,exist_ok=True)
    tests=test(); print(tests,flush=True)
    mf=results/'experiment_manifest.json'; metf=results/'monthly_metrics.csv'; vf=results/'validation_metrics.csv'; df=results/'decision_log.csv'
    cfg=json.loads(mf.read_text()); original=pd.read_csv(metf); val=pd.read_csv(vf).set_index('seed'); decisions=pd.read_csv(df)
    expected=set(itertools.product(cfg['severities'],cfg['seeds'],cfg['delays'],cfg['policies'],MONTHS))
    for a in (original,decisions):
        assert len(a)==len(expected)==672 and not a.duplicated(KEYS).any() and set(a[KEYS].itertuples(index=False,name=None))==expected
    lp=predictions/'evaluation_labels_and_ids.npz'
    hashes={'label_file_sha256':sha(lp),'monthly_metrics_sha256':sha(metf),'validation_metrics_sha256':sha(vf),'manifest_sha256':sha(mf)}
    verified=None
    if verification_report is not None:
        rep=json.loads(Path(verification_report).read_text()); assert rep['status']=='PASS_FULL' and rep['files_verified']==168
        for k,h in hashes.items(): assert rep[k]==h,('input hash mismatch',k)
        verified={r['file']:r['sha256'] for r in rep['file_reports']}; assert len(verified)==168
    with np.load(lp,allow_pickle=False) as a:
        labels={m:a[f'm{m}_label'] for m in MONTHS}; ids={m:a[f'm{m}_id'] for m in MONTHS}
    assert all(labels[m].shape==ids[m].shape for m in MONTHS)
    assert len(np.unique(np.concatenate(list(ids.values()))))==sum(map(len,ids.values()))
    groups=list(original.groupby(KEYS[:-1],sort=True)); names={f's{k[0]:.1f}_seed{k[1]}_d{k[2]}_{k[3]}.npz' for k,_ in groups}
    assert len(groups)==168 and {p.name for p in predictions.glob('s*_seed*.npz')}==names
    if verified is not None: assert set(verified)==names
    rows=[]; cache={}; files=[]; rawerr=aucerr=0.
    for i,(k,g) in enumerate(groups,1):
        sev,seed,delay,policy=k; name=f's{sev:.1f}_seed{seed}_d{delay}_{policy}.npz'; f=predictions/name; h=sha(f)
        if verified is not None: assert h==verified[name],('prediction hash mismatch',name)
        if h not in cache:
            with np.load(f,allow_pickle=False) as a:
                assert set(a.files)=={f'm{m}_score' for m in MONTHS}
                cache[h]={m:compute(labels[m],a[f'm{m}_score']) for m in MONTHS}
        for x in g.itertuples():
            m=int(x.month); y=labels[m]; v=cache[h][m]
            assert len(y)==x.applications and int(y.sum())==x.fraud_cases
            e=abs(v['raw_ap']-x.average_precision); ae=abs(v['roc_auc']-x.roc_auc)
            assert e<=ATOL and ae<=ATOL,(name,m,e,ae); rawerr=max(rawerr,e); aucerr=max(aucerr,ae)
            ref=float(val.loc[seed,'reference_ap']); ra=float(val.loc[seed,'reference_auc'])
            assert abs((v['raw_ap']-ref)-((v['standardized_ap']-ref)+v['prevalence_component']))<=ATOL
            rows.append(dict(zip(KEYS,[*k,m]))|dict(model_version=x.model_version,applications=len(y),fraud_cases=int(y.sum()),reference_ap=ref,reference_auc=ra,raw_ap_change=v['raw_ap']-ref,standardized_ap_change=v['standardized_ap']-ref,auc_change=v['roc_auc']-ra,**v))
        files.append(dict(file=name,sha256=h))
        if i%28==0 or i==168: print(f'Processed {i}/168 files ({len(cache)} distinct hashes)',flush=True)
    monthly=pd.DataFrame(rows).sort_values(KEYS); assert len(monthly)==672 and set(monthly[KEYS].itertuples(index=False,name=None))==expected
    monthly.to_csv(output/'monthly_prevalence_metrics.csv',index=False)
    static=monthly[monthly.policy=='static']; assert len(static)==96 and static.model_version.eq(0).all()
    first=[]; events=[]; recon=0
    for (sev,seed,delay),g in static.groupby(['severity','seed','delay']):
        indexed=g.set_index('month')
        for tol in TOLS:
            fires={'raw_ap':None,'standardized_ap':None,'roc_auc':None}
            for t in MONTHS:
                m=t-1-delay
                if m<4: continue
                x=indexed.loc[m]; floor=(1-tol)*x.reference_ap; af=val.loc[seed,'auc_floor']
                flags={'raw_ap':bool(x.raw_ap<floor),'standardized_ap':bool(x.standardized_ap<floor),'roc_auc':bool(x.roc_auc<af)}
                for pol,flag in flags.items():
                    if flag and fires[pol] is None: fires[pol]=t
                events.append(dict(severity=sev,seed=seed,delay=delay,tolerance=tol,decision_month=t,feedback_month=m,prevalence=x.prevalence,reference_prevalence=PI0,raw_ap=x.raw_ap,standardized_ap=x.standardized_ap,ap_floor=floor,roc_auc=x.roc_auc,auc_floor=af,raw_ap_flag=flags['raw_ap'],standardized_ap_flag=flags['standardized_ap'],auc_flag=flags['roc_auc'],raw_masks_standardized=flags['standardized_ap'] and not flags['raw_ap']))
            first.append(dict(severity=sev,seed=seed,delay=delay,tolerance=tol,raw_ap_first=fires['raw_ap'],standardized_ap_first=fires['standardized_ap'],roc_auc_first=fires['roc_auc']))
            if tol==.10:
                for metric,policy in [('raw_ap','budget_adaptive10'),('roc_auc','budget_auc')]:
                    a=decisions[(decisions.severity==sev)&(decisions.seed==seed)&(decisions.delay==delay)&(decisions.policy==policy)&(decisions.action=='RETRAIN')].month
                    assert (int(a.min()) if len(a) else None)==fires[metric],(sev,seed,delay,metric); recon+=1
    first=pd.DataFrame(first); events=pd.DataFrame(events); assert len(first)==72 and len(events)==180 and recon==48
    first.to_csv(output/'first_trigger_replay.csv',index=False); events.to_csv(output/'eligible_feedback_events.csv',index=False)
    clean=static[static.severity==0][['seed','delay','month','raw_ap','standardized_ap','roc_auc']].rename(columns={k:k+'_clean' for k in ['raw_ap','standardized_ap','roc_auc']})
    paired=static.merge(clean,on=['seed','delay','month'],validate='many_to_one')
    for k in ['raw_ap','standardized_ap','roc_auc']: paired[k+'_vs_clean']=paired[k]-paired[k+'_clean']
    paired.to_csv(output/'paired_stress_vs_clean.csv',index=False)
    agg=static.groupby(['severity','month'])[['prevalence','raw_ap','standardized_ap','roc_auc','prevalence_component','raw_ap_change','standardized_ap_change']].mean().reset_index(); agg.to_csv(output/'static_monthly_summary.csv',index=False)
    summary=[]
    for (tol,sev,delay),g in first.groupby(['tolerance','severity','delay']):
        ev=events[(events.tolerance==tol)&(events.severity==sev)&(events.delay==delay)]
        summary.append(dict(tolerance=tol,severity=sev,delay=delay,paths=len(g),raw_ap_paths_triggered=g.raw_ap_first.notna().sum(),standardized_ap_paths_triggered=g.standardized_ap_first.notna().sum(),roc_auc_paths_triggered=g.roc_auc_first.notna().sum(),eligible_feedback_events=len(ev),masked_flags=int(ev.raw_masks_standardized.sum())))
    summary=pd.DataFrame(summary); summary.to_csv(output/'trigger_summary.csv',index=False)
    monthly.groupby(['severity','delay','policy'])[['raw_ap','standardized_ap','roc_auc']].mean().reset_index().to_csv(output/'existing_policy_summary_m4_m7.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.8))
    for sev,g in agg.groupby('severity'): ax.plot(g.month,g.standardized_ap,marker='o',label=f'Standardized, {sev:.0%} missing')
    g=agg[agg.severity==0]; ax.plot(g.month,g.raw_ap,'k--o',label='Raw AP, clean'); ax.axhline(val.reference_ap.mean(),color='grey',linestyle=':',label='M3 reference AP (mean)')
    ax.set(xlabel='Evaluation month',ylabel='Average precision',xticks=MONTHS); ax.legend(fontsize=8);fig.tight_layout();fig.savefig(output/'static_standardized_ap.png',dpi=180);plt.close(fig)
    primary=summary[summary.tolerance==.10]; fig,ax=plt.subplots(figsize=(9,4.8)); xx=np.arange(len(primary)); width=.25
    for j,(k,label) in enumerate([('raw_ap_paths_triggered','Raw AP'),('standardized_ap_paths_triggered','Standardized AP'),('roc_auc_paths_triggered','ROC-AUC')]): ax.bar(xx+(j-1)*width,primary[k],width,label=label)
    ax.set(xticks=xx,xticklabels=[f'{r.severity:.0%}\nd={r.delay}' for r in primary.itertuples()],ylabel='Paths with a first trigger (of 3 seeds)',ylim=(0,3.3));ax.legend();fig.tight_layout();fig.savefig(output/'primary_first_trigger_counts.png',dpi=180);plt.close(fig)
    p=first[first.tolerance==.10]; ev=events[events.tolerance==.10]
    manifest=dict(status='PASS_E12',protocol='Exploratory fixed-score prevalence standardization and first-trigger replay; no retraining',reference_prevalence=PI0,reference_month=3,reference_applications=REF_N,reference_fraud_cases=REF_POS,reference_source='E01-E08 results/monthly_fraud_distribution.csv, M3; E10 validation reference AP',files_verified=len(files),unique_file_hashes=len(cache),monthly_records=len(monthly),original_raw_ap_auc_comparisons=len(monthly)*2,max_raw_ap_error=rawerr,max_auc_error=aucerr,max_weighted_ap_error=float(monthly.weighted_ap_error.max()),prior_verification_hashes_checked=verified is not None,input_hashes=hashes,prediction_files=files,primary_tolerance=.10,sensitivity_tolerances=TOLS,prior_grid=PRIORS,primary_static_paths=len(p),primary_eligible_feedback_events=len(ev),primary_raw_ap_first_triggers=int(p.raw_ap_first.notna().sum()),primary_standardized_ap_first_triggers=int(p.standardized_ap_first.notna().sum()),primary_auc_first_triggers=int(p.roc_auc_first.notna().sum()),primary_masked_flags=int(ev.raw_masks_standardized.sum()),primary_original_trigger_reconstructions=recon,unit_tests=tests,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,limitations=['E10 months and scores already examined; exploratory, not independent confirmation.','M3 scores not exported; archived AP at its own observed prevalence is the reference.','Fixed-score standardization is arithmetic, not causal evidence of label shift or concept drift.','First trigger only; no post-trigger scores, utility, or savings estimated for the new policy.','Shared observations across seeds, scenarios, delays; descriptive counts, not independent replicates.','AP and AUC thresholds not matched for false-alarm rates.'])
    (output/'e12_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'test_log.txt').write_text(tests+'\nPASS: complete key grid, input hash checks (if report supplied), raw AP/AUC agreement, 48 archived first-trigger reconstructions.\n')
    lines=['# E12 results (exploratory)','',f'M3 prevalence {PI0:.8f} ({REF_POS}/{REF_N}). {len(monthly)} monthly records processed.','',f'Primary first triggers across 24 static paths: raw AP {manifest["primary_raw_ap_first_triggers"]}, standardized AP {manifest["primary_standardized_ap_first_triggers"]}, ROC-AUC {manifest["primary_auc_first_triggers"]}.',f'Masked flags (standardized below threshold but raw not) across {len(ev)} eligible feedback events: {manifest["primary_masked_flags"]}.','', 'Monitoring evidence only; no retraining outcome claims.','', '```',primary.to_string(index=False),'```']
    (output/'experiment_summary.md').write_text('\n'.join(lines)+'\n')
    zp=output.parent/'adaptive_ai_e12_results.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(output.iterdir()):
            if f.is_file(): z.write(f,'results/'+f.name)
    print('PASS_E12',len(monthly),'monthly records;',len(p),'primary static paths; results:',zp,flush=True); print('\n'.join(lines[:8]),flush=True)
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--predictions',required=True,type=Path);p.add_argument('--results',required=True,type=Path);p.add_argument('--output',default=Path('adaptive_ai_e12_results'),type=Path);p.add_argument('--verification-report',type=Path);a=p.parse_args();run(a.predictions,a.results,a.output,a.verification_report)
