"""Recompute six metrics from exported E10 scores. No training, no raw Base.csv required.
Default requires all 168 paths. --allow-partial is explicitly a spot check only.
"""
import argparse, hashlib, json, math, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS=['average_precision','roc_auc','precision','recall','false_positive_rate','recall_at_top_1_percent']
KEYS=['severity','seed','delay','policy']
ATOL=1e-10

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def verify(predictions, results, output, allow_partial=False):
    predictions,results,output=map(Path,(predictions,results,output))
    metrics=pd.read_csv(results/'monthly_metrics.csv'); val=pd.read_csv(results/'validation_metrics.csv').set_index('seed')
    manifest=json.loads((results/'experiment_manifest.json').read_text())
    assert len(metrics)==672 and not metrics.duplicated(KEYS+['month']).any()
    assert metrics.groupby(KEYS).size().eq(4).all() and len(metrics.groupby(KEYS))==168
    import itertools
    grid=set(itertools.product(manifest['severities'],manifest['seeds'],manifest['delays'],manifest['policies'],range(4,8)))
    assert set(metrics[KEYS+['month']].itertuples(index=False,name=None))==grid
    expected={f's{sev:.1f}_seed{seed}_d{delay}_{policy}.npz':rows for (sev,seed,delay,policy),rows in metrics.groupby(KEYS)}
    present={f.name for f in predictions.glob('s*.npz')}; missing=sorted(set(expected)-present); unexpected=sorted(present-set(expected))
    if unexpected: raise ValueError(f'Unexpected prediction files: {unexpected}')
    if missing and not allow_partial: raise FileNotFoundError(f'{len(missing)} missing prediction files; first missing: {missing[:5]}')
    if not present: raise ValueError('No prediction files found')
    label_path=predictions/'evaluation_labels_and_ids.npz'; reports=[]; count=0
    with np.load(label_path,allow_pickle=False) as labels:
        for i,name in enumerate(sorted(present),1):
            file=predictions/name; rows=expected[name]; maxerr=0.
            with np.load(file,allow_pickle=False) as scores:
                for x in rows.itertuples():
                    m=x.month; y=labels[f'm{m}_label']; ids=labels[f'm{m}_id']; score=scores[f'm{m}_score']
                    assert y.shape==score.shape==ids.shape and np.isfinite(score).all() and len(y)==x.applications and int(y.sum())==x.fraud_cases,(name,m,'shape or labels')
                    assert set(np.unique(y))=={0,1} and len(np.unique(ids))==len(ids),(name,m,'labels or IDs')
                    pred=score>=val.loc[x.seed,'threshold']; pos=y==1; neg=~pos; tp=int((pred&pos).sum()); fp=int((pred&neg).sum()); ix=np.lexsort((ids,-score))[:math.ceil(.01*len(y))]
                    actual=np.array([average_precision_score(y,score),roc_auc_score(y,score),tp/int(pred.sum()) if pred.any() else 0.,tp/int(pos.sum()),fp/int(neg.sum()),y[ix].sum()/pos.sum()])
                    archived=np.array([getattr(x,k) for k in METRICS]); errors=np.abs(actual-archived)
                    if not np.allclose(actual,archived,rtol=0,atol=ATOL): raise AssertionError((name,m,dict(zip(METRICS,errors.tolist()))))
                    maxerr=max(maxerr,float(errors.max()));count+=1
            reports.append({'file':name,'sha256':sha256(file),'monthly_records':4,'max_absolute_metric_error':maxerr})
            if i%10==0 or i==len(present): print(f'Verified {i}/{len(present)} files',flush=True)
    result={'status':'PASS_FULL' if not missing and count==672 else 'PASS_PARTIAL','files_verified':len(present),'files_expected':168,'monthly_records_verified':count,'monthly_records_expected':672,'metric_comparisons':count*len(METRICS),'metrics':METRICS,'absolute_tolerance':ATOL,'missing_files':missing,'label_file_sha256':sha256(label_path),'monthly_metrics_sha256':sha256(results/'monthly_metrics.csv'),'validation_metrics_sha256':sha256(results/'validation_metrics.csv'),'manifest_sha256':sha256(results/'experiment_manifest.json'),'recorded_dataset_sha256':manifest['dataset_sha256'],'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'file_reports':reports,'scope':'Recompute scores-to-metrics only; not independent model fitting, original dataset authentication, or upstream feature-provenance validation.'}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['status'],f'{count}/672 monthly records; {result["metric_comparisons"]} metric comparisons. Report: {output}')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('predictions',type=Path);parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent.parent/'results/E10');parser.add_argument('--output',type=Path,default=Path('e10_prediction_verification.json'));parser.add_argument('--allow-partial',action='store_true');args=parser.parse_args()
    verify(args.predictions,args.results,args.output,args.allow_partial)
