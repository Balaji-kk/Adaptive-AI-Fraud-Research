"""Optional independent AP/AUC/threshold metric recomputation from the E10 NPZ exports.
Usage: python verify_e10_predictions.py /path/to/adaptive_ai_e10_predictions
Not run against the full prediction arrays during manuscript preparation.
"""
import sys,math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
p=Path(sys.argv[1]);r=Path(__file__).resolve().parent.parent/'results/E10'
met=pd.read_csv(r/'monthly_metrics.csv');val=pd.read_csv(r/'validation_metrics.csv').set_index('seed');labels=np.load(p/'evaluation_labels_and_ids.npz',allow_pickle=False)
keys=['severity','seed','delay','policy'];n=0
for k,rows in met.groupby(keys):
    sev,seed,delay,policy=k;f=p/f's{sev:.1f}_seed{seed}_d{delay}_{policy}.npz'
    with np.load(f,allow_pickle=False) as scores:
        for x in rows.itertuples():
            m=x.month;y=labels[f'm{m}_label'];ids=labels[f'm{m}_id'];s=scores[f'm{m}_score'];assert y.shape==s.shape==ids.shape and np.isfinite(s).all() and len(y)==x.applications and int(y.sum())==x.fraud_cases
            pred=s>=val.loc[seed,'threshold'];pos=y==1;neg=~pos;tp=int((pred&pos).sum());fp=int((pred&neg).sum());ix=np.lexsort((ids,-s))[:math.ceil(.01*len(y))]
            got=[average_precision_score(y,s),roc_auc_score(y,s),tp/int(pred.sum()) if pred.any() else 0.,tp/int(pos.sum()),fp/int(neg.sum()),y[ix].sum()/pos.sum()]
            exp=[x.average_precision,x.roc_auc,x.precision,x.recall,x.false_positive_rate,x.recall_at_top_1_percent]
            assert np.allclose(got,exp,rtol=0,atol=1e-10),(k,m,got,exp);n+=1
assert n==672
print(f'PASS {n} monthly records across 168 files; six metrics recomputed from predictions')
