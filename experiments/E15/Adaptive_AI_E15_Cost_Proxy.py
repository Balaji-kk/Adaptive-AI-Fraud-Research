"""Exploratory, archive-only CARA-inspired threshold comparators.
Not the published CARA implementation: no query-similarity cost matrix or offline optimization.
Run: python Adaptive_AI_E15_Cost_Proxy.py --e13 path/to/results --e14 path/to/results --out output
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
COSTS=[.0025,.005,.01,.02,.04]
KEY=['scenario','seed','delay']; TOL=1e-10
SCHEDULES=['static','fixed_m5','fixed_m6','fixed_m7']
POLICIES=['raw_instant','raw_cumulative','std_instant','std_cumulative']
def run(e13,e14,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];traces=[];inputs={}
    for dataset,root in [('BAF',Path(e13)),('FDH',Path(e14))]:
        names=['policy_summary.csv','monthly_metrics.csv','static_monitor_metrics.csv','validation_regeneration.csv' if dataset=='BAF' else 'validation.csv']
        inputs[dataset]={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}
        s,m,q,v=[pd.read_csv(root/n) for n in names];
        assert len(s)==858 and len(m)==3432 and len(q)==156 and not s.duplicated(KEY+['policy']).any() and not m.duplicated(KEY+['policy','month']).any() and not q.duplicated(['scenario','seed','month']).any()
        np.testing.assert_allclose(s.set_index(KEY+['policy']).mean_ap.sort_index(),m.groupby(KEY+['policy']).average_precision.mean().sort_index(),rtol=0,atol=TOL)
        assert set(s.updates)=={0,1}; refs=v.set_index('seed').reference_ap
        for (scenario,seed,delay),g in s.groupby(KEY):
            g=g.set_index('policy');assert set(SCHEDULES+['paar']).issubset(g.index)
            monitor=q[(q.scenario==scenario)&(q.seed==seed)].set_index('month'); assert set(monitor.index)=={4,5,6,7}
            ref=refs.loc[seed]
            for cost in COSTS:
                oracle=max(g.loc[p,'mean_ap']-cost*g.loc[p,'updates'] for p in SCHEDULES)
                def emit(policy,source):
                    a=g.loc[source];utility=a.mean_ap-cost*a.updates
                    assert oracle>=utility-TOL
                    rows.append(dict(dataset=dataset,scenario=scenario,seed=seed,delay=delay,cost=cost,policy=policy,selected_schedule=source,mean_ap=a.mean_ap,updates=a.updates,fit_seconds=a.fit_seconds,utility=utility,cost_regret=oracle-utility))
                for p in g.index:
                    a=g.loc[p]; source='static' if a.updates==0 else 'fixed_m'+str(int(a.update_month)); np.testing.assert_allclose(a[['mean_ap','updates','fit_seconds']].astype(float),g.loc[source,['mean_ap','updates','fit_seconds']].astype(float),rtol=0,atol=TOL);emit(p,source)
                for p in POLICIES:
                    cumulative=0.; selected='static'
                    metric='standardized_ap' if p.startswith('std') else 'average_precision'
                    for t in (5,6,7):
                        h=t-1-delay
                        if h<4:continue
                        assert h+1+delay<=t
                        deficit=max(0.,ref-monitor.loc[h,metric])/4
                        cumulative+=deficit
                        signal=cumulative if p.endswith('cumulative') else deficit
                        fire=signal>=cost
                        traces.append(dict(dataset=dataset,scenario=scenario,seed=seed,delay=delay,cost=cost,policy=p,month=t,feedback_month=h,deficit=deficit,cumulative=cumulative,signal=signal,retrain=fire))
                        if fire:selected=f'fixed_m{t}';break
                    emit(p,selected)
    r=pd.DataFrame(rows);t=pd.DataFrame(traces);assert len(r)==2*78*5*15 and not r.duplicated(['dataset']+KEY+['cost','policy']).any();assert (r.cost_regret>=-TOL).all()
    a=r.groupby(['dataset','delay','cost','policy'])[['mean_ap','updates','fit_seconds','utility','cost_regret']].mean().reset_index()
    r.to_csv(out/'path_results.csv',index=False);t.to_csv(out/'decision_trace.csv',index=False);a.to_csv(out/'aggregate.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(status='PASS_E15_PROXY',path_rows=len(r),decision_rows=len(t),cost_grid=COSTS,inputs=inputs,scope='Post-hoc cost sensitivity; CARA-inspired AP-deficit proxies only; no faithful CARA replication, new fits, or tuning; equal-weight four-block AP minus cost per update. Costs are hypothetical, not dollars.'),indent=2))
    print(a[(a.cost==.005)&a.policy.isin(['paar','static','fixed_m5','raw_cumulative','std_cumulative'])].to_string(index=False));print('PASS_E15_PROXY',len(r),len(t))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--e13',required=True);p.add_argument('--e14',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.e13,a.e14,a.out)
