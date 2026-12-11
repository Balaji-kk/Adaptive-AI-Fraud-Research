"""Verify archive coverage, policy decisions and derived cost results. No raw model fitting."""
import argparse,json,hashlib,tempfile,importlib.util
from pathlib import Path
import numpy as np,pandas as pd

def audit(root):
    root=Path(root); r=root/'results';e=lambda n:r/f'E{n}'
    z=json.loads((e(12)/'e12_manifest.json').read_text()); v=json.loads((root/'validation/e10_prediction_verification.json').read_text()); assert z['status']=='PASS_E12' and z['files_verified']==168 and z['monthly_records']==672 and z['original_raw_ap_auc_comparisons']==1344
    assert {a['file']:a['sha256'] for a in z['prediction_files']}=={a['file']:a['sha256'] for a in v['file_reports']}
    t=pd.read_csv(e(12)/'first_trigger_replay.csv'); t=t[t.tolerance==.1];assert len(t)==24 and [t[c].notna().sum() for c in ['raw_ap_first','standardized_ap_first','roc_auc_first']]==[0,17,24]
    q=pd.read_csv(e(12)/'eligible_feedback_events.csv'); q=q[q.tolerance==.1];assert len(q)==60 and q.raw_masks_standardized.sum()==22 and (q.feedback_month+1+q.delay==q.decision_month).all()
    assert np.array_equal(q.raw_ap_flag,q.raw_ap<q.ap_floor) and np.array_equal(q.standardized_ap_flag,q.standardized_ap<q.ap_floor) and np.array_equal(q.auc_flag,q.roc_auc<q.auc_floor)
    print('PASS E12: 168 hashes, 672 metric rows reported, 24 primary paths, 60 feedback events, 22 masked flags')
    keys=['scenario','seed','delay','policy']; metrics=['mean_ap','regret','gain_vs_static','updates','fit_seconds']
    for n in [13,14]:
        s=pd.read_csv(e(n)/'policy_summary.csv');m=pd.read_csv(e(n)/'monthly_metrics.csv');d=pd.read_csv(e(n)/'decision_trace.csv');q=pd.read_csv(e(n)/'static_monitor_metrics.csv').set_index(['scenario','seed','month']);a=pd.read_csv(e(n)/'aggregate.csv');assert len(s)==858 and len(m)==3432 and len(d)==1638 and len(q)==156 and not s.duplicated(keys).any() and not m.duplicated(keys+['month']).any()
        np.testing.assert_allclose(s.set_index(keys).mean_ap.sort_index(),m.groupby(keys).average_precision.mean().sort_index(),atol=1e-10,rtol=0)
        np.testing.assert_allclose(a.set_index(['delay','policy'])[metrics].sort_index(),s.groupby(['delay','policy'])[metrics].mean().sort_index(),atol=1e-10,rtol=0)
        if n==13:
            cal=pd.read_csv(e(11)/'validation_metrics.csv').set_index('seed'); floor=.1
        else:
            cal=pd.read_csv(e(14)/'validation.csv').set_index('seed'); floor=float(cal.missing_floor.iloc[0]); blocks=pd.read_csv(e(14)/'blocks.csv'); assert blocks.rows.sum()==1754155 and blocks.fraud.sum()==14681
            assert len(pd.read_csv(e(14)/'unique_fits.csv'))==69
        sidx=s.set_index(keys)
        for k,g in d.groupby(keys):
            scenario,seed,delay,p=k; chosen=None; assert list(g.month)==[5,6,7]
            for row in g.itertuples():
                t=row.month;h=t-1-delay
                if h<4:assert row.action=='RETAIN' and row.reason=='no_new_mature_feedback';continue
                assert row.feedback_month==h
                if chosen is not None:assert row.action=='RETAIN' and row.reason=='budget_exhausted';continue
                stat=q.loc[scenario,seed,h]; current=q.loc[scenario,seed,t].missing_rate; past=stat.missing_rate
                raw=stat.average_precision<.9*cal.loc[seed,'reference_ap'];std=stat.standardized_ap<.9*cal.loc[seed,'reference_ap'];auc=stat.roc_auc<cal.loc[seed,'auc_floor'];compat=(current>floor)==(past>floor)
                fire={'ap_trigger':raw,'auc_trigger':auc,'availability_ready':current>floor and past>floor,'standardized_ap':std,'raw_ap_compatible':raw and compat,'auc_compatible':auc and compat,'paar':std and compat}[p]
                assert row.action==('RETRAIN' if fire else 'RETAIN')
                if fire:chosen=t
            out=sidx.loc[k];assert out.updates==int(chosen is not None) and (pd.isna(out.update_month) if chosen is None else out.update_month==chosen)
        print(f'PASS E{n}: 858 paths, 3432 monthly records, 1638 decision entries and aggregate checks')
    script=root/'experiments/E15/Adaptive_AI_E15_Cost_Proxy.py';spec=importlib.util.spec_from_file_location('e15',script);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as tmp:
        mod.run(e(13),e(14),tmp)
        for fn in ['path_results.csv','decision_trace.csv','aggregate.csv']:
            pd.testing.assert_frame_equal(pd.read_csv(Path(tmp)/fn),pd.read_csv(e(15)/fn),check_exact=False,atol=1e-10,rtol=0)
    print('PASS E15: exact archived cost-grid replay; proxy only, not original CARA')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();audit(a.root)
