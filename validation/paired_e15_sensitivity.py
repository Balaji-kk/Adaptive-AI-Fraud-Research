"""Post-hoc paired scenario sensitivity for the E15 BAF d=1 utility contrast.
Run from repository root: python validation/paired_e15_sensitivity.py
Uses archived E13 paths; no training, independent cohorts or hypothesis test.
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json

ROOT = Path(__file__).resolve().parents[1]
COST = 0.005
N_BOOT = 20000
TOL = 1e-12

def read(stage):
    with (ROOT / "results" / stage / "policy_summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["scenario"], r["seed"], r["delay"], r["policy"]): r for r in rows}
    assert len(index) == len(rows) == 858
    return rows, index

def percentile(sorted_values, p):
    k = (len(sorted_values)-1)*p
    lo = int(k)
    return sorted_values[lo] + (k-lo)*(sorted_values[min(lo+1,len(sorted_values)-1)]-sorted_values[lo])

def baf(delay):
    rows, idx = read("E13")
    pairs = []
    for r in rows:
        if r["policy"] != "paar" or r["delay"] != str(delay):
            continue
        f = idx[r["scenario"], r["seed"], r["delay"], "fixed_m5"]
        ap = float(r["mean_ap"])-float(f["mean_ap"])
        saved = int(f["updates"])-int(r["updates"])
        pairs.append((r["scenario"], ap, saved, ap+COST*saved))
    groups = defaultdict(list)
    for s, _, _, delta in pairs:
        groups[s].append(delta)
    assert len(pairs)==39 and len(groups)==13 and all(len(x)==3 for x in groups.values())
    values = [mean(groups[s]) for s in sorted(groups)]
    # Fixed 32-bit LCG, to reproduce the scenario resampling calculation.
    state = 20261211
    draws = []
    for _ in range(N_BOOT):
        sample = []
        for _ in values:
            state = (1664525*state+1013904223) % (2**32)
            sample.append(values[(state*len(values))//(2**32)])
        draws.append(mean(sample))
    draws.sort()
    loo = [mean(values[:i]+values[i+1:]) for i in range(len(values))]
    return dict(delay=delay, pairs=len(pairs), scenarios=len(groups),
                mean_ap_difference=mean(p[1] for p in pairs),
                mean_updates_saved=mean(p[2] for p in pairs),
                mean_utility_difference=mean(values),
                scenario_resampling_percentile_interval=[percentile(draws,.025),percentile(draws,.975)],
                leave_one_scenario_out_range=[min(loo),max(loo)],
                wins=sum(p[3]>TOL for p in pairs),
                ties=sum(abs(p[3])<=TOL for p in pairs),
                losses=sum(p[3]<-TOL for p in pairs),
                scenario_mean_differences=dict(zip(sorted(groups),values)))

def fdh():
    rows, idx = read("E14")
    counts = {}
    for delay in ("0","1"):
        selected = [r for r in rows if r["delay"]==delay and r["policy"]=="paar"]
        assert len(selected)==39
        counts[delay] = {}
        for policy in ("availability_ready","raw_ap_compatible","auc_compatible"):
            matches = 0
            for r in selected:
                a = idx[r["scenario"],r["seed"],delay,policy]
                matches += (r["update_month"]==a["update_month"] and
                            r["updates"]==a["updates"] and
                            abs(float(r["mean_ap"])-float(a["mean_ap"]))<TOL)
            counts[delay][policy]=matches
    return counts

if __name__ == "__main__":
    print(json.dumps({"cost":COST,"bootstrap_draws":N_BOOT,"seed":20261211,
                      "baf":[baf(0),baf(1)],"fdh_matching_paths":fdh()}, indent=2))
