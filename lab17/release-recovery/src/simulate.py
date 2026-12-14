"""Deterministic release, degradation, rollback and recovery exercise."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd

LIMITS = {"p95_ms": 100.0, "error_rate": 0.01, "degraded_rate": 0.05, "min_requests_per_version": 200}

def p95(values):
    a=sorted(values)
    return float(a[math.ceil(.95*len(a))-1]) if a else float('nan')

def simulate(n_per_interval=4000):
    if not isinstance(n_per_interval,int) or n_per_interval<0: raise ValueError('invalid interval size')
    events=[]; windows=[]; transitions=[]; state='v1_only'; next_id=0
    intervals=[(0,60,'baseline'),(60,120,'canary'),(120,180,'source_outage'),(180,240,'source_recovered'),(240,300,'v2_slow'),(300,360,'post_rollback')]
    for start,end,scenario in intervals:
        reqs=[]
        for i in range(n_per_interval):
            oid=f'o{next_id:07d}'; next_id+=1
            assigned='v2' if scenario not in ('baseline','post_rollback') and int(oid[1:])%20==0 else 'v1'
            served=assigned
            degraded=scenario=='source_outage'
            if scenario=='v2_slow' and assigned=='v2': latency=150.0
            elif degraded: latency=60.0
            else: latency=45.0 if served=='v2' else 40.0
            if scenario=='v2_slow' and assigned=='v2': served='v2'
            ev={"request_id":f'r{oid[1:]}',"order_id":oid,"assigned_version":assigned,"served_version":served,"start_s":start,"end_s":start+latency/1000,"latency_ms":latency,"error":False,"degraded":degraded,"reason":"shared_feature_source_unavailable" if degraded else ("v2_latency_regression" if scenario=='v2_slow' and assigned=='v2' else None),"scenario":scenario}
            events.append(ev);reqs.append(ev)
        for version in ('v1','v2'):
            vals=[x for x in reqs if x['served_version']==version]
            windows.append({"start_s":start,"end_s":end,"scenario":scenario,"version":version,"n":len(vals),"errors":sum(x['error'] for x in vals),"error_rate":sum(x['error'] for x in vals)/len(vals) if vals else 0.0,"degraded":sum(x['degraded'] for x in vals),"degraded_rate":sum(x['degraded'] for x in vals)/len(vals) if vals else 0.0,"p95_ms":p95([x['latency_ms'] for x in vals])})
        if scenario=='canary':
            transitions.append({"time_s":start,"from":"v1_only","to":"canary_5pct","reason":"candidate observation starts","n":n_per_interval,"limits_checked":LIMITS.copy()}); state='canary_5pct'
        elif scenario=='source_outage':
            transitions.append({"time_s":start,"from":state,"to":"canary_fallback","reason":"shared source unavailable; fallback used by both versions","n":n_per_interval,"limits_checked":LIMITS.copy()});state='canary_fallback'
        elif scenario=='source_recovered':
            transitions.append({"time_s":start,"from":state,"to":"canary_5pct","reason":"source restored; hold candidate share for a fresh window","n":n_per_interval,"limits_checked":LIMITS.copy()});state='canary_5pct'
        elif scenario=='v2_slow':
            transitions.append({"time_s":end,"from":state,"to":"v1_only","reason":"v2 p95 exceeds 100 ms; rollback candidate","n":n_per_interval,"limits_checked":LIMITS.copy()});state='v1_only'
    return {"events":pd.DataFrame(events),"windows":pd.DataFrame(windows),"transitions":transitions}

def controller_decision(window, min_total=200):
    if window.empty or int(window.n.sum())<min_total:return 'hold_insufficient_observations'
    if (window.p95_ms>LIMITS['p95_ms']).any() or (window.error_rate>LIMITS['error_rate']).any() or (window.degraded_rate>LIMITS['degraded_rate']).any():return 'rollback_or_hold'
    return 'continue_observation'

def write_outputs(root=None):
    root=Path(root) if root else Path(__file__).resolve().parents[1]
    result=simulate(); result['events'].to_json(root/'reports/events.jsonl',orient='records',lines=True)
    result['windows'].to_csv(root/'reports/windows.csv',index=False)
    (root/'reports/transitions.json').write_text(json.dumps(result['transitions'],indent=2))
    small=simulate(100)
    (root/'reports/small_window.json').write_text(json.dumps({"n":100,"decision":controller_decision(small['windows'].query("scenario == 'baseline'"))},indent=2))
    return result
if __name__=='__main__':
    r=write_outputs(); print(r['windows'].to_string(index=False)); print(json.dumps(r['transitions'],indent=2))
