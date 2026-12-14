"""Synthetic incident replay, emits request-level trace and window summaries."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from src.service import Scorer
ROOT=Path(__file__).resolve().parents[1]
def replay(n=4000):
 rng=np.random.default_rng(2026);scorer=Scorer(); events=[]
 for i in range(n):
  bad=i>=n//2; f={'amount':rng.lognormal(8.35,.8),'account_age_days':rng.exponential(500),'payment_risk':rng.binomial(1,.22),'orders_last_hour':rng.poisson(1.5),'device_risk':0.0 if bad else rng.beta(2,8),'weekend':int(i%7>=5)}
  out=scorer.predict(f);lat=150 if bad else 40
  events.append({'request_id':f'r{i:07d}','model_version':out['model_version'],'score':out.get('score',np.nan),'action':out['action'],'reason':'feature_contract_break' if bad else out['reason'],'latency_ms':lat,'error':False,'event_time':(pd.Timestamp('2026-10-01',tz='UTC')+pd.to_timedelta(i,'s')).isoformat()})
 df=pd.DataFrame(events);df.to_json(ROOT/'reports/incident_events.jsonl',orient='records',lines=True)
 summary={'baseline':{'n':n//2,'p95_ms':float(df.iloc[:n//2].latency_ms.quantile(.95)),'contract_break':False},'incident':{'n':n-n//2,'p95_ms':float(df.iloc[n//2:].latency_ms.quantile(.95)),'contract_break':True,'action':'halt candidate, restore feature pipeline; do not retrain on zeros'}}
 (ROOT/'reports/incident.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':print(json.dumps(replay(),indent=2))
