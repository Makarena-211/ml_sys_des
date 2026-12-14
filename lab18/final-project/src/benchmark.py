"""Repeatable local throughput/latency measurement, including feature frame creation."""
import json,time,urllib.request,concurrent.futures,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SAMPLE={'amount':12000.0,'account_age_days':120.0,'payment_risk':0.0,'orders_last_hour':1.0,'device_risk':0.18,'weekend':0}
def one(_):
 req=urllib.request.Request('http://127.0.0.1:8080/predict',data=json.dumps(SAMPLE).encode(),headers={'Content-Type':'application/json'})
 t=time.perf_counter_ns()
 with urllib.request.urlopen(req,timeout=3) as r:r.read()
 return (time.perf_counter_ns()-t)/1e6
def main(n=1000,workers=8):
 transport='loopback_http'
 try:
  for _ in range(100):one(0)
  t=time.perf_counter()
  with concurrent.futures.ThreadPoolExecutor(workers) as ex:lat=list(ex.map(one,range(n)))
  elapsed=time.perf_counter()-t
  scope='local loopback HTTP; includes serialization, not remote feature store/network'
 except Exception as exc:
  # Sandboxed runners may disallow opening loopback sockets. Keep an honest,
  # lower-level measurement so the rest of the reproducibility pipeline runs.
  from src.service import Scorer
  scorer=Scorer();transport='in_process_fallback';t=time.perf_counter();lat=[]
  for _ in range(n):
   st=time.perf_counter_ns();scorer.predict(SAMPLE);lat.append((time.perf_counter_ns()-st)/1e6)
  elapsed=time.perf_counter()-t
  scope=f'in-process scorer only; loopback HTTP unavailable: {type(exc).__name__}; excludes serialization/network'
 result={'requests':n,'workers':workers,'transport':transport,'throughput_rps':n/elapsed,'p50_ms':statistics.median(lat),'p95_ms':sorted(lat)[int(.95*(len(lat)-1))],'p99_ms':sorted(lat)[int(.99*(len(lat)-1))],'note':scope}
 (ROOT/'reports/benchmark.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
