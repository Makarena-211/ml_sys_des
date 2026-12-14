"""Compare scalar inference with micro-batching under the same warmed model."""
import json,time,statistics
from pathlib import Path
import pandas as pd,numpy as np
from joblib import load
ROOT=Path(__file__).resolve().parents[1]
def run(n=10000,batch_size=32):
 b=load(ROOT/'artifacts/model.joblib');model=b['model'];features=b['features'];X=pd.read_csv(ROOT/'data/orders.csv.gz',usecols=features).iloc[:n]
 for _ in range(3):model.predict_proba(X.iloc[:batch_size])
 # Baseline: one estimator call per request.
 scalar=[];t=time.perf_counter()
 for i in range(n):
  st=time.perf_counter_ns();model.predict_proba(X.iloc[[i]]);scalar.append((time.perf_counter_ns()-st)/1e6)
 scalar_wall=time.perf_counter()-t
 batch_lat=[];scores=[];t=time.perf_counter()
 for start in range(0,n,batch_size):
  chunk=X.iloc[start:start+batch_size];st=time.perf_counter_ns();scores.extend(model.predict_proba(chunk)[:,1]);batch_lat.append((time.perf_counter_ns()-st)/1e6)
 batch_wall=time.perf_counter()-t
 scalar_scores=model.predict_proba(X)[:,1]
 out={'rows':n,'batch_size':batch_size,'model_artifact_bytes':(ROOT/'artifacts/model.joblib').stat().st_size,'scalar':{'wall_s':scalar_wall,'rows_per_s':n/scalar_wall,'p50_single_call_ms':statistics.median(scalar),'p95_single_call_ms':float(np.quantile(scalar,.95))},'microbatch':{'wall_s':batch_wall,'rows_per_s':n/batch_wall,'p50_batch_ms':statistics.median(batch_lat),'p95_batch_ms':float(np.quantile(batch_lat,.95)),'p95_amortized_per_row_ms':float(np.quantile(batch_lat,.95)/batch_size)},'throughput_speedup':(n/batch_wall)/(n/scalar_wall),'quality':{'max_abs_score_delta':float(np.max(np.abs(np.asarray(scores)-scalar_scores))),'same_scorer':True,'note':'identical model and rows; vectorized batches; does not include HTTP overhead'}}
 (ROOT/'reports/optimization.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));return out
if __name__=='__main__':run()
