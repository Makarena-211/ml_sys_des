"""Small standard-library HTTP service for versioned risk scoring."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from joblib import load
import json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
class Scorer:
 def __init__(self,path=ROOT/'artifacts/model.joblib'):
  self.bundle=load(path);self.model=self.bundle['model'];self.features=self.bundle['features'];self.threshold=float(self.bundle['threshold']);self.rule=bool(self.bundle.get('rule',False))
 def predict(self,payload):
  missing=[f for f in self.features if f not in payload]
  if missing:return {'action':'review','reason':'missing_required_features','missing':missing,'model_version':self.bundle['version']}
  vals=[payload[f] for f in self.features]
  if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in vals):return {'action':'review','reason':'invalid_feature_value','model_version':self.bundle['version']}
  if self.rule:
   score=float(np.clip(.002 + .035*(payload['device_risk']>.38) + .018*(payload['orders_last_hour']>=4 and payload['payment_risk']==1),0,1))
  else:
   import pandas as pd
   score=float(self.model.predict_proba(pd.DataFrame([payload],columns=self.features))[0,1])
  return {'score':score,'action':'review' if score>=self.threshold else 'allow','reason':'risk_threshold','model_version':self.bundle['version']}
 def predict_batch(self,payloads):
  """Apply the monthly-equivalent review cap within a ranked request cohort."""
  results=[self.predict(row) for row in payloads]
  cap=round(3000*len(results)/200000)
  fallback=[i for i,r in enumerate(results) if 'score' not in r]
  # Contract failures take priority and are separately visible in the response.
  slots=max(0,cap-len(fallback))
  ranked=sorted((i for i,r in enumerate(results) if 'score' in r),key=lambda i:(-results[i]['score'],i))
  selected=set(fallback)|set(ranked[:slots])
  for i,r in enumerate(results):
   if 'score' in r:r.update({'action':'review' if i in selected else 'allow','reason':'quota_rank' if i in selected else 'below_quota_cutoff'})
  return {'predictions':results,'review_cap':cap,'reviews':sum(r['action']=='review' for r in results),'fallback_count':len(fallback),'fallback_exceeded_cap':len(fallback)>cap}
class Handler(BaseHTTPRequestHandler):
 scorer=Scorer()
 def do_POST(self):
  try:
   data=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))))
   if self.path=='/predict':result=self.scorer.predict(data)
   elif self.path=='/predict_batch' and isinstance(data.get('orders'),list):result=self.scorer.predict_batch(data['orders'])
   else:self.send_error(404);return
   body=json.dumps(result).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
  except Exception as e:self.send_error(400,str(e))
 def log_message(self,*a):pass
if __name__=='__main__':
 if not (ROOT/'artifacts/model.joblib').exists():raise SystemExit('Run python -m src.train first')
 server=ThreadingHTTPServer(('127.0.0.1',8080),Handler);print('serving on 127.0.0.1:8080');server.serve_forever()
