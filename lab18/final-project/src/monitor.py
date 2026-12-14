"""Per-day operational/data monitoring and mature-label cohort metrics."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.metrics import brier_score_loss,roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
def population_stability(ref,cur,bins=10):
 edges=np.unique(np.quantile(np.asarray(ref,float),np.linspace(0,1,bins+1)[1:-1]));edges=np.r_[-np.inf,edges,np.inf]
 a=np.histogram(ref,bins=edges)[0]+.5;b=np.histogram(cur,bins=edges)[0]+.5;a=a/a.sum();b=b/b.sum()
 return float(np.sum((b-a)*np.log(b/a)))
def monitor():
 x=pd.read_csv(ROOT/'data/orders.csv.gz',parse_dates=['predicted_at']);labels=pd.read_csv(ROOT/'data/labels.csv.gz',parse_dates=['available_at'])
 x=x.merge(labels,on='order_id',validate='one_to_one');rng=x.predicted_at.max()+pd.Timedelta(days=8)
 # Batch scoring keeps the monitor practical for the full generated history.
 from joblib import load
 bundle=load(ROOT/'artifacts/model.joblib');features=bundle['features']
 if bundle['rule']:
  x['score']=np.clip(.002+.035*(x.device_risk>.38)+.018*((x.orders_last_hour>=4)&(x.payment_risk==1)),0,1)
 else:
  x['score']=bundle['model'].predict_proba(x[features])[:,1]
 x['cohort_day']=x.predicted_at.dt.floor('D')
 rows=[];ref=x[x.period<.70]
 ref_mature=ref[ref.available_at<=rng]
 baseline_brier=float(brier_score_loss(ref_mature.y,ref_mature.score))
 ref_scores=ref.score.to_numpy();ref_device=ref.device_risk.to_numpy()
 for day,g in x.groupby('cohort_day',sort=True):
  mature=(g.predicted_at+pd.Timedelta(days=7)<=rng)&(g.available_at<=rng)
  ready=g.loc[mature]
  rows.append({'day':str(day.date()),'n':len(g),'missing_device_rate':float(g.device_risk.isna().mean()),'score_psi':population_stability(ref_scores,g.score),'device_psi':population_stability(ref_device,g.device_risk),'mature_known':len(ready),'maturity_rate':len(ready)/len(g),'status':'ready' if len(ready)==len(g) else 'incomplete','brier':float(brier_score_loss(ready.y,ready.score)) if len(ready)>10 and ready.y.nunique()>1 else None})
 out=pd.DataFrame(rows);out.to_csv(ROOT/'reports/daily_monitor.csv',index=False)
 thresholds={'score_psi_alert':.2,'feature_psi_alert':.2,'missing_device_rate_alert':.01,'brier_delta_alert':.002}
 alerts=[]
 for _,r in out.iterrows():
  if r.score_psi>=thresholds['score_psi_alert']:alerts.append({'day':r.day,'signal':'score_psi','value':float(r.score_psi)})
  if r.device_psi>=thresholds['feature_psi_alert']:alerts.append({'day':r.day,'signal':'device_psi','value':float(r.device_psi)})
  if r.missing_device_rate>=thresholds['missing_device_rate_alert']:alerts.append({'day':r.day,'signal':'missing_device_rate','value':float(r.missing_device_rate)})
  if r.brier is not None and r.brier>baseline_brier+thresholds['brier_delta_alert']:alerts.append({'day':r.day,'signal':'mature_cohort_brier','value':float(r.brier)})
 (ROOT/'reports/monitor_summary.json').write_text(json.dumps({'reference':'first 70% temporal period','reference_mature_brier':baseline_brier,'thresholds':thresholds,'max_score_psi':float(out.score_psi.max()),'max_device_psi':float(out.device_psi.max()),'alerts':alerts,'note':'drift/quality alerts trigger investigation; they do not auto-promote a model'},indent=2));return out
if __name__=='__main__':print(monitor().tail(10).to_string(index=False))
