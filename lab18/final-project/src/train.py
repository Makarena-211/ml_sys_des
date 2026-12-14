"""Chronological model ladder, point-in-time maturity, calibration and untouched test."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from joblib import dump
from src.calibration import IsotonicProbabilityCalibrator
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['amount','account_age_days','payment_risk','orders_last_hour','device_risk','weekend']
COST_FN,COST_FP=8000,150
MONTHLY_ORDER_SCALE=200000

def load_data():
 x=pd.read_csv(ROOT/'data/orders.csv.gz',parse_dates=['event_time','ingested_at','predicted_at']);y=pd.read_csv(ROOT/'data/labels.csv.gz',parse_dates=['available_at'])
 return x.merge(y,on='order_id',validate='one_to_one').sort_values('predicted_at').reset_index(drop=True)

def _base_metrics(y,p):
 y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
 return {'n':int(len(y)),'positives':int(y.sum()),'prevalence':float(y.mean()),'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None,'pr_auc':float(average_precision_score(y,p)) if y.sum() else None,'brier':float(brier_score_loss(y,p))}

def choose_threshold(y,p,monthly_quota=3000):
 y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);k=min(round(monthly_quota*len(y)/MONTHLY_ORDER_SCALE),len(y))
 if k<=0:return 1.01,{'capacity_reviews':0,'selected_reviews':0,'estimated_cost_rub':float(y.sum()*COST_FN)}
 ix=np.argsort(-p,kind='stable')[:k];pred=np.zeros(len(y),dtype=bool);pred[ix]=True
 # Test candidate at capacity and all-allow policy on this validation window.
 cost=int(((~pred)&(y==1)).sum()*COST_FN+((pred)&(y==0)).sum()*COST_FP)
 no_review=int(y.sum()*COST_FN)
 if no_review<=cost:return 1.01,{'capacity_reviews':k,'selected_reviews':0,'estimated_cost_rub':no_review}
 th=float(np.nextafter(np.min(p[ix]),-np.inf))
 return th,{'capacity_reviews':k,'selected_reviews':int(pred.sum()),'estimated_cost_rub':cost}

def quota_mask(p,monthly_quota=3000):
 p=np.asarray(p,dtype=float);k=min(round(monthly_quota*len(p)/MONTHLY_ORDER_SCALE),len(p));review=np.zeros(len(p),dtype=bool)
 if k:review[np.argsort(-p,kind='stable')[:k]]=True
 return review

def metrics(y,p,threshold,review_mask=None):
 m=_base_metrics(y,p); y=np.asarray(y,dtype=int);p=np.asarray(p);review=(p>=threshold) if review_mask is None else np.asarray(review_mask,dtype=bool)
 m.update({'review_rate':float(review.mean()),'reviews':int(review.sum()),'recall':float(y[review].sum()/max(y.sum(),1)),'false_reviews':int((review&(y==0)).sum()),'misses':int((~review&(y==1)).sum()),'realized_cost_rub':float((~review&(y==1)).sum()*COST_FN+(review&(y==0)).sum()*COST_FP)})
 return m

def bootstrap_delta(y,pa,pb,seed=2026,B=1000):
 rng=np.random.default_rng(seed);y=np.asarray(y);pa=np.asarray(pa);pb=np.asarray(pb); n=len(y);d=[]
 for _ in range(B):
  ix=rng.integers(0,n,n); yy=y[ix]
  if len(np.unique(yy))<2:continue
  d.append(roc_auc_score(yy,pb[ix])-roc_auc_score(yy,pa[ix]))
 return {'estimate':float(roc_auc_score(y,pb)-roc_auc_score(y,pa)),'ci95':[float(np.quantile(d,.025)),float(np.quantile(d,.975))],'replicates':len(d)}

def run():
 data=load_data(); n=len(data)
 # 55% train, 10% calibration, 10% threshold selection, 25% final test.
 i_train=int(.55*n);i_cal=int(.65*n);i_policy=int(.75*n)
 train_end=data.predicted_at.iloc[i_train]
 train=data.iloc[:i_train].query('available_at <= @train_end')
 cal=data.iloc[i_train:i_cal];policy=data.iloc[i_cal:i_policy];test=data.iloc[i_policy:]
 cal_cutoff=policy.predicted_at.min(); policy_cutoff=test.predicted_at.min()
 cal_ready=cal[cal.available_at<=cal_cutoff]
 policy_ready=policy[policy.available_at<=policy_cutoff]
 if min(train.y.sum(),cal.y.sum(),policy.y.sum(),test.y.sum())<10:raise ValueError('not enough positives in a chronological split')
 Xtr=train[FEATURES]; ytr=train.y
 models={
  'constant':DummyClassifier(strategy='prior'),
  'rule':None,
  'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=.2)),
  'boosted':HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=2026)
 }
 for name,m in models.items():
  if m is not None:m.fit(Xtr,ytr)
 def raw(name,frame):
  if name=='constant':return np.full(len(frame),float(ytr.mean()))
  if name=='rule':
   # Explicit simple risk rule, fixed before holdout: high device score or burst+payment risk.
   return np.clip(.002 + .035*(frame.device_risk>.38) + .018*((frame.orders_last_hour>=4)&(frame.payment_risk==1)),0,1)
  return models[name].predict_proba(frame[FEATURES])[:,1]
 # Calibrate each learned candidate on a separate chronological calibration interval.
 calibrated={}; calibration_scores={'constant':raw('constant',cal_ready)}
 for name in ('logistic','boosted'):
  cal_model=IsotonicProbabilityCalibrator(models[name]).fit(cal_ready[FEATURES],cal_ready.y)
  calibrated[name]=cal_model;calibration_scores[name]=cal_model.predict_proba(cal_ready[FEATURES])[:,1]
 calibration_scores['rule']=raw('rule',cal_ready)
 selection={name:_base_metrics(cal_ready.y,p) for name,p in calibration_scores.items()}
 # Select by PR AUC on calibration window; rule/learners compared under same rows.
 chosen=max(selection,key=lambda k: selection[k]['pr_auc'] if selection[k]['pr_auc'] is not None else -1)
 # Separate policy window selects only threshold/quota; never used to fit model/calibrator.
 p_policy=raw(chosen,policy_ready) if chosen in ('rule','constant') else calibrated[chosen].predict_proba(policy_ready[FEATURES])[:,1]
 threshold,policy_cost=choose_threshold(policy_ready.y,p_policy)
 p_test=raw(chosen,test) if chosen in ('rule','constant') else calibrated[chosen].predict_proba(test[FEATURES])[:,1]
 # Keep comparator metrics and report their chosen-policy test scores at shared threshold.
 test_models={}
 for name in ('rule','constant','logistic','boosted'):
  pp=raw(name,test) if name in ('rule','constant') else calibrated[name].predict_proba(test[FEATURES])[:,1]
  test_models[name]=metrics(test.y,pp,threshold,quota_mask(pp))
 selected_test_mask=quota_mask(p_test)
 slices={}
 for name,mask in {'new_accounts':test.account_age_days<30,'high_device_risk':test.device_risk>.35,'weekend':test.weekend==1}.items():
  if mask.sum()>1:slices[name]=metrics(test.loc[mask,'y'],p_test[mask],threshold,selected_test_mask[mask.to_numpy()])
 per_period=[]
 for label,frame in [('pre_shift',test[test.period<.85]),('post_shift',test[test.period>=.85])]:
  if len(frame)>1:
   pp=raw(chosen,frame) if chosen in ('rule','constant') else calibrated[chosen].predict_proba(frame[FEATURES])[:,1]
   period_mask=selected_test_mask[frame.index.to_numpy()-test.index.min()]
   per_period.append({'period':label,**metrics(frame.y,pp,threshold,period_mask)})
 report={'task':'monthly fraud review triage','seed':2026,'label_delay_days':7,'splits':{'train_rows':len(train),'calibration_rows':len(cal_ready),'calibration_total_rows':len(cal),'policy_rows':len(policy_ready),'policy_total_rows':len(policy),'test_rows':len(test),'train_cutoff':str(train_end),'calibration_cutoff_for_maturity':str(cal_cutoff),'policy_cutoff_for_maturity':str(policy_cutoff),'calibration_range':[str(cal.predicted_at.min()),str(cal.predicted_at.max())],'policy_range':[str(policy.predicted_at.min()),str(policy.predicted_at.max())],'test_range':[str(test.predicted_at.min()),str(test.predicted_at.max())],'maturity_rule':'only labels available by the following period cutoff enter train/calibration/policy fit; test labels are evaluated after full maturity'},'calibration_metrics':selection,'selected_model':chosen,'policy_threshold':threshold,'policy_validation_cost':policy_cost,'test_review_policy':'rank top-scored requests under the 3000 per 200000 order cap; the validation threshold is reported for audit but does not replace the global quota allocator','test_metrics_by_model':test_models,'selected_test':test_models[chosen],'test_slices':slices,'temporal_test_periods':per_period,'paired_bootstrap_auc_logistic_vs_boosted':bootstrap_delta(test.y,calibrated['logistic'].predict_proba(test[FEATURES])[:,1],calibrated['boosted'].predict_proba(test[FEATURES])[:,1]),'interpretation':'Synthetic results; model choice and review policy require validation on real traffic.'}
 artifact={'model':calibrated[chosen] if chosen in calibrated else None,'features':FEATURES,'threshold':threshold,'version':'antifraud-2026-1','policy':chosen,'rule':chosen=='rule'}
 dump(artifact,ROOT/'artifacts/model.joblib')
 (ROOT/'reports/metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report
if __name__=='__main__':run()
