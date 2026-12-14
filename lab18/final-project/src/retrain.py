"""Mature-label rolling retraining candidate; incumbent remains untouched on gate failure."""
import json
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,roc_auc_score
from joblib import dump,load
from src.calibration import IsotonicProbabilityCalibrator
ROOT=Path(__file__).resolve().parents[1]; FEATURES=['amount','account_age_days','payment_risk','orders_last_hour','device_risk','weekend']
def run():
 x=pd.read_csv(ROOT/'data/orders.csv.gz',parse_dates=['predicted_at']);y=pd.read_csv(ROOT/'data/labels.csv.gz',parse_dates=['available_at']);x=x.merge(y,on='order_id',validate='one_to_one').sort_values('predicted_at')
 # Simulate the weekly job at the end of day 30; only labels already delivered are eligible.
 asof=x.predicted_at.min()+pd.Timedelta(days=30);eligible=x[x.available_at<=asof]
 split=int(.8*len(eligible));train,val=eligible.iloc[:split],eligible.iloc[split:]
 cand=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,random_state=2027).fit(train[FEATURES],train.y)
 incumbent=load(ROOT/'artifacts/model.joblib');old=incumbent['model'];oldp=old.predict_proba(val[FEATURES])[:,1];newp=cand.predict_proba(val[FEATURES])[:,1]
 old_brier=float(brier_score_loss(val.y,oldp));new_brier=float(brier_score_loss(val.y,newp));delta=new_brier-old_brier
 gate=bool(delta<=.0005 and roc_auc_score(val.y,newp)>=roc_auc_score(val.y,oldp)-.02)
 report={'as_of':str(asof),'eligible_mature_rows':len(eligible),'train_rows':len(train),'validation_rows':len(val),'incumbent_brier':old_brier,'candidate_brier':new_brier,'candidate_minus_incumbent_brier':delta,'candidate_auc':float(roc_auc_score(val.y,newp)),'incumbent_auc':float(roc_auc_score(val.y,oldp)),'gates':{'brier_delta_at_most':.0005,'auc_drop_at_most':.02},'decision':'candidate_ready_for_shadow' if gate else 'keep_incumbent','note':'candidate is not automatically promoted; must pass shadow/canary and service checks'}
 (ROOT/'reports/retraining.json').write_text(json.dumps(report,indent=2))
 if gate:
  cal=IsotonicProbabilityCalibrator(cand).fit(val[FEATURES],val.y)
  dump({'model':cal,'features':FEATURES,'threshold':incumbent['threshold'],'version':'antifraud-2026-2-candidate','rule':False},ROOT/'artifacts/candidate.joblib')
 print(json.dumps(report,indent=2));return report
if __name__=='__main__':run()
