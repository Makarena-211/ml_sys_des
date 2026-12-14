"""Synthetic, chronological orders with point-in-time fields and delayed labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
def generate(n=60000,seed=2026,shift_start=.85):
    rng=np.random.default_rng(seed)
    t=np.arange(n); days=t//6667; period=t/n
    amount=np.clip(rng.lognormal(8.35,.8,n),500,150000)
    age=np.clip(rng.exponential(500,n),0,5000)
    pay=rng.binomial(1,.22,n).astype(float)
    device=rng.beta(2,8,n)
    orders=rng.poisson(1.2+1.6*pay,n).astype(float)
    weekend=((days%7)>=5).astype(int)
    # labels are driven only by features available at decision time; intercept calibrated to ~0.5%.
    raw=-7.55+.000004*amount-.0007*age+.8*pay+ .42*orders+5.0*device+.12*weekend
    # Later period introduces a measured concept shift in device risk contribution.
    raw += (period>=shift_start)*2.0*device
    prob=expit(raw)
    y=rng.binomial(1,prob)
    event=pd.Timestamp('2026-01-01',tz='UTC')+pd.to_timedelta(t*13.0,unit='s')
    delay=np.where(y==1,rng.integers(1,8,n),rng.integers(1,9,n))
    # Features are available at prediction. label time is in separate table; maturity is 7 days.
    X=pd.DataFrame({'order_id':[f'o{i:07d}' for i in t], 'event_time':event,
      'ingested_at':event+pd.to_timedelta(rng.integers(0,120,n),unit='s'),
      'predicted_at':event+pd.to_timedelta(120,unit='s'), 'amount':amount,
      'account_age_days':age,'payment_risk':pay,'orders_last_hour':orders,
      'device_risk':device,'weekend':weekend,'period':period})
    labels=pd.DataFrame({'order_id':X.order_id,'y':y,'available_at':event+pd.to_timedelta(delay,unit='D')})
    return X,labels

def main():
    root=ROOT; cfg=json.loads((root/'configs/project.json').read_text()); x,l=generate(cfg['n_orders'],cfg['seed'],cfg['shift_start_fraction'])
    x.to_csv(root/'data/orders.csv.gz',index=False,compression='gzip');l.to_csv(root/'data/labels.csv.gz',index=False,compression='gzip')
    import hashlib
    sums={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'data/orders.csv.gz',root/'data/labels.csv.gz')}
    (root/'reports/data_checksums.json').write_text(json.dumps(sums,indent=2))
    print(len(x),int(l.y.sum()),float(l.y.mean()),sums)
if __name__=='__main__': main()
