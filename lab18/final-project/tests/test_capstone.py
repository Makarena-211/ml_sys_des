import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from data.generate import generate
from src.features import point_in_time_features
from src.service import Scorer

def test_point_in_time_excludes_late_ingestion_and_future():
 x,_=generate(n=100,seed=8); cutoff=x.predicted_at.iloc[40]
 got=point_in_time_features(x,cutoff)
 observed=x.set_index('order_id')
 assert (observed.loc[got.order_id,'event_time']<=cutoff).all()
 assert (observed.loc[got.order_id,'ingested_at']<=cutoff).all()
 assert len(got)<len(x)

def test_generator_reproducibility():
 a,b=generate(100,77);c,d=generate(100,77)
 pd.testing.assert_frame_equal(a,c);pd.testing.assert_frame_equal(b,d)

def test_no_label_or_future_fields_in_features():
 x,_=generate(100,12);f=point_in_time_features(x,x.predicted_at.max())
 assert 'y' not in f and 'available_at' not in f and f.order_id.is_unique

def test_batch_allocator_enforces_capacity_and_surfaces_fallback():
 scorer=Scorer();sample={'amount':12000.0,'account_age_days':120.0,'payment_risk':0.0,'orders_last_hour':1.0,'device_risk':0.18,'weekend':0}
 orders=[{**sample,'device_risk':i/200} for i in range(199)]+[{'amount':1}]
 out=scorer.predict_batch(orders)
 assert out['review_cap']==3 and out['reviews']==3
 assert out['fallback_count']==1 and out['fallback_exceeded_cap'] is False
