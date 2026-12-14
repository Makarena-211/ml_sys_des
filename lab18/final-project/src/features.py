import pandas as pd
FEATURES=['amount','account_age_days','payment_risk','orders_last_hour','device_risk','weekend']
def point_in_time_features(events, cutoff):
    """Only use event rows observed and ingested by cutoff; preserve rows and IDs."""
    t=events.copy(); cutoff=pd.Timestamp(cutoff)
    for c in ('event_time','ingested_at'):
        t[c]=pd.to_datetime(t[c],utc=True)
    c=cutoff.tz_localize('UTC') if cutoff.tzinfo is None else cutoff.tz_convert('UTC')
    valid=(t.event_time<=c)&(t.ingested_at<=c)
    return t.loc[valid,['order_id',*FEATURES]].copy()
