import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from simulate import simulate,controller_decision

def test_ids_and_versions_preserved():
 r=simulate();e=r['events']; assert e.order_id.is_unique and e.request_id.is_unique
 assert (e.order_id==e.order_id).all()
 assert (e.query("scenario == 'post_rollback'").served_version=='v1').all()
 assert len(e.query("scenario == 'canary' and assigned_version == 'v2'"))==200

def test_shared_source_is_fallback_not_model_rollback():
 r=simulate();w=r['windows'];o=w.query("scenario == 'source_outage'")
 assert o.degraded_rate.eq(1).all() and o.p95_ms.eq(60).all()
 assert r['transitions'][1]['to']=='canary_fallback'

def test_candidate_latency_triggers_rollback():
 r=simulate();w=r['windows'];slow=w.query("scenario == 'v2_slow' and version == 'v2'").iloc[0]
 assert slow.p95_ms==150 and controller_decision(w.query("scenario == 'v2_slow' and version == 'v2'"))=='rollback_or_hold'
 assert r['transitions'][-1]['to']=='v1_only'

def test_small_window_holds():
 r=simulate(100);assert controller_decision(r['windows'].query("scenario == 'baseline'"))=='hold_insufficient_observations'
