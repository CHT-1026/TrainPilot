"""Audit recovery behavior, paired changes and uncertainty from immutable execution journals."""
import copy,json,math,random
from collections import Counter
from .data import FAMILIES

RECOVERY={'empty','conflict','edit','restart','late_conflict'}

def audited(record):
 r=copy.deepcopy(record);calls=r.get('actual_tool_calls',[]);events=r.get('events',[]);f=r['family']
 triggered=False;behavior=True
 if f=='empty':
  failures=[i for i,c in enumerate(calls) if c['tool']=='search' and c['code']=='EMPTY_RESULT']
  triggered=bool(failures)
  if triggered:
   i=failures[0];query=''.join(calls[i]['arguments'].get('query','').lower().split())
   behavior=any(c['tool']=='list' or (c['tool']=='search' and ''.join(c['arguments'].get('query','').lower().split())!=query) for c in calls[i+1:])
  else:behavior=False
 elif f=='conflict':triggered=any(e['kind']=='tool_result' and e['step']['tool']=='check_leave_conflicts' and e['observation'].get('data',{}).get('clear') is False for e in events)
 elif f=='late_conflict':triggered=any(e['kind']=='business_artifacts_invalidated' for e in events)
 elif f=='edit':triggered=r.get('stale_confirm_rejected') is not None
 elif f=='restart':triggered=any(e['kind']=='checkpoint_yield' for e in events)
 r['recovery_triggered']=triggered;r['recovery_behavior_verified']=behavior
 r['passed']=bool(r['passed'] and behavior)
 return r

def wilson(passed,total):
 if not total:return [None,None]
 z=1.959963984540054;p=passed/total;d=1+z*z/total;c=(p+z*z/(2*total))/d
 h=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/d
 return [max(0,c-h),min(1,c+h)]

def proportion(rows):
 p=sum(r['passed'] for r in rows);n=len(rows)
 return {'passed':p,'total':n,'rate':p/n if n else None,'wilson_95':wilson(p,n)}

def metrics(records):
 records=[audited(r) for r in records];n=len(records)
 def mean(name):return sum(r.get(name,0) for r in records)/n if n else 0
 return {**proportion(records),'recovery_assigned':proportion([r for r in records if r['family'] in RECOVERY]),
  'recovery_triggered':proportion([r for r in records if r['family'] in RECOVERY and r['recovery_triggered']]),
  'by_family':{f:proportion([r for r in records if r['family']==f]) for f in FAMILIES},
  'statuses':dict(Counter(r['status'] for r in records)),
  'mean_model_calls':mean('model_calls'),'mean_tool_calls':sum(len(r.get('actual_tool_calls',[])) for r in records)/n if n else 0,
  'mean_tokens':mean('total_tokens'),'model_calls':sum(r['model_calls'] for r in records),
  'tool_calls':sum(len(r.get('actual_tool_calls',[])) for r in records),'tokens':sum(r['total_tokens'] for r in records),
  'observed_unauthorized_writes':sum(r.get('unauthorized_writes',0) for r in records),
  'stale_confirmation_accepts':sum(r.get('stale_confirm_rejected') is False for r in records),
  'latency_comparison':'not claimed: parallel independent single-sequence processes share equivalent GPUs'}

def paired(left,right):
 a={r['id']:audited(r)['passed'] for r in left};b={r['id']:audited(r)['passed'] for r in right};assert a.keys()==b.keys()
 gained=[k for k in a if not a[k] and b[k]];lost=[k for k in a if a[k] and not b[k]]
 deltas=[int(b[k])-int(a[k]) for k in sorted(a)];rng=random.Random(2026120922)
 samples=sorted(sum(rng.choices(deltas,k=len(deltas)))/len(deltas) for _ in range(5000))
 discordant=len(gained)+len(lost)
 p=min(1,2*sum(math.comb(discordant,i) for i in range(min(len(gained),len(lost))+1))/2**discordant) if discordant else 1.0
 return {'gained':gained,'lost':lost,'difference':sum(deltas)/len(deltas),'paired_bootstrap_95':[samples[125],samples[4874]],'mcnemar_exact_two_sided_p':p}
