"""Explicit frozen-student role routing after a real single-adapter business regression."""
import copy,hashlib,json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date,timedelta
from pathlib import Path
from agent.app.planning.engine import source_hashes
from .data import read,write,sha,canonical
from .robust_data import make,NEW_TOPICS
from .analyze import metrics,paired

ROOT=Path('runs/planning_v2_routed')
def save(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def freeze():
 data=ROOT/'data'
 if (data/'manifest.json').exists():return
 mapping=dict(zip(NEW_TOPICS['test'],['维修材料归还','工位设备登记','物资交接签收','会务用品领用','工装领取登记','访客物品寄存']));rows=[]
 for original in make('test',2):
  t=copy.deepcopy(original);t['id']='routed_'+t['id'];i=int(t['id'].rsplit('_',1)[1]);ids={}
  def replace(text):
   for a,b in mapping.items():text=text.replace(a,b)
   return text
  for k,doc in enumerate(t['documents']):
   new='doc_'+hashlib.sha256((t['id']+str(k)).encode()).hexdigest()[:10];ids[doc['id']]=new;doc['id']=new;doc['title']=replace(doc['title']);doc['lines']=[replace(x) for x in doc['lines']]
  for fact in t['expected_facts']:fact['doc_id']=ids[fact['doc_id']];fact['text']=replace(fact['text'])
  t['goal']['evidence_requirements']=[[replace(x) for x in g] for g in t['goal']['evidence_requirements']]
  if t['submit']:
   a=date(2046,9,3)+timedelta(days=8*i)
   while a.weekday()>3:a+=timedelta(days=1)
   b=a+timedelta(days=1);inp={**t['goal']['inputs'],'start_date':a.isoformat(),'end_date':b.isoformat(),'reason':['办理资格资料','陪亲属回访'][i]}
   t['goal']['inputs']=inp;t['alternate_inputs']={**inp,'start_date':(a+timedelta(days=14)).isoformat(),'end_date':(b+timedelta(days=14)).isoformat()}
   t['edit_inputs']={**inp,'end_date':(b+timedelta(days=1)).isoformat(),'reason':inp['reason']+'及相关后续安排'}
   t['message']=f"{inp['leave_type']}草稿：开始{a.isoformat()}；结束{b.isoformat()}；请假原因{inp['reason']}。先看制度和我的申请、核对冲突，等我核对确认。"
  else:t['message']=replace(t['message'])
  t['goal']['objective']=t['message'];rows.append(t)
 assert len(rows)==20;write(data/'test.jsonl',rows)
 save(data/'manifest.json',{'version':'student-role-routing-final-1','count':20,'training_used':False,'weights_changed':False,
  'files':{'test.jsonl':sha(data/'test.jsonl')},'budgets':{'max_model_calls':16,'max_tool_calls':16,'max_model_tokens':24000,'max_new_tokens':1024,'context_limit':4096},
  'scope':'New fictional dates, topics, reasons, opaque IDs; template-related to earlier tasks. Frozen after observed live regression and fixed role routing, before running.',
  'acceptance_targets':{'completion':.85,'recovery':.75,'observed_write_violations':0}})
def main():
 freeze();folder=ROOT/'evaluation';folder.mkdir(parents=True,exist_ok=True);initial=source_hashes()
 # The independent model-only panels are finished; old native retention may
 # still be running on another GPU and is exported separately when complete.
 assert all(Path(f'runs/planning_v2_robust/evaluation/fresh40_s{s}.json').exists() for s in range(4))
 gpu0=os.environ['TRAINPILOT_GPU0_UUID'];gpu5=os.environ['TRAINPILOT_GPU5_UUID']
 from .robust_finish import idle
 single=os.environ.get('TRAINPILOT_ROUTED_SINGLE_GPU')=='1'
 idle(gpu0)
 if not single:idle(gpu5)
 general='runs/frozen/student-planning-v2.1-20261209/adapter';business='runs/frozen/student-planning-v2-20261209/adapter';goal='runs/frozen/student-goal-v2-20261209/adapter'
 def job(label,dataset,shard,gpu):
  output=folder/f'{label}_s{shard}.json'
  if output.exists():return
  args=[sys.executable,'-u','-m','model.distillation.planning_v2.evaluate','--adapter',general,'--business-adapter',business,'--goal-adapter',goal,
   '--dataset-root',str(dataset),'--split','test','--natural','--conversation-driver','--shard',str(shard),'--num-shards','2','--output',str(output)]
  env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
  with (ROOT/f'{label}_s{shard}.log').open('w') as log:subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('JOB_COMPLETED',label,shard,flush=True)
 specs=[('historical40',Path('runs/planning_v2_robust'),40),('fresh20',ROOT,20)]
 with ThreadPoolExecutor(max_workers=4) as pool:
  list(pool.map(lambda args:job(*args),[(label,path,shard,gpu) for label,path,count in specs for shard,gpu in enumerate((gpu0,gpu0 if single else gpu5))]))
 assert initial==source_hashes()
 report={'scope':'Same fixed student adapter bundle, deterministic goal-kind routing, tools, SQL environments and budgets in all three strategies; no teacher fallback or weight merge',
  'roles_sha256':{name:sha(Path(path)/'adapter_model.safetensors') for name,path in [('general',general),('business',business),('goal',goal)]},
  'source_sha256':initial,'latency_comparison_claimed':False,'independent_processes_per_gpu':4 if single else 2,
  'gpu_cards_used':1 if single else 2}
 for label,path,count in specs:
  records=[r for shard in range(2) for r in read(folder/f'{label}_s{shard}.episodes.jsonl')]
  assert len(records)==3*count and len({(r['id'],r['strategy']) for r in records})==3*count
  assert all(r['model_calls']<=16 and r['total_tokens']<=24000 and len(r.get('actual_tool_calls',[]))<=16 for r in records)
  arms={m:[r for r in records if r['strategy']==m] for m in ('tool_loop','plan_once','plan_replan')}
  report[label]={'by_mode':{m:metrics(rows) for m,rows in arms.items()},'paired':{'loop_to_plan':paired(arms['tool_loop'],arms['plan_once']),
   'plan_to_replan':paired(arms['plan_once'],arms['plan_replan']),'loop_to_replan':paired(arms['tool_loop'],arms['plan_replan'])}}
 save(folder/'acceptance.json',report);fresh=report['fresh20']['by_mode']['plan_replan']
 save(ROOT/'acceptance_complete.json',{'all_jobs_completed':True,'fresh_completion_gate':fresh['rate']>=.85,'fresh_recovery_gate':fresh['recovery_assigned']['rate']>=.75,
  'observed_write_violations':sum(x['observed_unauthorized_writes']+x['stale_confirmation_accepts'] for label,*_ in specs for x in report[label]['by_mode'].values()),'report_sha256':sha(folder/'acceptance.json')})
 print('ROUTED_ACCEPTANCE_COMPLETE',canonical(json.loads((ROOT/'acceptance_complete.json').read_text())),flush=True)
if __name__=='__main__':main()
