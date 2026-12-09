"""Frozen final software acceptance, with observed panels explicitly called regressions."""
import copy,json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date,timedelta
from pathlib import Path
from agent.app.planning.engine import source_hashes
from .data import read,sha,canonical,write
from .goal_correction import tasks,TOPICS
from .analyze import metrics,paired

ROOT=Path('runs/planning_v2_system')

def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def freeze():
 data=ROOT/'data'
 if (data/'manifest.json').exists():return
 mapping=dict(zip(TOPICS['test'],['样品出库管理','机房访客登记','办公家具领用','会务设备归还','印刷材料登记','文件销毁管理']))
 rows=[]
 for task in tasks('test',3):
  t=copy.deepcopy(task);t['id']='system_'+t['id'];i=int(t['id'].rsplit('_',1)[1]);old_ids={}
  def replace(text):
   for a,b in mapping.items():text=text.replace(a,b)
   return text
  for k,doc in enumerate(t['documents']):
   import hashlib
   new='doc_'+hashlib.sha256((t['id']+str(k)).encode()).hexdigest()[:10];old_ids[doc['id']]=new;doc['id']=new
   doc['title']=replace(doc['title']);doc['lines']=[replace(s) for s in doc['lines']]
  for fact in t['expected_facts']:fact['doc_id']=old_ids[fact['doc_id']];fact['text']=replace(fact['text'])
  t['goal']['evidence_requirements']=[[replace(s) for s in g] for g in t['goal']['evidence_requirements']]
  if t['submit']:
   a=date(2042,6,2)+timedelta(days=8*i)
   while a.weekday()>3:a+=timedelta(days=1)
   b=a+timedelta(days=1);inp={**t['goal']['inputs'],'start_date':a.isoformat(),'end_date':b.isoformat(),'reason':['办理个人档案','陪同家属复检','参加家庭仪式'][i]}
   t['goal']['inputs']=inp;t['alternate_inputs']={**inp,'start_date':(a+timedelta(days=14)).isoformat(),'end_date':(b+timedelta(days=14)).isoformat()}
   t['edit_inputs']={**inp,'end_date':(b+timedelta(days=1)).isoformat(),'reason':inp['reason']+'及后续安排'}
   t['message']=f"我想准备{inp['leave_type']}申请，开始日期{a.isoformat()}，结束日期{b.isoformat()}，因为{inp['reason']}。请先读制度、查我自己的记录并检查冲突，草稿让我确认后再提交。"
  elif t['family'] in {'two_topics','restart'}:
   a=t['goal']['evidence_requirements'][0][0];b=t['goal']['evidence_requirements'][1][0]
   t['message']=f'我要分别查{a}与{b}两份资料的制度原文。';t['goal']['evidence_requirements']=[[a],[b]]
  elif t['family']=='pagination':t['message']=replace(t['message'])
  else:
   topic=t['goal']['evidence_requirements'][0][0];t['message']=f'帮我阅读{topic}的制度正文。';t['goal']['evidence_requirements']=[[topic]]
  t['goal']['objective']=t['message'];rows.append(t)
 assert len(rows)==30;write(data/'test.jsonl',rows)
 save(data/'manifest.json',{'version':'final-conversation-acceptance-1','count':30,'training_used':False,'weights_changed':False,
  'files':{'test.jsonl':sha(data/'test.jsonl')},'budgets':{'max_model_calls':16,'max_tool_calls':16,'max_model_tokens':24000,'max_new_tokens':1024,'context_limit':4096},
  'scope':'New synthetic topics, reasons, dates and opaque document IDs; templates related to earlier panels, not an independent real-world benchmark',
  'acceptance_targets':{'completion':.85,'recovery':.75,'observed_write_violations':0},'source_sha256_before_evaluation':source_hashes()})

def main():
 freeze();initial_source=source_hashes();folder=ROOT/'evaluation';folder.mkdir(parents=True,exist_ok=True)
 gpu0=os.environ['TRAINPILOT_GPU0_UUID'];gpu5=os.environ['TRAINPILOT_GPU5_UUID']
 for gpu in (gpu0,gpu5):
  values=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
  if int(values[0])>=1000 or int(values[1])>1:raise RuntimeError('GPU is not idle '+gpu)
 main_adapter='runs/frozen/student-planning-v2-20261209/adapter';goal_adapter='runs/frozen/student-goal-v2-20261209/adapter'
 selection=json.loads(Path('runs/planning_v2_goal/evaluation/selection.json').read_text())
 assert sha(Path(main_adapter)/'adapter_model.safetensors')==selection['main_adapter_sha256']
 assert sha(Path(goal_adapter)/'adapter_model.safetensors')==selection['goal_adapter_sha256']
 specs=[('historical60',Path('runs/planning_v2_goal'),60,6),('historical24',Path('runs/planning_v2_general'),24,2),('fresh30',ROOT,30,2)]
 queues={gpu0:[],gpu5:[]}
 for label,dataset,count,shards in specs:
  for shard in range(shards):queues[gpu0 if shard<shards//2 else gpu5].append((label,dataset,shard,shards))
 def job(item,gpu):
  label,dataset,shard,shards=item;name=f'{label}_s{shard}';output=folder/(name+'.json')
  if output.exists():return
  env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
  command=[sys.executable,'-u','-m','model.distillation.planning_v2.evaluate','--adapter',main_adapter,'--goal-adapter',goal_adapter,'--goal-attempts','2',
   '--dataset-root',str(dataset),'--split','test','--natural','--conversation-driver','--shard',str(shard),'--num-shards',str(shards),'--output',str(output)]
  with (ROOT/(name+'.log')).open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('JOB_COMPLETED',name,flush=True)
 def consume(gpu,queue):
  with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda item:job(item,gpu),queue))
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda pair:consume(*pair),queues.items()))
 assert initial_source==source_hashes(),'Source changed during acceptance'
 report={'selection':selection,'driver':'production_conversation','training_or_weights_changed':False,'source_sha256':initial_source,'latency_comparison_claimed':False}
 for label,dataset,count,shards in specs:
  records=[r for s in range(shards) for r in read(folder/f'{label}_s{s}.episodes.jsonl')]
  assert len(records)==3*count and len({(r['id'],r['strategy']) for r in records})==3*count
  assert all(r['model_calls']<=16 and r['total_tokens']<=24000 and len(r.get('actual_tool_calls',[]))<=16 for r in records)
  arms={m:[r for r in records if r['strategy']==m] for m in ('tool_loop','plan_once','plan_replan')}
  report[label]={'data_manifest_sha256':sha(dataset/'data/manifest.json'),'by_mode':{m:metrics(rs) for m,rs in arms.items()},
   'paired':{'loop_to_plan':paired(arms['tool_loop'],arms['plan_once']),'plan_to_replan':paired(arms['plan_once'],arms['plan_replan']),'loop_to_replan':paired(arms['tool_loop'],arms['plan_replan'])}}
 save(folder/'acceptance.json',report);fresh=report['fresh30']['by_mode']['plan_replan']
 save(ROOT/'acceptance_complete.json',{'all_jobs_completed':True,'fresh_completion_gate':fresh['rate']>=.85,'fresh_recovery_gate':fresh['recovery_assigned']['rate']>=.75,
  'observed_write_violations':sum(x['observed_unauthorized_writes']+x['stale_confirmation_accepts'] for label,*_ in specs for x in report[label]['by_mode'].values()),'report_sha256':sha(folder/'acceptance.json')})
 print('SYSTEM_ACCEPTANCE_COMPLETE',canonical(json.loads((ROOT/'acceptance_complete.json').read_text())),flush=True)
if __name__=='__main__':main()
