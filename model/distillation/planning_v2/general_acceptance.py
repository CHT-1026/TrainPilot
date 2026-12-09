"""Latest compiler: label observed 60 as regression and keep 24 fresh generic tasks separate."""
import json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .data import read,sha,canonical
from .analyze import metrics,paired
from .general_cases import ROOT

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
 gpu0=os.environ['TRAINPILOT_GPU0_UUID'];gpu5=os.environ['TRAINPILOT_GPU5_UUID'];folder=ROOT/'evaluation';folder.mkdir(parents=True,exist_ok=True)
 assert load('runs/planning_v2_goal/acceptance_complete.json')['all_jobs_completed']
 selection=load('runs/planning_v2_goal/evaluation/selection.json')
 main_adapter='runs/frozen/student-planning-v2-20261209/adapter';goal_adapter='runs/frozen/student-goal-v2-20261209/adapter'
 assert sha(Path(main_adapter)/'adapter_model.safetensors')==selection['main_adapter_sha256']
 assert sha(Path(goal_adapter)/'adapter_model.safetensors')==selection['goal_adapter_sha256']
 for gpu in (gpu0,gpu5):
  for _ in range(10):
   values=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
   if int(values[0])<1000 and int(values[1])<=1:break
   time.sleep(1)
  else:raise RuntimeError('GPU not idle '+gpu)
 def job(name,dataset,shard,num_shards,gpu):
  output=folder/(name+'.json')
  if output.exists():return
  env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
  command=[sys.executable,'-u','-m','model.distillation.planning_v2.evaluate','--adapter',main_adapter,'--goal-adapter',goal_adapter,
   '--goal-attempts','2','--dataset-root',str(dataset),'--split','test','--natural','--shard',str(shard),'--num-shards',str(num_shards),'--output',str(output)]
  with (ROOT/(name+'.log')).open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('JOB_COMPLETED',name,flush=True)
 queues={gpu0:[],gpu5:[]}
 for shard in range(6):
  gpu=gpu0 if shard<3 else gpu5
  queues[gpu].append((f'historical60_s{shard}',Path('runs/planning_v2_goal'),shard,6,gpu))
 for shard,gpu in enumerate((gpu0,gpu5)):queues[gpu].append((f'fresh24_s{shard}',ROOT,shard,2,gpu))
 def consume(queue):
  with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda x:job(*x),queue))
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(consume,queues.values()))
 report={'selection':selection,'training_or_weights_changed':False,'compiler':'explicit-document-subjects-v2',
  'fresh_manifest_sha256':sha(ROOT/'data/manifest.json'),'latency_comparison_claimed':False,
  'scope':'Same frozen role weights and hard budgets across each paired arm; historical rerun and fresh acceptance separated'}
 for label,pattern,count in [('historical60','historical60_s',60),('fresh24','fresh24_s',24)]:
  shards=range(6) if label=='historical60' else range(2)
  records=[r for s in shards for r in read(folder/f'{pattern}{s}.episodes.jsonl')]
  assert len(records)==3*count and len({(r['id'],r['strategy']) for r in records})==3*count
  assert all(r['model_calls']<=16 and r['total_tokens']<=24000 and len(r.get('actual_tool_calls',[]))<=16 for r in records)
  arms={m:[r for r in records if r['strategy']==m] for m in ('tool_loop','plan_once','plan_replan')}
  report[label]={'by_mode':{m:metrics(rs) for m,rs in arms.items()},'paired':{'loop_to_plan':paired(arms['tool_loop'],arms['plan_once']),
   'plan_to_replan':paired(arms['plan_once'],arms['plan_replan']),'loop_to_replan':paired(arms['tool_loop'],arms['plan_replan'])}}
 save(folder/'acceptance.json',report);fresh=report['fresh24']['by_mode']['plan_replan'];history=report['historical60']['by_mode']['plan_replan']
 save(ROOT/'acceptance_complete.json',{'all_jobs_completed':True,'fresh_completion_gate':fresh['rate']>=.85,'fresh_recovery_gate':fresh['recovery_assigned']['rate']>=.75,
  'historical_completion_gate':history['rate']>=.85,'observed_write_violations':sum(x['observed_unauthorized_writes']+x['stale_confirmation_accepts'] for y in ['fresh24','historical60'] for x in report[y]['by_mode'].values()),
  'report_sha256':sha(folder/'acceptance.json')})
 print('GENERIC_ACCEPTANCE_COMPLETE',canonical(load(ROOT/'acceptance_complete.json')),flush=True)
if __name__=='__main__':main()
