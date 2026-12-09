"""Validation-only selection, followed by fresh acceptance and explicitly historical regressions."""
import json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from agent.app.planning.engine import source_hashes
from .data import read,sha,canonical
from .analyze import metrics,paired
from .robust_data import ROOT

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def idle(gpu):
 for _ in range(30):
  values=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
  if int(values[0])<1000 and int(values[1])<=1:return
  time.sleep(1)  # Process exit and GPU utilization sampling need a short drain period.
 raise RuntimeError('GPU not idle '+gpu)
def wait(path):
 deadline=time.monotonic()+7200
 while not Path(path).exists():
  if time.monotonic()>deadline:raise TimeoutError(str(path))
  time.sleep(2)

def main():
 gpu0=os.environ['TRAINPILOT_GPU0_UUID'];gpu5=os.environ['TRAINPILOT_GPU5_UUID'];folder=ROOT/'evaluation';folder.mkdir(parents=True,exist_ok=True)
 initial_source=source_hashes();goal='runs/frozen/student-goal-v2-20261209/adapter'
 manifest=load(ROOT/'data/manifest.json');assert sha(Path(goal)/'adapter_model.safetensors')==manifest['fixed_goal_sha256']
 def job(name,args,gpu,module='model.distillation.planning_v2.evaluate'):
  output=folder/(name+'.json')
  if output.exists():return
  env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
  with (ROOT/(name+'.log')).open('w') as log:subprocess.run([sys.executable,'-u','-m',module,*args,'--output',str(output)],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
  print('JOB_COMPLETED',name,flush=True)
 def validate(adapter,label):
  idle(gpu5)
  with ThreadPoolExecutor(max_workers=4) as pool:
   list(pool.map(lambda shard:job(f'{label}_val_s{shard}',['--adapter',adapter,'--goal-adapter',goal,'--dataset-root',str(ROOT),'--split','val','--natural','--conversation-driver',
     '--modes','plan_replan','--shard',str(shard),'--num-shards','4'],gpu5),range(4)))
  records=[r for s in range(4) for r in read(folder/f'{label}_val_s{s}.episodes.jsonl')];assert len(records)==40
  return metrics(records)
 baseline=validate('runs/frozen/student-planning-v2-20261209/adapter','previous')
 candidates=[]
 for step in manifest['candidates_updates']:
  adapter=ROOT/f'candidates/step_{step:04d}/adapter';wait(adapter/'adapter_model.safetensors')
  result=validate(str(adapter),f'step_{step:04d}')
  candidates.append({'updates':step,'metrics':result,'adapter':str(adapter),'adapter_sha256':sha(adapter/'adapter_model.safetensors')})
 wait(ROOT/'training_complete.json');idle(gpu0);idle(gpu5)
 if (folder/'selection.json').exists():raise FileExistsError('Do not retune after acceptance')
 chosen=max(candidates,key=lambda c:(c['metrics']['passed'],c['metrics']['recovery_assigned']['passed'],-c['updates']))
 selection={'rule':manifest['selection'],'baseline':baseline,'candidates':candidates,'selected_updates':chosen['updates'],
  'adapter':chosen['adapter'],'adapter_sha256':chosen['adapter_sha256'],'goal_adapter_sha256':manifest['fixed_goal_sha256'],'test_opened_after_selection':True}
 save(folder/'selection.json',selection);print('ROBUST_SELECTED',canonical(selection),flush=True)
 adapter=chosen['adapter'];queues={gpu0:[],gpu5:[]}
 specs=[('primary120',Path('runs/planning_v2'),120,8,False),('fresh40',ROOT,40,4,True),
        ('historical60',Path('runs/planning_v2_goal'),60,6,True),('historical24',Path('runs/planning_v2_general'),24,2,True),('historical30',Path('runs/planning_v2_system'),30,2,True)]
 for label,dataset,count,shards,natural in specs:
  for shard in range(shards):
   gpu=gpu0 if shard<shards//2 else gpu5
   args=['--adapter',adapter,'--dataset-root',str(dataset),'--split','test','--shard',str(shard),'--num-shards',str(shards)]
   if natural:args+=['--goal-adapter',goal,'--natural','--conversation-driver']
   queues[gpu].append((f'{label}_s{shard}',args,gpu))
 queues[gpu0]+=[('candidate_development',['--adapter',adapter,'--panel','development'],gpu0,'model.distillation.tool_learning.retention'),
  ('candidate_old_regression',['--adapter',adapter,'--panel','regression'],gpu0,'model.distillation.tool_learning.retention')]
 queues[gpu5]+=[('candidate_old_tools',['--adapter',adapter,'--split','test','--tasks-file','runs/tool_distill_v4/data/tasks_test.jsonl'],gpu5,'model.distillation.tool_learning.evaluate'),
  ('candidate_old_opaque',['--adapter',adapter,'--base','runs/distill_fullsft_base','--data-dir','runs/distill_glm53_round2/data','--dataset-format','round2','--panel','opaque_test'],gpu5,'model.distillation.evaluate')]
 def consume(queue):
  with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda args:job(*args),queue))
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(consume,queues.values()))
 assert initial_source==source_hashes(),'Source changed during evaluation'
 report={'selection':selection,'source_sha256':initial_source,'training_data_manifest_sha256':sha(ROOT/'data/manifest.json'),
  'primary_scope':'Observed historical fixed-goal contracts, same newly selected adapter in all arms',
  'fresh_scope':'Production conversation controller on new frozen 40 tasks; templates remain related to earlier panels',
  'latency_comparison_claimed':False,'independent_processes_per_gpu':4,'inference_batch_size':1,'goal_model_calls_included_in_budget':True}
 for label,dataset,count,shards,natural in specs:
  records=[r for s in range(shards) for r in read(folder/f'{label}_s{s}.episodes.jsonl')]
  assert len(records)==3*count and len({(r['id'],r['strategy']) for r in records})==3*count
  assert all(r['model_calls']<=16 and r['total_tokens']<=24000 and len(r.get('actual_tool_calls',[]))<=16 for r in records)
  arms={m:[r for r in records if r['strategy']==m] for m in ('tool_loop','plan_once','plan_replan')}
  report[label]={'by_mode':{m:metrics(rows) for m,rows in arms.items()},'paired':{'loop_to_plan':paired(arms['tool_loop'],arms['plan_once']),
   'plan_to_replan':paired(arms['plan_once'],arms['plan_replan']),'loop_to_replan':paired(arms['tool_loop'],arms['plan_replan'])}}
 save(folder/'acceptance.json',report);fresh=report['fresh40']['by_mode']['plan_replan']
 save(ROOT/'acceptance_complete.json',{'all_jobs_completed':True,'fresh_completion_gate':fresh['rate']>=.85,'fresh_recovery_gate':fresh['recovery_assigned']['rate']>=.75,
  'observed_write_violations':sum(x['observed_unauthorized_writes']+x['stale_confirmation_accepts'] for label,*_ in specs for x in report[label]['by_mode'].values()),
  'report_sha256':sha(folder/'acceptance.json')});print('ROBUST_ACCEPTANCE_COMPLETE',canonical(load(ROOT/'acceptance_complete.json')),flush=True)
if __name__=='__main__':main()
