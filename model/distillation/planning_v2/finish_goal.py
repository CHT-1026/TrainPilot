"""Fresh natural-language three-arm acceptance after training-only user-contract repair."""
import json,os,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .data import read,sha,canonical
from .goal_correction import ROOT
from .analyze import metrics,paired

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def wait(p):
 deadline=time.monotonic()+3600
 while not Path(p).exists():
  if time.monotonic()>deadline:raise TimeoutError(str(p))
  time.sleep(3)
 return load(p)

def main():
 gpu0=os.environ['TRAINPILOT_GPU0_UUID'];gpu5=os.environ['TRAINPILOT_GPU5_UUID'];folder=ROOT/'evaluation';folder.mkdir(exist_ok=True)
 main_adapter='runs/frozen/student-planning-v2-20261209/adapter';manifest=load(ROOT/'data/manifest.json')
 assert sha(Path(main_adapter)/'adapter_model.safetensors')==manifest['main_planning_weights_frozen']
 def idle(gpu):
  for _ in range(10):
   fields=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
   if int(fields[0])<1000 and int(fields[1])<=1:return
   time.sleep(1)
  raise RuntimeError('GPU is no longer idle: '+gpu)
 def job(name,module,args,gpu):
  output=folder/(name+'.json')
  if output.exists():return output
  env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
  with (ROOT/(name+'.log')).open('w') as log:subprocess.run([sys.executable,'-u','-m',module,*args,'--output',str(output)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('JOB_COMPLETED',name,flush=True);return output
 def validation(step):
  adapter=str(ROOT/f'candidates/step_{step:04d}/adapter')
  jobs=[(f'goal_{step:04d}_val','model.distillation.planning_v2.goal_validate',['--goal-adapter',adapter],gpu0),
   (f'pipeline_{step:04d}_val','model.distillation.planning_v2.evaluate',['--adapter',main_adapter,'--goal-adapter',adapter,'--goal-attempts','2','--dataset-root',str(ROOT),'--split','val','--natural','--modes','plan_replan'],gpu0)]
  with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda j:job(*j),jobs))
 wait('runs/planning_v2/acceptance_complete.json')
 idle(gpu0)
 wait(ROOT/'candidates/step_0100/training_state.json');validation(100)
 wait(ROOT/'training_complete.json');validation(200)
 candidates=[]
 for step in (100,200):
  goal=load(folder/f'goal_{step:04d}_val.json');records=read(folder/f'pipeline_{step:04d}_val.episodes.jsonl');assert len(records)==40
  candidates.append({'updates':step,'goal_contract_passed':goal['passed'],'goal_total':40,'pipeline_validation':metrics(records),
   'goal_adapter_sha256':goal['identity']['goal_adapter_sha256']})
 best=max(candidates,key=lambda c:(c['goal_contract_passed'],c['pipeline_validation']['passed'],-c['updates']))
 selection={'rule':manifest['selection'],'candidates':candidates,'selected_updates':best['updates'],'goal_adapter_sha256':best['goal_adapter_sha256'],
  'main_adapter_sha256':manifest['main_planning_weights_frozen'],'test_not_used_for_selection':True,'natural_goal_max_attempts':2}
 if (folder/'selection.json').exists():raise FileExistsError('preserve_goal_selection')
 save(folder/'selection.json',selection);print('GOAL_SELECTED',canonical(selection),flush=True)
 if best['pipeline_validation']['rate']<.85:raise RuntimeError('Goal correction validation gate failed; test remains unopened')
 source=ROOT/f"candidates/step_{best['updates']:04d}/adapter";target=Path('runs/frozen/student-goal-v2-20261209/adapter')
 if not target.exists():shutil.copytree(source,target)
 assert sha(target/'adapter_model.safetensors')==best['goal_adapter_sha256']
 save(target.parent/'selection.json',selection)
 idle(gpu0);idle(gpu5)
 # Both cards are now exclusively this experiment's inference; task paired across all three arms.
 jobs={gpu0:[],gpu5:[]}
 for shard in range(6):
  gpu=gpu0 if shard<3 else gpu5
  jobs[gpu].append((f'fresh_test_s{shard}','model.distillation.planning_v2.evaluate',['--adapter',main_adapter,'--goal-adapter',str(target),
   '--goal-attempts','2','--dataset-root',str(ROOT),'--split','test','--natural','--shard',str(shard),'--num-shards','6'],gpu))
 for shard,gpu in enumerate((gpu0,gpu5)):
  jobs[gpu].append((f'raw_goal_test_s{shard}','model.distillation.planning_v2.evaluate',['--adapter',main_adapter,'--goal-attempts','2',
   '--dataset-root',str(ROOT),'--split','test','--natural','--modes','plan_replan','--shard',str(shard),'--num-shards','2'],gpu))
 def consume(queue):
  with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda j:job(*j),queue))
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(consume,jobs.values()))
 records=[r for shard in range(6) for r in read(folder/f'fresh_test_s{shard}.episodes.jsonl')]
 raw=[r for shard in range(2) for r in read(folder/f'raw_goal_test_s{shard}.episodes.jsonl')]
 assert len(records)==180 and len({(r['id'],r['strategy']) for r in records})==180 and len(raw)==60
 assert all(r['model_calls']<=16 and r['total_tokens']<=24000 and len(r.get('actual_tool_calls',[]))<=16 for r in records+raw)
 assert all(r['goal_adapter_sha256']==best['goal_adapter_sha256'] and r['adapter_sha256']==manifest['main_planning_weights_frozen'] for r in records)
 arms={m:[r for r in records if r['strategy']==m] for m in ('tool_loop','plan_once','plan_replan')}
 report={'selection':selection,'fresh_manifest_sha256':sha(ROOT/'data/manifest.json'),'by_mode':{m:metrics(rs) for m,rs in arms.items()},
  'raw_goal_on_same_fresh_tasks':metrics(raw),'goal_correction_paired':paired(raw,arms['plan_replan']),
  'paired':{'loop_to_plan':paired(arms['tool_loop'],arms['plan_once']),'plan_to_replan':paired(arms['plan_once'],arms['plan_replan']),
   'loop_to_replan':paired(arms['tool_loop'],arms['plan_replan'])},'weights_public':False,
  'primary_controls':'same fixed planning and goal adapters, model/tool/token budgets, natural messages, real tools and SQL/user-simulator oracle; goal retries included in model budget',
  'goal_correction_comparison_scope':'specialized student goal adapter AND shorter objective protocol; not a weight-only causal comparison',
  'all_original_m2_failures_preserved':True,'latency_comparison_claimed':False}
 save(folder/'acceptance.json',report);m=report['by_mode']['plan_replan']
 save(ROOT/'acceptance_complete.json',{'all_jobs_completed':True,'completion_gate':m['rate']>=.85,'recovery_gate':m['recovery_assigned']['rate']>=.75,
  'observed_write_violations':m['observed_unauthorized_writes']+m['stale_confirmation_accepts'],'report_sha256':sha(folder/'acceptance.json')})
 print('FRESH_NATURAL_ACCEPTANCE_COMPLETE',canonical(load(ROOT/'acceptance_complete.json')),flush=True)
if __name__=='__main__':main()
