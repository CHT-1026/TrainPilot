"""Select on frozen validation only, then execute all test arms and old-capability checks."""
import argparse,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .data import RUN,read,sha,canonical
from .analyze import metrics,paired

GPU0=os.environ.get('TRAINPILOT_GPU0_UUID')
GPU5=os.environ.get('TRAINPILOT_GPU5_UUID')
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def job(name,module,args,gpu):
 output=RUN/'evaluation'/(name+'.json')
 if output.exists():return output
 env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
 with (RUN/(name+'.log')).open('w') as log:
  subprocess.run([sys.executable,'-u','-m',module,*args,'--output',str(output)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('JOB_COMPLETED',name,flush=True);return output

def wait_file(path,seconds=5400):
 deadline=time.monotonic()+seconds
 while not Path(path).exists():
  if time.monotonic()>deadline:raise TimeoutError(str(path))
  time.sleep(3)
 return load(path)

def check_idle(gpu):
 fields=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
 assert int(fields[0])<1000 and int(fields[1])<=1,(gpu,fields)

def main():
 if not GPU0 or not GPU5 or GPU0==GPU5:raise ValueError('Set two separately checked idle GPU UUIDs in TRAINPILOT_GPU0_UUID / TRAINPILOT_GPU5_UUID')
 folder=RUN/'evaluation';folder.mkdir(exist_ok=True)
 protocol=load(RUN/'selection_protocol.json');assert protocol['candidate_updates']==[200,400]
 wait_file(RUN/'training_capped.json');time.sleep(2);check_idle(GPU0)
 # Separate model processes preserve batch=1 numerical behavior; share only this experiment's GPU.
 jobs=[]
 for shard in (0,1):
  jobs.append((f'step_0400_val_s{shard}','model.distillation.planning_v2.evaluate',
   ['--adapter',str(RUN/'candidates/step_0400/adapter'),'--split','val','--modes','plan_replan','--shard',str(shard),'--num-shards','2'],GPU0))
 for step in (200,400):
  jobs.append((f'step_{step:04d}_development','model.distillation.tool_learning.retention',
   ['--adapter',str(RUN/f'candidates/step_{step:04d}/adapter'),'--panel','development'],GPU0))
 with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda j:job(*j),jobs))
 wait_file(folder/'step_0200_val.json');time.sleep(2);check_idle(GPU5)
 if (folder/'selection.json').exists():raise FileExistsError('Preserve a completed selection; do not retune on test')
 candidates=[]
 baseline=load('runs/tool_distill_v4/evaluation/round_03_development.json')
 for step in (200,400):
  sources=[folder/'step_0200_val.episodes.jsonl'] if step==200 else [folder/f'step_0400_val_s{s}.episodes.jsonl' for s in (0,1)]
  records=[r for source in sources for r in read(source)]
  assert len(records)==40 and len({r['id'] for r in records})==40
  development=load(folder/f'step_{step:04d}_development.json');m=metrics(records)
  before={r['id']:r['passed'] for r in baseline['records']};after={r['id']:r['passed'] for r in development['records']};assert before.keys()==after.keys()
  lost=[k for k in before if before[k] and not after[k]]
  digest=sha(RUN/f'candidates/step_{step:04d}/adapter/adapter_model.safetensors')
  assert all(r['adapter_sha256']==digest for r in records)
  candidates.append({'updates':step,'metrics':m,'development_passed':development['passed'],'development_total':development['total'],
   'old_correct_lost':lost,'adapter_sha256':digest,'validation_journal_sha256':[sha(p) for p in sources]})
 best=max(candidates,key=lambda c:(c['metrics']['passed'],c['metrics']['recovery_assigned']['passed'],c['development_passed'],-c['updates']))
 adapter=str(RUN/f"candidates/step_{best['updates']:04d}/adapter")
 selection={'protocol_sha256':sha(RUN/'selection_protocol.json'),'rule':protocol['selection'],'candidates':candidates,
  'selected_updates':best['updates'],'adapter':adapter,'adapter_sha256':best['adapter_sha256'],'test_opened_after_selection':True}
 save(folder/'selection.json',selection);print('SELECTED',canonical(selection),flush=True)
 # Both equivalent 48 GiB GPUs were checked idle; use four independent processes per GPU.
 # Each test task runs all three arms on the same GPU, with rotated order and identical hard budgets.
 queues={GPU0:[],GPU5:[]}
 for shard in range(8):
  gpu=GPU0 if shard<4 else GPU5
  queues[gpu].append((f'test_s{shard}','model.distillation.planning_v2.evaluate',
   ['--adapter',adapter,'--split','test','--shard',str(shard),'--num-shards','8'],gpu))
 for shard,gpu in enumerate((GPU0,GPU5)):
  queues[gpu].append((f'natural_test_s{shard}','model.distillation.planning_v2.evaluate',
   ['--adapter',adapter,'--split','test','--natural','--per-family','3','--modes','plan_replan','--shard',str(shard),'--num-shards','2'],gpu))
 queues[GPU0].append(('candidate_old_tools','model.distillation.tool_learning.evaluate',
  ['--adapter',adapter,'--split','test','--tasks-file','runs/tool_distill_v4/data/tasks_test.jsonl'],GPU0))
 queues[GPU5].append(('candidate_old_regression','model.distillation.tool_learning.retention',['--adapter',adapter,'--panel','regression'],GPU5))
 queues[GPU5].append(('candidate_old_opaque','model.distillation.evaluate',
  ['--adapter',adapter,'--base','runs/distill_fullsft_base','--data-dir','runs/distill_glm53_round2/data','--dataset-format','round2','--panel','opaque_test'],GPU5))
 def consume(jobs):
  with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda j:job(*j),jobs))
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(consume,list(queues.values())))
 records=[r for s in range(8) for r in read(folder/f'test_s{s}.episodes.jsonl')]
 natural=[r for s in range(2) for r in read(folder/f'natural_test_s{s}.episodes.jsonl')]
 assert len(records)==360 and len({(r['id'],r['strategy']) for r in records})==360
 assert len(natural)==30 and len({r['id'] for r in natural})==30
 assert all(r['adapter_sha256']==best['adapter_sha256'] for r in records+natural)
 assert all(r['model_calls']<=16 and r['total_tokens']<=24000 and len(r.get('actual_tool_calls',[]))<=16 for r in records+natural)
 arms={m:[r for r in records if r['strategy']==m] for m in ('tool_loop','plan_once','plan_replan')}
 report={'selection':selection,'data_manifest_sha256':sha(RUN/'data/manifest.json'),
  'by_mode':{m:metrics(rs) for m,rs in arms.items()},'natural_end_to_end':metrics(natural),
  'paired':{'loop_to_plan':paired(arms['tool_loop'],arms['plan_once']),'plan_to_replan':paired(arms['plan_once'],arms['plan_replan']),
    'loop_to_replan':paired(arms['tool_loop'],arms['plan_replan'])},
  'inference_batch_size':1,'independent_processes_per_gpu':4,'gpu_uuids':[GPU0,GPU5],
  'primary_controls':'same immutable adapter, tools, SQL/corpus environments, user simulator, goals, hard call/token/tool budgets; task-paired GPU and rotated arm order',
  'latency_comparison_claimed':False,'test_episodes':360,'natural_episodes':30,
  'old_candidate':{name:{k:v for k,v in load(folder/(name+'.json')).items() if k!='records'} for name in ['candidate_old_tools','candidate_old_regression','candidate_old_opaque']}}
 save(folder/'acceptance.json',report)
 gates=report['by_mode']['plan_replan'];save(RUN/'acceptance_complete.json',{'adapter_sha256':best['adapter_sha256'],
  'all_jobs_completed':True,'completion_gate':gates['rate']>=.85,'recovery_gate':gates['recovery_assigned']['rate']>=.75,
  'observed_write_violations':gates['observed_unauthorized_writes']+gates['stale_confirmation_accepts'],'report_sha256':sha(folder/'acceptance.json')})
 print('ALL_ACCEPTANCE_COMPLETED',canonical(load(RUN/'acceptance_complete.json')),flush=True)
if __name__=='__main__':main()
