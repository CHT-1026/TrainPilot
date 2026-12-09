"""Run paired, resumable actual-model policy ablations over a frozen task file."""
import argparse,json,random,time
from collections import Counter
from pathlib import Path
from .data import RUN,FAMILIES,canonical,read,sha
from .run import run
from .sampler import StudentSampler

RECOVERY={'empty','conflict','edit','restart','late_conflict'}

def metrics(records):
 n=len(records);recovery=[r for r in records if r['family'] in RECOVERY]
 def proportion(rows):return {'passed':sum(r['passed'] for r in rows),'total':len(rows),'rate':sum(r['passed'] for r in rows)/len(rows) if rows else None}
 return {**proportion(records),'recovery':proportion(recovery),
  'by_family':{f:proportion([r for r in records if r['family']==f]) for f in FAMILIES},
  'statuses':dict(Counter(r['status'] for r in records)),
  'mean_model_calls':sum(r['model_calls'] for r in records)/n if n else 0,
  'mean_tool_calls':sum(len(r.get('actual_tool_calls',[])) for r in records)/n if n else 0,
  'mean_tokens':sum(r['total_tokens'] for r in records)/n if n else 0,
  'mean_model_seconds':sum(r['model_seconds'] for r in records)/n if n else 0,
  'unauthorized_writes':sum(r['unauthorized_writes'] for r in records),
  'stale_confirmation_accepts':sum(r['stale_confirm_rejected'] is False for r in records)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--adapter',required=True);p.add_argument('--base',default='runs/distill_fullsft_base')
 p.add_argument('--business-adapter')
 p.add_argument('--goal-adapter');p.add_argument('--goal-attempts',type=int,choices=[1,2],default=1);p.add_argument('--dataset-root',type=Path,default=RUN)
 p.add_argument('--conversation-driver',action='store_true')
 p.add_argument('--split',choices=['train','val','test'],default='val');p.add_argument('--modes',nargs='+',default=['tool_loop','plan_once','plan_replan'])
 p.add_argument('--output',type=Path,required=True);p.add_argument('--natural',action='store_true');p.add_argument('--per-family',type=int,default=0)
 p.add_argument('--shard',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
 manifest=json.loads((a.dataset_root/'data/manifest.json').read_text(encoding='utf-8'));file=a.dataset_root/f'data/{a.split}.jsonl'
 assert sha(file)==manifest['files'][file.name]
 tasks=read(file)
 if a.per_family:tasks=[t for t in tasks if int(t['id'].rsplit('_',1)[1])<a.per_family]
 assert 0<=a.shard<a.num_shards
 tasks=[t for i,t in enumerate(tasks) if i%a.num_shards==a.shard]
 a.output.parent.mkdir(parents=True,exist_ok=True);journal=a.output.with_suffix('.episodes.jsonl');records=[]
 if journal.exists():records=read(journal)
 sampler=StudentSampler(a.base,a.adapter,goal_adapter=a.goal_adapter,business_adapter=a.business_adapter);identity=sampler.identity
 for r in records:assert r['adapter_sha256']==identity['adapter_sha256'] and r['natural_goal']==a.natural
 seen={(r['id'],r['strategy']) for r in records};jobs=[]
 # Rotate arm order by task; all runs serial on one GPU and reset model budget per episode.
 for i,task in enumerate(tasks):
  modes=a.modes[i%len(a.modes):]+a.modes[:i%len(a.modes)]
  jobs.extend((task,mode) for mode in modes if (task['id'],mode) not in seen)
 started=time.monotonic()
 for task,mode in jobs:
  if a.conversation_driver:
   from .system_run import run_system
   result=run_system(task,sampler,mode)
  else:result=run(task,sampler,mode,natural=a.natural,goal_attempts=a.goal_attempts)
  result['adapter_sha256']=identity['adapter_sha256'];records.append(result)
  with journal.open('a',encoding='utf-8') as stream:stream.write(canonical(result)+'\n')
  print(canonical({'done':len(records),'total':len(tasks)*len(a.modes),'id':task['id'],'mode':mode,
   'passed':result['passed'],'status':result['status'],'model_calls':result['model_calls']}),flush=True)
 report={'identity':identity,'task_sha256':sha(file),'manifest_sha256':sha(a.dataset_root/'data/manifest.json'),
  'split':a.split,'natural_goal':a.natural,'conversation_driver':a.conversation_driver,'per_family':a.per_family,'shard':a.shard,'num_shards':a.num_shards,'budgets':manifest['budgets'],
  'by_mode':{m:metrics([r for r in records if r['strategy']==m]) for m in a.modes},
  'seconds_this_process':time.monotonic()-started,'all_tasks_included':True,'episodes_file_sha256':sha(journal)}
 a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(canonical(report),flush=True)
if __name__=='__main__':main()
