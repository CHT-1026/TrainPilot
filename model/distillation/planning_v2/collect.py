"""Teacher actions over executed public simulations; preserve every attempted episode."""
import argparse,json,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from dotenv import dotenv_values
from .data import RUN,canonical,read,sha,write
from .sampler import APISampler
from .run import run

class BoundedTeacher(APISampler):
 lock=threading.Lock();attempts=0;reported_tokens=0
 def request(self,*a,**k):
  with self.lock:
   if BoundedTeacher.attempts>=1800 or BoundedTeacher.reported_tokens>=2200000:raise RuntimeError('TEACHER_RUN_BUDGET')
   BoundedTeacher.attempts+=1
  response=super().request(*a,**k)
  with self.lock:BoundedTeacher.reported_tokens+=response.get('usage',{}).get('total_tokens',0)
  return response

def one(task,mode,profile):
 folder=RUN/'teacher';folder.mkdir(parents=True,exist_ok=True);path=folder/(task['id']+'_'+mode+'.json')
 if path.exists():return json.loads(path.read_text(encoding='utf-8'))
 sampler=BoundedTeacher(profile);result=run(task,sampler,mode)
 path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return result

def signature(proposal):
 return canonical([{k:s.get(k,[] if k=='depends_on' else None) for k in ['id','tool','arguments','depends_on']}
                   for s in proposal.get('steps',[])])

def rows_from(result):
 if not result['passed']:return []
 accepted={e['revision']:e['proposal'] for e in result['events'] if e['kind']=='plan_accepted'}
 rejected={e['revision'] for e in result['events'] if e['kind']=='step_rejected'}
 rows=[]
 for index,record in enumerate(result['model_records']):
  message=record['response']['choices'][0]['message'];matched=False
  if record.get('tools'):
   selected=message.get('tool_calls') or []
   if selected:
    actions=[(x['function']['name'],json.loads(x['function']['arguments']) if isinstance(x['function']['arguments'],str) else x['function']['arguments']) for x in selected]
    for rev,plan in accepted.items():
     if rev not in rejected and len(plan['steps'])==len(actions) and all(s['tool']==name and s['arguments']==args for s,(name,args) in zip(plan['steps'],actions)):matched=True
  else:
   try:proposal=json.loads(message.get('content') or '')
   except ValueError:continue
   matched=any(rev not in rejected and signature(plan)==signature(proposal) for rev,plan in accepted.items())
  if not matched:continue
  cleaned={k:v for k,v in message.items() if k in {'role','content','tool_calls'}};cleaned['role']='assistant'
  if cleaned.get('tool_calls'):cleaned['tool_calls']=json.dumps(cleaned['tool_calls'],ensure_ascii=False,separators=(',',':'))
  messages=record['messages']+[cleaned]
  rows.append({'id':result['id']+'_'+result['strategy']+f'_{index}','group_id':result['id'],
      'family':result['family'],'messages':messages,'tools':json.dumps(record.get('tools'),ensure_ascii=False),
      'supervise_last_assistant':True,'retention_reference':False,'source':'executed_api_teacher_'+result['strategy']})
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--env',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--pilot',action='store_true');a=p.parse_args()
 manifest=json.loads((RUN/'data/manifest.json').read_text(encoding='utf-8'))
 assert sha(RUN/'data/train.jsonl')==manifest['files']['train.jsonl']
 profile=dotenv_values(a.env);tasks=read(RUN/'data/train.jsonl');jobs=[]
 for task in tasks:
  i=int(task['id'].rsplit('_',1)[1])
  if a.pilot and i!=0:continue
  if i<12:jobs.append((task,'plan_replan'))
  elif i<20:jobs.append((task,'tool_loop'))
 results=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(one,t,m,profile) for t,m in jobs]
  for future in as_completed(futures):
   r=future.result();results.append(r)
   print(canonical({'done':len(results),'total':len(jobs),'id':r['id'],'mode':r['strategy'],'passed':r['passed'],'status':r['status'],
                    'api_attempts':BoundedTeacher.attempts,'reported_tokens':BoundedTeacher.reported_tokens}),flush=True)
 if a.pilot:return
 rows=[row for result in results for row in rows_from(result)];write(RUN/'data/teacher_decisions.jsonl',rows)
 summary={'episodes':len(results),'passed':sum(r['passed'] for r in results),'unique_teacher_decisions':len(rows),
          'api_attempts_this_process':BoundedTeacher.attempts,'reported_tokens_this_process':BoundedTeacher.reported_tokens,
          'by_mode':{m:{'passed':sum(r['passed'] for r in results if r['strategy']==m),'total':sum(r['strategy']==m for r in results)} for m in ['tool_loop','plan_replan']},
          'teacher_decisions_sha256':sha(RUN/'data/teacher_decisions.jsonl')}
 (RUN/'data/teacher_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(canonical(summary),flush=True)
if __name__=='__main__':main()
