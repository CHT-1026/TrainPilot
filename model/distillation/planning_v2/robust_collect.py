"""Executed training-only teacher trajectories with preserved failures and bounded costs."""
import argparse,json
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from dotenv import dotenv_values
from .data import read,write,sha,canonical
from .collect import BoundedTeacher,rows_from
from .robust_data import ROOT
from .run import run

def main():
 p=argparse.ArgumentParser();p.add_argument('--env',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--retry-failed',action='store_true');a=p.parse_args()
 profile=dotenv_values(a.env);data=ROOT/'data';manifest=json.loads((data/'manifest.json').read_text());assert sha(data/'train.jsonl')==manifest['files']['train.jsonl']
 folder=ROOT/'teacher';folder.mkdir(parents=True,exist_ok=True)
 jobs=[(t,m) for t in read(data/'train.jsonl') for m in (['plan_replan','tool_loop'] if int(t['id'].rsplit('_',1)[1])<2 else ['plan_replan'])]
 def one(t,mode):
  file=folder/(t['id']+'_'+mode+'.json')
  if file.exists():
   previous=json.loads(file.read_text(encoding='utf-8'))
   if previous['passed'] or not a.retry_failed:return previous
   file=folder/(t['id']+'_'+mode+'_retry_body_v1.json')
   if file.exists():return json.loads(file.read_text(encoding='utf-8'))
  result=run(t,BoundedTeacher(profile),mode)
  file.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return result
 results=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(one,*job) for job in jobs]
  for future in as_completed(futures):
   r=future.result();results.append(r);print(canonical({'done':len(results),'total':len(jobs),'id':r['id'],'passed':r['passed'],'mode':r['strategy']}),flush=True)
 if a.retry_failed:
  import shutil
  for name in ('teacher_decisions.jsonl','teacher_summary.json'):
   archive=data/(Path(name).stem+'_initial'+Path(name).suffix)
   if not archive.exists():shutil.copy2(data/name,archive)
 rows=[row for r in results for row in rows_from(r)];write(data/'teacher_decisions.jsonl',rows)
 summary={'episodes':len(results),'passed':sum(r['passed'] for r in results),'accepted_decision_records':len(rows),'previous_test_trajectories_used':False,
  'teacher_model':profile['OPENAI_MODEL'],'api_attempts_this_process':BoundedTeacher.attempts,'reported_tokens_this_process':BoundedTeacher.reported_tokens,
  'teacher_decisions_sha256':sha(data/'teacher_decisions.jsonl')}
 if a.retry_failed:
  summary['initial_collection']=json.loads((data/'teacher_summary_initial.json').read_text(encoding='utf-8'))
  summary['retry_scope']='Previously failed training tasks after title/body verification correction; initial attempts preserved'
 (data/'teacher_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(canonical(summary),flush=True)
if __name__=='__main__':main()
