"""Check user-contract fields against independent validation labels before tool execution."""
import argparse,json
from pathlib import Path
from agent.app.planning.natural import NaturalGoalInterpreter
from agent.app.planning.contracts import compile_user_goal
from .data import read,sha,canonical
from .goal_correction import ROOT
from .policy import Policy
from .sampler import StudentSampler

def correct(goal,task):
 expected=task['goal'];g=goal.model_dump()
 fields=(g['kind']==expected['kind'] and g['inputs']==expected['inputs'] and g['min_documents']==expected['min_documents'] and g['as_of']==expected['as_of'])
 if task['submit']:
  allowed={expected['inputs']['leave_type'],'请假规定'}
  topics=all(set(group)<=allowed and expected['inputs']['leave_type'] in group for group in g['evidence_requirements'])
 else:
  topics=len(g['evidence_requirements'])==len(expected['evidence_requirements']) and all(any(set(required)<=set(actual)<=set(required)|{'办理时限'} for actual in g['evidence_requirements']) for required in expected['evidence_requirements'])
 return fields and topics

def main():
 p=argparse.ArgumentParser();p.add_argument('--goal-adapter',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'));source=ROOT/'data/val.jsonl';assert sha(source)==manifest['files']['val.jsonl']
 sampler=StudentSampler('runs/distill_fullsft_base','runs/frozen/student-planning-v2-20261209/adapter',goal_adapter=a.goal_adapter)
 probe=[{'role':'user','content':'输出JSON：{"test":1}。'}]
 before=sampler.request(probe,None,16,30)['choices'][0]['message']['content']
 with sampler.goal_scope():sampler.request(probe,None,16,30)
 after=sampler.request(probe,None,16,30)['choices'][0]['message']['content']
 assert before==after,'Goal adapter leaked into the planning adapter'
 policy=Policy(sampler,'plan_replan');records=[]
 for task in read(source):
  sampler.reset();passed=False;error=None
  try:
   decision,_=NaturalGoalInterpreter(policy,max_attempts=2).interpret(task['message'],today=task['today'])
   if decision.action=='start':
    goal,_=compile_user_goal(decision.goal,task['message']);passed=correct(goal,task)
  except Exception as exc:error=type(exc).__name__
  records.append({'id':task['id'],'family':task['family'],'passed':passed,'error':error,'calls':sampler.calls,'tokens':sampler.tokens,'model_records':sampler.records})
  if len(records)%10==0:print(canonical({'done':len(records),'passed':sum(r['passed'] for r in records)}),flush=True)
 report={'identity':sampler.identity,'passed':sum(r['passed'] for r in records),'total':len(records),'source_sha256':sha(source),'records':records,
  'checks':'kind, exact user input fields, document count, date scope, bounded subject/content requirements','adapter_routing_isolation_probe':True}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(canonical({k:v for k,v in report.items() if k!='records'}),flush=True)
if __name__=='__main__':main()
