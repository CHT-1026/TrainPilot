"""Additional fresh generic-document acceptance, frozen before running the compiler update."""
import copy,hashlib,json,re
from datetime import date,timedelta
from pathlib import Path
from .data import write,sha,canonical
from .goal_correction import tasks,TOPICS

ROOT=Path('runs/planning_v2_general')
def main():
 data=ROOT/'data'
 if (data/'manifest.json').exists():raise FileExistsError('preserve_generic_acceptance')
 topics=['证书借阅管理','设备巡检管理','仓库出入登记','会议资料归档','账号权限申领','人员访客登记']
 mapping=dict(zip(TOPICS['test'],topics));rows=[]
 allowed={'lookup','two_topics','empty','pagination','leave','conflict','edit','restart'}
 for t in tasks('test',3):
  if t['family'] not in allowed:continue
  t=copy.deepcopy(t);t['id']='generic_'+t['id'];i=int(t['id'].rsplit('_',1)[1]);old_docs={}
  def replace(text):
   for old,new in mapping.items():text=text.replace(old,new)
   return text
  for k,doc in enumerate(t['documents']):
   new='doc_'+hashlib.sha256((t['id']+str(k)).encode()).hexdigest()[:10];old_docs[doc['id']]=new;doc['id']=new
   doc['title']=replace(doc['title']);doc['lines']=[replace(s) for s in doc['lines']]
  for fact in t['expected_facts']:fact['doc_id']=old_docs[fact['doc_id']];fact['text']=replace(fact['text'])
  t['goal']['evidence_requirements']=[[replace(s) for s in group] for group in t['goal']['evidence_requirements']]
  if t['submit']:
   a=date(2041,4,2)+timedelta(days=8*i)
   while a.weekday()>3:a+=timedelta(days=1)
   b=a+timedelta(days=1);inp={**t['goal']['inputs'],'start_date':a.isoformat(),'end_date':b.isoformat(),'reason':['办理家庭登记','陪同亲属办证','参加个人培训'][i]}
   t['goal']['inputs']=inp;t['alternate_inputs']={**inp,'start_date':(a+timedelta(days=14)).isoformat(),'end_date':(b+timedelta(days=14)).isoformat()}
   t['edit_inputs']={**inp,'end_date':(b+timedelta(days=1)).isoformat(),'reason':inp['reason']+'并处理后续事务'}
   t['message']=f"请为我准备{a.year}年{a.month}月{a.day}日到{b.month}月{b.day}日的{inp['leave_type']}草稿，原因是{inp['reason']}。先读制度，查自己的申请和日期冲突，最后等我确认。"
  elif t['family'] in {'two_topics','restart'}:
   a=t['goal']['evidence_requirements'][0][0];b=t['goal']['evidence_requirements'][1][0]
   t['message']=f'分别查阅{a}和{b}两份制度的正文，把实际原文给我。';t['goal']['evidence_requirements']=[[a],[b]]
  elif t['family']=='pagination':t['message']=replace(t['message'])
  else:
   topic=t['goal']['evidence_requirements'][0][0];t['message']=f'请帮我查阅{topic}的相关制度原文。';t['goal']['evidence_requirements']=[[topic]]
  t['goal']['objective']=t['message'];rows.append(t)
 assert len(rows)==24;write(data/'test.jsonl',rows)
 manifest={'version':'generic-document-compiler-acceptance-1','count':24,'training_used':False,'weights_changed':False,
  'files':{'test.jsonl':sha(data/'test.jsonl')},'budgets':{'max_model_calls':16,'max_tool_calls':16,'max_model_tokens':24000,'max_new_tokens':1024,'context_limit':4096},
  'scope':'Fresh generic-document and confirmed leave tasks after observed public development probes; same frozen student role weights; no teacher fallback',
  'historical_60_rerun_is_not_fresh_acceptance':True,'acceptance_completion_target':.85}
 (data/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(canonical(manifest))
if __name__=='__main__':main()
