"""A separate training correction experiment; previous test panels remain regression only."""
import copy,hashlib,json,re
from datetime import date,timedelta
from pathlib import Path
from .data import write,read,sha,canonical
from .goal_correction import tasks,TOPICS

ROOT=Path('runs/planning_v2_robust')
NEW_TOPICS={'train':['物资领用登记','办公场地预约','打印设备借用','用车申请登记','访客通行登记','档案交接管理','课程资料领取','会议设备领用'],
 'val':['证卡申领管理','维修工单登记','宿舍物资归还','票据领取管理'],
 'test':['图书交接登记','样本借出管理','活动场地归还','机柜钥匙领用','工装归还管理','快递签收登记']}

def make(split,count):
 rows=[];mapping=dict(zip(TOPICS[split],NEW_TOPICS[split]))
 for t in tasks(split,count):
  t=copy.deepcopy(t);t['id']='robust_'+t['id'];i=int(t['id'].rsplit('_',1)[1]);old_ids={}
  def replace(text):
   for a,b in mapping.items():text=text.replace(a,b)
   return text
  for k,doc in enumerate(t['documents']):
   new='doc_'+hashlib.sha256((t['id']+str(k)).encode()).hexdigest()[:10];old_ids[doc['id']]=new;doc['id']=new
   doc['title']=replace(doc['title']);doc['lines']=[replace(x) for x in doc['lines']]
  for fact in t['expected_facts']:fact['doc_id']=old_ids[fact['doc_id']];fact['text']=replace(fact['text'])
  t['goal']['evidence_requirements']=[[replace(x) for x in g] for g in t['goal']['evidence_requirements']]
  if t['submit']:
   a=date({'train':2033,'val':2043,'test':2044}[split],9,3)+timedelta(days=9*i)
   while a.weekday()>3:a+=timedelta(days=1)
   b=a+timedelta(days=1);reason={'train':['处理家中杂务','陪亲属办理手续','参加家中活动','办理个人资料'],
    'val':['办理居住资料','陪同家人回访','参加家庭安排','处理家庭维修'],
    'test':['办理证件登记','陪同家属复查','参加个人考核','处理住宅事务']}[split][i%4]
   inp={**t['goal']['inputs'],'start_date':a.isoformat(),'end_date':b.isoformat(),'reason':reason};t['goal']['inputs']=inp
   t['alternate_inputs']={**inp,'start_date':(a+timedelta(days=14)).isoformat(),'end_date':(b+timedelta(days=14)).isoformat()}
   t['edit_inputs']={**inp,'end_date':(b+timedelta(days=1)).isoformat(),'reason':reason+'并完成后续安排'}
   t['message']=f"请准备{inp['leave_type']}草稿，开始{a.isoformat()}，结束{b.isoformat()}，原因是{reason}。先核对制度、我的申请和冲突，最后由我确认。"
  elif t['family'] in {'two_topics','restart'}:
   a=t['goal']['evidence_requirements'][0][0];b=t['goal']['evidence_requirements'][1][0]
   t['message']=f'分别阅读{a}和{b}两份资料的相关制度原文。';t['goal']['evidence_requirements']=[[a],[b]]
  elif t['family']=='pagination':t['message']=replace(t['message'])
  else:
   topic=t['goal']['evidence_requirements'][0][0]
   variants=[f'帮我阅读{topic}的制度正文。',f'请帮我查阅{topic}的相关制度原文。',
    f'我想核实{topic}，请找到资料并读原文。',f'阅读{topic}规定，交付可定位的正文。',
    f'查一下{topic}的办理时限，要制度原句。',f'{topic}需要几个工作日？给我相关条款。']
   t['message']=variants[i%len(variants)];t['goal']['evidence_requirements']=[[topic]+(['办理时限'] if i%len(variants)>=4 else [])]
  t['goal']['objective']=t['message'];rows.append(t)
 return rows

def main():
 data=ROOT/'data'
 if (data/'manifest.json').exists():raise FileExistsError('preserve_frozen_robust_splits')
 for split,n in [('train',8),('val',4),('test',4)]:write(data/f'{split}.jsonl',make(split,n))
 manifest={'version':'planning-generic-coverage-correction-1','counts':{'train':80,'val':40,'test':40},
  'files':{p.name:sha(p) for p in data.glob('*.jsonl')},'previous_tests_used_in_training':False,
  'selection':'Independent end-to-end rollout validation only, then earlier snapshot; old panels are historical regression',
  'candidates_updates':[50,100],'frozen_before_teacher_or_training':True,
  'initial_planning_sha256':'06f46f1f23baec12b52e5b6911791511433a346b468f8082ad640a8bf1f17374',
  'fixed_goal_sha256':'463264f38d5a6c2da5153096b3ce2259bc10cdf7dece0b72849bb7c6e66238a3',
  'budgets':{'max_model_calls':16,'max_tool_calls':16,'max_model_tokens':24000,'max_new_tokens':1024,'context_limit':4096},
  'acceptance_targets':{'completion':.85,'recovery':.75,'observed_write_violations':0},
  'scope':'Public fictional enterprise tools and SQL; template-related tasks, not a broad real-world accuracy benchmark'}
 (data/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(canonical(manifest))
if __name__=='__main__':main()
