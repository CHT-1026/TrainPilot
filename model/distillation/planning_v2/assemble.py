"""Training-only executed decisions, gold user contracts and frozen old-capability replay."""
import copy,hashlib,json,random
from collections import Counter
from agent.app.planning.natural import GOAL_SYSTEM,goal_context
from agent.app.planning.schema import Goal
from .data import RUN,canonical,read,write,sha

def goal_rows(tasks):
 rows=[]
 def add(task,label,message,active=None,action='start',changes=None,goal=None):
  target={'action':action,'goal':None,'changes':changes or {},'question':''}
  if action=='start':
   target['goal']=copy.deepcopy(goal or task['goal']);target['goal']['objective']=message
  rows.append({'id':task['id']+'_'+label,'group_id':task['id'],'family':task['family'],
   'messages':[{'role':'system','content':GOAL_SYSTEM},
    {'role':'user','content':json.dumps(goal_context(message,Goal.model_validate(active) if active else None,today=task['today']),ensure_ascii=False,separators=(',',':'))},
    {'role':'assistant','content':json.dumps(target,ensure_ascii=False,separators=(',',':'))}],
   'tools':'null','supervise_last_assistant':True,'retention_reference':False,'source':'gold_user_contract'})
 for task in tasks:
  add(task,'initial_goal',task['message'])
  if task['submit']:
   inp=task['goal']['inputs'];a=inp['start_date'].split('-');b=inp['end_date'].split('-')
   message=f"{a[0]}年{int(a[1])}月{int(a[2])}日到{int(b[1])}月{int(b[2])}日想请{inp['leave_type']}，原因是{inp['reason']}。先核对制度及我的申请并检查冲突，准备好再让我确认。"
   add(task,'chinese_goal',message)
   for key in ('alternate_inputs','edit_inputs'):
    new=task[key];changes={k:v for k,v in new.items() if inp[k]!=v}
    message=f"开始日期改为{new['start_date']}，结束日期改为{new['end_date']}，原因改为{new['reason']}，假别仍为{new['leave_type']}。"
    # The interpreter may echo explicit unchanged fields as well as changed ones.
    add(task,key,message,active=task['goal'],action='update',changes=new)
   missing=copy.deepcopy(task['goal']);missing['inputs']={k:'' for k in inp};missing['evidence_requirements']=[['请假']]
   add(task,'missing_inputs','我想请假，先查制度再帮我准备草稿，提交之前让我确认。',goal=missing)
  if task['family']=='restart':
   add(task,'continue','继续完成刚才的任务',active=task['goal'],action='continue')
   add(task,'cancel','取消刚才的任务',active=task['goal'],action='cancel')
 return rows

def main():
 data=RUN/'data'
 if (data/'assembly.json').exists():raise FileExistsError('training_mixture_already_frozen')
 manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
 for name,digest in manifest['files'].items():assert sha(data/name)==digest
 teacher=read(data/'teacher_decisions.jsonl');goals=goal_rows(read(data/'train.jsonl'))
 # Only historical TRAINING sources. Their development/test panels remain untouched.
 old=read('runs/distill_glm53_round2/data/train.jsonl')
 tools=[r for r in read('runs/tool_distill_v4/data/round_03_train.jsonl') if r.get('tools') and not r.get('retention_reference',False)]
 rng=random.Random(2026120921);rng.shuffle(old);rng.shuffle(tools)
 rows=[]
 for repeat in range(5):
  rows.extend({**r,'id':r['id']+f'_r{repeat}'} for r in teacher)
 for repeat in range(3):
  rows.extend({**r,'id':r['id']+f'_r{repeat}'} for r in goals)
 for category,items,limit in [('old_business',old,1280),('old_native',tools,640)]:
  for i,row in enumerate(items[:limit]):
   rows.append({**row,'id':f'{category}_{i}','group_id':f'{category}_{i}','family':category,
    'tools':row.get('tools') or 'null','source':category+'_training_replay',
    'retention_reference':True,'supervise_last_assistant':True})
 # Internal CE groups are split from the training scenario pool, with every repeat excluded from SFT.
 # The independent 40-task rollout validation alone selects the epoch.
 ce_groups={t['id'] for t in read(data/'train.jsonl') if int(hashlib.sha256(t['id'].encode()).hexdigest()[:8],16)%20==0}
 monitor=[r for r in teacher+goals if r['group_id'] in ce_groups]
 rows=[r for r in rows if r['group_id'] not in ce_groups]
 rng.shuffle(rows);write(data/'sft_train.jsonl',rows)
 write(data/'train_ce_monitor.jsonl',monitor)
 cfg={'model':'runs/distill_fullsft_base','data_path':(data/'sft_train.jsonl').as_posix(),
  'validation_data_path':(data/'train_ce_monitor.jsonl').as_posix(),'output_dir':(RUN/'student').as_posix(),
  'init_adapter':(RUN/'expanded_tool_v4/adapter').as_posix(),'epochs':2,'batch_size':4,'accumulation_steps':2,
  'max_length':4096,'learning_rate':1.2e-5,'weight_decay':0.01,'optimizer':'adamw','grad_clip':1.0,
  'device':'cuda','dtype':'bfloat16','seed':2026120921,'cpu_threads':4,'log_steps':25,'save_steps':100,
  'save_training_state':True,'save_epoch_adapters':True,
  'retention_adapter':'runs/frozen/student-tool-distill-v4-20261205/adapter','retention_kl_weight':1.5,'retention_temperature':1.0}
 (RUN/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
 summary={'unique_teacher_decisions':len(teacher),'unique_gold_contracts':len(goals),'weighted_train_rows':len(rows),
  'sources':dict(Counter(r['source'] for r in rows)),'ce_groups':sorted(ce_groups),'ce_monitor_is_training_subset':False,
  'heldout_used_in_training':False,'teacher_api_logits_used':False,'method':'executed-trajectory and output SFT; frozen old-student replay KL',
  'sft_sha256':sha(data/'sft_train.jsonl'),'config_sha256':sha(RUN/'config.json')}
 (data/'assembly.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(canonical(summary))
if __name__=='__main__':main()
