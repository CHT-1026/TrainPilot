"""Action-only correction SFT with input-disjoint monitoring and old-student replay KL."""
import copy,hashlib,json,random
from collections import Counter
from .data import read,write,sha,canonical
from .robust_data import ROOT

def prompt_key(row):return hashlib.sha256(canonical({'messages':row['messages'][:-1],'tools':row.get('tools') or 'null'}).encode()).hexdigest()

def model_columns(row):
 """Exclude heterogeneous grading metadata from Arrow; it is never a model input."""
 keys=('id','group_id','family','messages','tools','source','retention_reference','supervise_last_assistant')
 return {k:row[k] for k in keys if k in row}

def verified_title_context(rows,tasks):
 """Normalize source metadata only; original executed teacher journals remain immutable."""
 maps={t['id']:{d['id']:d['title'] for d in t['documents']} for t in tasks};result=[]
 for original in rows:
  row=copy.deepcopy(original);titles=maps[row['group_id']]
  for message in row['messages'][:-1]:
   if message['role']!='user':continue
   try:context=json.loads(message['content'])
   except (ValueError,TypeError):continue
   if not isinstance(context,dict) or 'completed' not in context:continue
   for observation in context['completed']:
    for key in ('hits','segments'):
     for item in observation['result'].get(key,[]):
      if item['doc_id'] in titles:item['title']=titles[item['doc_id']]
   message['content']=json.dumps(context,ensure_ascii=False,separators=(',',':'))
  result.append(row)
 return result

def main():
 data=ROOT/'data'
 if (data/'assembly.json').exists():raise FileExistsError('preserve_robust_mixture')
 teacher=verified_title_context(read(data/'teacher_decisions.jsonl'),read(data/'train.jsonl'))
 old=verified_title_context(read('runs/planning_v2/data/teacher_decisions.jsonl'),read('runs/planning_v2/data/train.jsonl'))
 rng=random.Random(2026120967);replays=[]
 for source,path,limit in [('old_business','runs/distill_glm53_round2/data/train.jsonl',256),('old_native','runs/tool_distill_v4/data/round_03_train.jsonl',128)]:
  pool=read(path)
  if source=='old_native':pool=[r for r in pool if r.get('tools') and not r.get('retention_reference',False)]
  rng.shuffle(pool)
  replays.extend({**r,'id':source+str(i),'group_id':source+str(i),'source':source+'_training_replay','retention_reference':True,'supervise_last_assistant':True,'tools':r.get('tools') or 'null'} for i,r in enumerate(pool[:limit]))
 ce_groups={r['group_id'] for r in teacher if int(hashlib.sha256(r['group_id'].encode()).hexdigest()[:8],16)%20==0}
 # Keep complete trajectories together, and close over identical prompts shared
 # by different recovery families. Monitoring never selects the checkpoint.
 while True:
  ce_keys={prompt_key(r) for r in teacher if r['group_id'] in ce_groups}
  expanded=ce_groups|{r['group_id'] for r in teacher if prompt_key(r) in ce_keys}
  if expanded==ce_groups:break
  ce_groups=expanded
 assert ce_keys,'Need nonempty monitor'
 monitor=[r for r in teacher if r['group_id'] in ce_groups]
 rows=[]
 for repeat in range(5):rows.extend({**r,'id':r['id']+f'_robust_r{repeat}','retention_reference':False} for r in teacher if r['group_id'] not in ce_groups)
 for repeat in range(2):rows.extend({**r,'id':r['id']+f'_old_r{repeat}','source':'old_planning_training_replay','retention_reference':True} for r in old if prompt_key(r) not in ce_keys)
 rows.extend(r for r in replays if prompt_key(r) not in ce_keys);rng.shuffle(rows)
 assert not {prompt_key(r) for r in rows}&ce_keys
 rows=[model_columns(r) for r in rows];monitor=[model_columns(r) for r in monitor]
 write(data/'sft_train.jsonl',rows);write(data/'ce.jsonl',monitor)
 cfg={'model':'runs/distill_fullsft_base','data_path':(data/'sft_train.jsonl').as_posix(),'validation_data_path':(data/'ce.jsonl').as_posix(),
  'output_dir':(ROOT/'student').as_posix(),'init_adapter':'runs/frozen/student-planning-v2-20261209/adapter',
  'epochs':2,'max_updates':100,'batch_size':4,'accumulation_steps':2,'max_length':4096,'learning_rate':2e-5,
  'weight_decay':.01,'optimizer':'adamw','grad_clip':1.,'device':'cuda','dtype':'bfloat16','seed':2026120967,
  'cpu_threads':4,'log_steps':10,'save_steps':50,'save_training_state':True,'save_epoch_adapters':True,
  'retention_adapter':'runs/frozen/student-planning-v2-20261209/adapter','retention_kl_weight':.6,'retention_temperature':1.}
 (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
 summary={'new_accepted_decision_records':len(teacher),'weighted_records':len(rows),'internal_ce_records':len(monitor),'monitor_prompt_overlap':0,
  'sources':dict(Counter(r['source'] for r in rows)),'ce_groups':sorted(ce_groups),'monitor_group_overlap':0,'old_test_trajectories_used':False,'sft_sha256':sha(data/'sft_train.jsonl'),
  'method':'Action-only executed-teacher SFT, training-only replay and frozen planning-v2 student KL; no external teacher logits or RL',
  'metadata_normalization':'Add verified title from frozen training documents to teacher contexts, matching production/fixture index. Action targets and raw execution journals unchanged.',
  'reference_adapter_sha256':sha('runs/frozen/student-planning-v2-20261209/adapter/adapter_model.safetensors')}
 (data/'assembly.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(canonical(summary))
if __name__=='__main__':main()
