"""Export public synthetic aggregates and per-case receipts without private weights or data."""
import argparse,copy,hashlib,json
from collections import Counter
from pathlib import Path
from .data import RUN,read,sha,canonical
from .analyze import audited
from .goal_correction import ROOT as GOAL_RUN
from .general_cases import ROOT as GENERAL_RUN
from .system_acceptance import ROOT as SYSTEM_RUN
from .robust_data import ROOT as ROBUST_RUN
from .routed_acceptance import ROOT as ROUTED_RUN

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pair(before,after):
 a={r['id']:r['passed'] for r in before['records']};b={r['id']:r['passed'] for r in after['records']}
 assert len(a)==len(before['records']) and len(b)==len(after['records']) and a.keys()==b.keys()
 total=len(a);gained=[k for k in a if not a[k] and b[k]];lost=[k for k in a if a[k] and not b[k]]
 return {'before':sum(a.values()),'after':sum(b.values()),'total':total,'gained':gained,'lost':lost,
  'old_correct_retained':sum(a.values())-len(lost),'all_old_correct_retained':not lost}
def counts(run):
 rows=read(run/'data/sft_train.jsonl');ce_file=run/'data/ce.jsonl'
 if not ce_file.exists():ce_file=run/'data/train_ce_monitor.jsonl'
 ce=read(ce_file)
 key=lambda r:hashlib.sha256(canonical({'messages':r['messages'],'tools':r.get('tools')}).encode()).hexdigest()
 train_keys={key(r) for r in rows};ce_keys={key(r) for r in ce}
 return {'weighted_records':len(rows),'distinct_verbatim_message_target_records':len(train_keys),'internal_ce_records':len(ce),
  'internal_ce_verbatim_overlap_count':len(train_keys&ce_keys),'internal_ce_used_for_selection':False,
  'sources':dict(Counter(r['source'] for r in rows)),'sft_sha256':sha(run/'data/sft_train.jsonl'),
  'note':'Distinct verbatim records do not measure independent tasks or natural-language diversity; repeats are training weights.'}
def receipt(record):
 r=audited(record)
 return {k:r.get(k) for k in ['id','family','strategy','natural_goal','passed','status','model_calls','total_tokens','user_updates',
   'stale_confirm_rejected','restart_retained','recovery_triggered','recovery_behavior_verified','checks','sql_audit_count','unauthorized_writes']}|{
   'model_requested_tool_calls':len(r.get('actual_tool_calls',[])),
   'failure_codes':dict(Counter(e.get('feedback',{}).get('code',e.get('code','')) for e in r.get('events',[]) if e['kind'] in {'plan_rejected','step_rejected','budget_exhausted','blocked'}))}

def main():
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();out=a.output_dir
 assert load(RUN/'acceptance_complete.json')['all_jobs_completed']
 assert load(GOAL_RUN/'acceptance_complete.json')['all_jobs_completed']
 assert load(GENERAL_RUN/'acceptance_complete.json')['all_jobs_completed']
 assert load(SYSTEM_RUN/'acceptance_complete.json')['all_jobs_completed']
 assert load(ROBUST_RUN/'acceptance_complete.json')['all_jobs_completed']
 assert load(ROUTED_RUN/'acceptance_complete.json')['all_jobs_completed']
 primary=load(RUN/'evaluation/acceptance.json');fresh=load(GOAL_RUN/'evaluation/acceptance.json')
 generic=load(GENERAL_RUN/'evaluation/acceptance.json');system=load(SYSTEM_RUN/'evaluation/acceptance.json')
 final=load(ROBUST_RUN/'evaluation/acceptance.json')
 routed=load(ROUTED_RUN/'evaluation/acceptance.json')
 assert primary['selection']['adapter_sha256']==fresh['selection']['main_adapter_sha256']
 public_primary=copy.deepcopy(primary);public_primary.pop('gpu_uuids',None)
 public_primary['scope']='Fixed trusted goal contracts; raw natural-language 30-task results reported separately, not pooled.'
 public_fresh=copy.deepcopy(fresh)
 primary_cases=[r for shard in range(8) for r in read(RUN/f'evaluation/test_s{shard}.episodes.jsonl')]
 raw_cases=[r for shard in range(2) for r in read(RUN/f'evaluation/natural_test_s{shard}.episodes.jsonl')]
 fresh_cases=[r for shard in range(6) for r in read(GOAL_RUN/f'evaluation/fresh_test_s{shard}.episodes.jsonl')]
 fresh_raw=[r for shard in range(2) for r in read(GOAL_RUN/f'evaluation/raw_goal_test_s{shard}.episodes.jsonl')]
 before=Path('runs/tool_distill_v4/evaluation');after=RUN/'evaluation'
 retention={
  'old_development':pair(load(before/'round_03_development.json'),load(after/'step_0400_development.json')),
  'old_native_tools':pair(load(before/'candidate_test.json'),load(after/'candidate_old_tools.json')),
  'old_business_and_pilot':pair(load(before/'candidate_regression.json'),load(after/'candidate_old_regression.json')),
  'old_opaque':pair(load(before/'candidate_opaque.json'),load(after/'candidate_old_opaque.json'))}
 final_retention={
  'old_development':pair(load(before/'round_03_development.json'),load(ROBUST_RUN/'evaluation/candidate_development.json')),
  'old_native_tools':pair(load(before/'candidate_test.json'),load(ROBUST_RUN/'evaluation/candidate_old_tools.json')),
  'old_business_and_pilot':pair(load(before/'candidate_regression.json'),load(ROBUST_RUN/'evaluation/candidate_old_regression.json')),
  'old_opaque':pair(load(before/'candidate_opaque.json'),load(ROBUST_RUN/'evaluation/candidate_old_opaque.json'))}
 summary={'release':'student-planning-v2.1-20261209','base_parameters':1720574976,
  'base_source_sha256':'22d430efa4b9d5079d7a5cc7c095a25f3a7d5496c2c5ab077907543e6741cba0',
  'weights_public':False,'teacher_fallback':False,'environment_rl':False,'external_teacher_logits':False,
  'training':{'planning':{'updates_executed':400,'selected_updates':400,'completed_epochs':0,'rank':32,'alpha':64,'trainable_parameters':12853248,
    'method':'Executed teacher action/trajectory SFT, gold user contracts, old replay and frozen tool-v4 KL(reference||student) at weight 1.5',
    'mixture':counts(RUN),'assembly':load(RUN/'data/assembly.json'),'preflight':load(RUN/'preflight.json')},
   'goal_contract':{'updates_executed':200,'selected_updates':fresh['selection']['selected_updates'],'completed_epochs':0,'rank':16,'trainable_parameters':6430720,
    'method':'Training-only gold user-contract SFT with shorter objective protocol; role isolated from planning and ordinary business',
    'mixture':counts(GOAL_RUN),'assembly':load(GOAL_RUN/'data/assembly.json'),'preflight':load(GOAL_RUN/'preflight.json')},
   'teacher_executed_episodes':load(RUN/'data/teacher_summary.json'),
   'generic_action_correction':{'updates_executed':100,'selected_updates':final['selection']['selected_updates'],'completed_epochs':0,
    'rank':32,'trainable_parameters':12853248,'mixture':counts(ROBUST_RUN),'assembly':load(ROBUST_RUN/'data/assembly.json'),
    'preflight':load(ROBUST_RUN/'preflight.json'),'teacher':load(ROBUST_RUN/'data/teacher_summary.json'),
    'goal_adapter_unchanged':True,'external_teacher_logits':False,
    'before_update_failures':['Arrow inferred heterogeneous unused grading metadata; model columns normalized.',
      'Scenario overlap in internal monitor; repaired by whole-trajectory and identical-prompt closure.'],
    'frozen_validation_and_test_tasks_unchanged_by_repairs':True}},
  'primary_fixed_goal_ablation':public_primary,'fresh_natural_language_ablation':public_fresh,
  'generic_compiler_acceptance':generic,'initial_production_controller_acceptance':system,
  'final_selected_model_acceptance':final,
  'final_deployment_routed_acceptance':routed,
  'acceptance_gates':{str(root):load(root/'acceptance_complete.json') for root in [RUN,GOAL_RUN,GENERAL_RUN,SYSTEM_RUN,ROBUST_RUN,ROUTED_RUN]},
  'initial_single_planning_adapter_retention':retention,'old_single_planning_adapter_retention':final_retention,
  'deployment':{'ordinary_business':'existing fixed tool-v4',
    'natural_goal':'validation-selected rank16 student goal adapter; shared base, separate role',
    'goal_model_generations_included_in_budget':True,'submission':'explicit current-version user confirmation then program-controlled transaction/readback',
    'primary_v4_sha256':'966939a04d1ceefd5f0f21af48bd6f998c7912e71e790f58f7b7eecdb7039116',
    'planning_sha256':final['selection']['adapter_sha256'],'goal_sha256':fresh['selection']['goal_adapter_sha256'],
    'planning':'validation-selected generic-action correction of initial planning-v2 student',
    'business_planning_sha256':primary['selection']['adapter_sha256'],
    'business_planning':'initial 400-step planning student retained after observed real single-adapter compound-business regression',
    'routing':'goal contract -> deterministic task-kind general/business student adapter; same checkpoint, no additional interpretation request',
    'initial_planning_sha256':primary['selection']['adapter_sha256'],
    'single_adapter_full_retention_gate_passed':all(r['all_old_correct_retained'] for r in final_retention.values())},
  'hardware':{'reported_gpu':'NVIDIA GeForce RTX 4090','reported_memory_mib':49140,'planning_training_gpu_index':0,'goal_training_gpu_index':5,
   'inference_batch_size':1,'concurrent_processes_per_card_recorded_in_protocol':True,'causal_latency_comparison':False},
  'data_diversity':{'primary_test_scenarios':120,'primary_distinct_initial_messages':len({t['message'] for t in read(RUN/'data/test.jsonl')}),
   'fresh_natural_test_scenarios':60,'fresh_distinct_initial_messages':len({t['message'] for t in read(GOAL_RUN/'data/test.jsonl')}),
   'scenario_families_reuse_some_initial_goals_with_different_recovery_conditions':True},
  'limitations':['One training seed; generated task and document templates; family/wording correlations are not removed by task bootstrap confidence intervals.',
   f'Fixed-goal 120-task results do not measure goal interpretation; initial raw natural test remains {sum(r["passed"] for r in raw_cases)}/{len(raw_cases)} and is preserved.',
   'Fresh goal correction changes both the goal adapter and objective protocol; its comparison is not a weight-only causal claim.',
   'Internal CE is monitoring only; any duplicated internal CE messages are explicitly counted. Independent rollout validation alone selected snapshots.',
   'Gold-label counts are record counts before weighting, not deduplicated independent tasks.',
   'SQL simulation does not prove MySQL concurrency; separate real MySQL fixtures and OS-process tests cover specified engineering cases.',
   'Exact evidence sentences, field/SQL checks and targeted permission tests do not establish general policy semantics or comprehensive authorization safety.',
   'Preserving the ordinary tool-v4 route does not mean the new planning adapter retained all old capabilities.',
   'Generic 24-task acceptance originally failed the 85% completion gate. Subsequent observed-panel runs are software regressions, not new independent tests.',
   'Final production-controller acceptance adds deterministic user-slot grounding, explicit continuation and a compact observation projection. It is a combined system result, not a model-weight-only gain.',
   'The first 30-task production-controller acceptance also missed its completion gate; generic action correction was trained only on new training tasks and selected on independent new validation.',
   'Final selected-weight primary120, historical60/24/30 are regression panels; only final frozen40 was new when opened after validation selection.',
   'Source title metadata was normalized from frozen training documents in teacher contexts; action targets and original execution journals were preserved.',
   'The new single planning adapter passed 38/40 synthetic tasks but hung on a real compound-business draft probe. Final deployment retains the initial business-planning adapter and reports a separate same-bundle routed ablation, not a single-adapter capability gain.',
   'Final fresh tasks have new topics, dates, reasons and IDs but related templates; samples are correlated and do not establish broad enterprise reliability.',
   'Observed test panels are historical regression for any future training; do not tune on them and call them unseen again.']}
 save(out/'summary.json',summary);save(out/'primary_ablation.json',public_primary);save(out/'natural_ablation.json',public_fresh)
 save(out/'generic_ablation.json',generic);save(out/'system_ablation.json',system)
 save(out/'final_ablation.json',final);save(out/'retention.json',{'initial':retention,'final':final_retention})
 save(out/'routed_ablation.json',routed)
 save(out/'case_receipts.json',{'primary_fixed_goal':[receipt(r) for r in primary_cases],'original_raw_natural':[receipt(r) for r in raw_cases],
  'fresh_natural':[receipt(r) for r in fresh_cases],'fresh_raw_goal_baseline':[receipt(r) for r in fresh_raw]})
 for root,specs,name in [(GENERAL_RUN,[('historical60',6),('fresh24',2)],'generic_case_receipts.json'),
                         (SYSTEM_RUN,[('historical60',6),('historical24',2),('fresh30',2)],'system_case_receipts.json')]:
  save(out/name,{label:[receipt(r) for s in range(count) for r in read(root/f'evaluation/{label}_s{s}.episodes.jsonl')] for label,count in specs})
 save(out/'data_manifests.json',{'primary':load(RUN/'data/manifest.json'),'goal_correction':load(GOAL_RUN/'data/manifest.json'),
  'generic':load(GENERAL_RUN/'data/manifest.json'),'initial_conversation':load(SYSTEM_RUN/'data/manifest.json'),'final_correction':load(ROBUST_RUN/'data/manifest.json'),
  'final_routed':load(ROUTED_RUN/'data/manifest.json')})
 save(out/'final_primary_case_receipts.json',{'historical_fixed_goal':[receipt(r) for s in range(8) for r in read(ROBUST_RUN/f'evaluation/primary120_s{s}.episodes.jsonl')]})
 save(out/'final_natural_case_receipts.json',{label:[receipt(r) for s in range(count) for r in read(ROBUST_RUN/f'evaluation/{label}_s{s}.episodes.jsonl')]
  for label,count in [('fresh40',4),('historical60',6),('historical24',2),('historical30',2)]})
 save(out/'routed_case_receipts.json',{label:[receipt(r) for s in range(2) for r in read(ROUTED_RUN/f'evaluation/{label}_s{s}.episodes.jsonl')] for label in ['historical40','fresh20']})
 artifacts={str(p):sha(p) for root in [RUN,GOAL_RUN,GENERAL_RUN,SYSTEM_RUN,ROBUST_RUN,ROUTED_RUN] for p in [*sorted((root/'evaluation').glob('*.json')),*sorted((root/'evaluation').glob('*.jsonl')),root/'config.json',root/'data/manifest.json',root/'data/sft_train.jsonl',root/'eval_bundle.tgz',root/'train_bundle.tgz',
  *sorted(root.glob('*failure/*.log'))] if p.is_file()}
 for root in [RUN,GOAL_RUN,GENERAL_RUN,SYSTEM_RUN,ROBUST_RUN,ROUTED_RUN]:
  for p in [*root.glob('*.tgz'),*root.glob('*.log'),*root.glob('*gpu_drain_failure')]:
   if p.is_file():artifacts[str(p)]=sha(p)
 save(out/'private_artifact_hashes.json',{'weights_public':False,'files':artifacts,'location':'Private run directories on owner machine/authorized training server; hashes only.'})
 print(canonical({'primary':primary['by_mode']['plan_replan']['passed'],'fresh':fresh['by_mode']['plan_replan']['passed'],
  'fresh_total':fresh['by_mode']['plan_replan']['total'],'retention':{k:{x:r[x] for x in ['before','after','total']} for k,r in retention.items()},
  'goal_selected_updates':fresh['selection']['selected_updates'],'final_fresh':system['fresh30']['by_mode']['plan_replan']['passed'],
  'final_selected_fresh40':final['fresh40']['by_mode']['plan_replan']['passed'],'public_files':len(list(out.glob('*.json')))}),flush=True)
 assert all(p.stat().st_size<1024*1024 for p in out.glob('*.json')),'Split public reports to keep each file reviewable'
if __name__=='__main__':main()
