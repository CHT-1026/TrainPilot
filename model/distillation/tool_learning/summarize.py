"""Write a public summary and fictional examples, excluding raw/private model assets."""
from collections import Counter
import json
from pathlib import Path

from .data import ROOT,DATA,read,sha

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def counts(report):
    return {k:report[k] for k in ['passed','total','by_family','actual_calls','tasks_with_actual_calls','statuses'] if k in report}

def main():
    v1=ROOT/'runs/tool_distill_v1';v2=ROOT/'runs/tool_distill_v2'
    original=load(v1/'evaluation/experiment_report.json');repaired=load(v2/'evaluation/experiment_report.json')
    output=Path(__file__).parent/'results';output.mkdir(exist_ok=True)
    validation=load(v2/'evaluation/selection.json')
    selected=ROOT/validation['candidate_adapter']
    candidate=load(v2/'evaluation/candidate_test.json');baseline=load(v2/'evaluation/frozen_test.json')
    assert candidate['adapter_sha256']==sha(selected/'adapter_model.safetensors')
    assert candidate['task_file_sha256']==baseline['task_file_sha256']
    assert not candidate['bare_json_fallback'] and not baseline['bare_json_fallback']
    def training(folder):
        rows=read(folder/'student/metrics.jsonl')
        last=[r for r in rows if r['event']=='run_end' and r['finished']][-1]
        return {k:last[k] for k in ['completed_epochs','global_step','loop_validation_export_seconds','peak_allocated_mib']}
    teacher=repaired['teacher'];inputs=load(v2/'input_verification.json')
    previous_opaque=load(ROOT/'runs/distill_glm53_round2/evaluation/selected_opaque_test.json')
    current_opaque=load(v2/'evaluation/candidate_opaque.json')
    previous_by_id={r['id']:r for r in previous_opaque['records']}
    current_by_id={r['id']:r for r in current_opaque['records']}
    assert previous_by_id.keys()==current_by_id.keys()
    opaque_delta={'gained':[i for i in current_by_id if not previous_by_id[i]['passed'] and current_by_id[i]['passed']],
                  'lost':[i for i in current_by_id if previous_by_id[i]['passed'] and not current_by_id[i]['passed']]}
    require_tools=lambda model:{'passed':sum(r['passed'] for r in model['records'] if r['family'] not in {'clarify','no_tool'}),
                                'total':sum(r['family'] not in {'clarify','no_tool'} for r in model['records'])}
    summary={'schema_version':1,'recorded_date':'2026-12-04',
             'method':'executed_teacher_trajectories -> per-decision LoRA SFT -> selective tied-token SFT',
             'teacher_sampled_once':True,'teacher_logits_used':False,'environment_rl_used':False,
             'student_state_correction_used':False,
             'training_code_versions':{'phase_1':load(v1/'code_manifest.json')['training_code_commit'],
                                       'phase_2':load(v2/'code_manifest.json')['training_code_commit']},
             'original_student_sha256':repaired['start_adapter_sha256'],
             'selected_adapter_sha256':candidate['adapter_sha256'],
             'base_source_sha256':'22d430efa4b9d5079d7a5cc7c095a25f3a7d5496c2c5ab077907543e6741cba0',
             'data':{'train_tasks':480,'val_tasks':60,'test_tasks':120,
                     **{k:teacher[k] for k in ['accepted_train_episodes','accepted_val_episodes','training_decisions','validation_decisions','replay_rows','training_rows','requests','reported_tokens','actual_tool_calls','successful_empty_recoveries','successful_read_pagination']},
                     'ready_files':inputs['data'],'length_exclusions':len(inputs['length_exclusions']),
                     'teacher_sees_gold':False},
             'scoring_audit':load(DATA/'scoring_audit.json'),
             'diagnosis':{'four_tool_rows_identical_in_frozen_base':True,'base_ties_embedding_and_output_head':True,
                          'only_qkvo_lora_cannot_separate_identical_output_rows':True,
                          'current_tokenizer_does_not_strip_tool_markers':True,
                          'precision_change_alone_did_not_fix_first_token':True},
             'token_repair':repaired['token_repair'],
             'parameter_verification':load(v2/'parameter_verification.json'),
             'phase_1':{'training':training(v1),'selection':original['selection'],
                        'tool_test':{k:counts(v) for k,v in original['tool_test'].items()}},
             'phase_2':{'training':training(v2),'selection':validation,'trainable_parameters':8192,
                        'lora_frozen':True,'base_frozen':True,
                        'tool_test':{'frozen':counts(baseline),'candidate':counts(candidate)},
                        'requires_tools_only':{'frozen':require_tools(baseline),'candidate':require_tools(candidate)},
                        'paired_delta':repaired['paired_tool_delta']},
             'old_regression':repaired['old_regression'],
             'old_round2_opaque':{'frozen':previous_opaque['panels'],'candidate':repaired['old_round2_opaque'],'paired_delta':opaque_delta},
             'deployed':False,'weights_distribution':'private_local_and_training_server',
             'limitations':repaired['limitations']+[
                 'Phase 2 follows validation/probe and token-parameter diagnosis; extra training also differs from phase 1.',
                 'Training loop timing excludes initialization, teacher sampling and capability evaluation.',
                 'Examples are chosen after evaluation for illustration, not for epoch selection.']}
    summary['phase_2']['execution_details']={
        'valid_calls_by_tool':dict(Counter(c['name'] for r in candidate['records'] for c in r['calls'] if 'error' not in c['result'])),
        'tool_errors':dict(Counter(c['result']['error'] for r in candidate['records'] for c in r['calls'] if 'error' in c['result'])),
        'strict_literal_passed':candidate.get('strict_passed'),
        'failure_validation_errors':dict(Counter(e for r in candidate['records'] if not r['passed'] for e in r['validation']['errors'])),
        'tasks_with_generation_truncation':sum(any(t.get('stop_reason') in {'length','max_new_tokens'} for t in r['turns']) for r in candidate['records']),
    }
    summary['full_retention_gate_passed']=not opaque_delta['lost'] and not any(r['lost'] for r in repaired['old_regression'].values())
    save(output/'tool_distillation_summary.json',summary)
    tasks={r['id']:r for r in read(DATA/'tasks_test.jsonl')}
    examples=[]
    for family in ['lookup','two_hop','empty_retry','pagination','time','conflict','injection']:
        successes=[r for r in candidate['records'] if r['family']==family and r['passed']]
        if not successes:continue
        r=successes[0]
        examples.append({'family':family,'id':r['id'],'question':tasks[r['id']]['question'],
                         'passed':True,'actual_calls':r['calls'],'messages':r['messages']})
    save(output/'executed_tool_examples.json',{'scope':'Fictional independent test cases; selected after evaluation.',
                                             'full_test':counts(candidate),'examples':examples})
    release=ROOT/'model/releases/student-tool-distill-v2-20261204'
    release.mkdir(parents=True,exist_ok=True)
    registry={'release':'student-tool-distill-v2-20261204','status':'research_candidate',
              'architecture':'Qwen3-1.7B','adapter_sha256':candidate['adapter_sha256'],
              'original_frozen_student_sha256':summary['original_student_sha256'],
              'base_source_checkpoint_sha256':summary['base_source_sha256'],
              'base_registry':'model/releases/student-distill-r2-20261204/manifest.json',
              'selected_epoch':validation['selected_epoch'],'retention_development_gate_passed':validation['retention_gate_passed'],
              'original_lora_parameters':6422528,'selective_tool_token_parameters':8192,
              'phase_2_lora_and_base_frozen':True,
              'tool_test':{'frozen':counts(baseline),'candidate':counts(candidate)},
              'old_regression':summary['old_regression'],
              'weights_distribution':'private_local_and_training_server','deployed':False,
              'full_retention_gate_passed':summary['full_retention_gate_passed'],'approved_for_replacement':False,
              'evaluation_summary':'model/distillation/tool_learning/results/tool_distillation_summary.json'}
    if (release/'manifest.json').exists():
        old=load(release/'manifest.json')
        if old['adapter_sha256']!=candidate['adapter_sha256']:raise ValueError('Frozen registry already names different weights')
    save(release/'manifest.json',registry)
    card=f'''# 固定工具学习研究候选：student-tool-distill-v2-20261204

权重 SHA256：`{candidate['adapter_sha256']}`。
来源：固定输出蒸馏学生 → 工具轨迹 LoRA → 四个工具 token 选择性修复 → 验证集选 epoch {validation['selected_epoch']:02d}。

- 工具独立合成测试：{baseline['passed']}/{baseline['total']} → {candidate['passed']}/{candidate['total']}。
- 不启用裸 JSON 兼容；调用由模型提出、环境真实执行，检查最终事实与实际证据。
- 本阶段新增 8192 个 token 参数；旧 LoRA 与底座冻结。历史回归结果见[实验摘要](../../distillation/tool_learning/results/tool_distillation_summary.json)。
- 完整保持验收未通过：旧业务 {100}/105 → {summary['old_regression']['old_business_json']['passed']}/105，历史问答 {49}/54 → {summary['old_regression']['historical_pilot']['passed']}/54。
- 这是研究候选，复杂任务仍需改善；尚未替换网页演示，也没有证明生产任务总体可靠性。

**权重仅保存在本机和训练服务器，不公开上传 GitHub。**
固定副本：`runs/frozen/student-tool-distill-v2-20261204/adapter/`。
使用项目锁定的 `peft==0.17.1` 加载完整 adapter（含四个 token 的参数和配置），
并配合原项目 Full SFT 底座；不能用官方原始 Qwen 权重替代。
底座来源和分片哈希沿用[原固定学生清单](../student-distill-r2-20261204/manifest.json)。

详细方法、失败分析和限制见[工具学习记录](../../distillation/tool_learning/README.md)。
'''
    (release/'README.md').write_text(card,encoding='utf-8')
    print(json.dumps({'selected_sha256':candidate['adapter_sha256'],
                      'tool_test':{k:counts(v) for k,v in [('frozen',baseline),('candidate',candidate)]},
                      'retention_gate':validation['retention_gate_passed'],
                      'example_families':[r['family'] for r in examples]},ensure_ascii=False))

if __name__=='__main__':main()
