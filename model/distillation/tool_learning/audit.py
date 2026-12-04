"""Re-score saved executions without model calls, preserving original raw records."""
import json
from pathlib import Path

from .data import DATA,ROOT,read,sha,write
from .environment import Environment,canonical
from .scoring import VERSION,validate

def regrade(task,result):
    updated=dict(result)
    updated['original_validation']=result['validation']
    env=Environment(task)
    for call in result['calls']:
        observed=env.run(call['name'],call['arguments'])
        if canonical(observed)!=canonical(call['result']):raise ValueError('Recorded execution differs from frozen environment')
    try:final=json.loads(result['messages'][-1]['content'])
    except (ValueError,KeyError,TypeError):final=None
    check=validate(task,final,env)
    updated['validation']=check
    updated['passed']=result['status']=='finished' and check['passed']
    return updated

def main():
    tasks={r['id']:r for split in ['train','val'] for r in read(DATA/f'tasks_{split}.jsonl')}
    saved={r['id']:r for r in read(DATA/'teacher_episodes.jsonl')}
    audited=[regrade(tasks[id],r) for id,r in saved.items()]
    write(DATA/'teacher_episodes_audited.jsonl',audited)
    before=sum(r['passed'] for r in saved.values());after=sum(r['passed'] for r in audited)
    report={'scoring_version':VERSION,'reason':'Teacher validation review found factually correct pagination answers with descriptive headings.',
            'introduced_after_teacher_sampling_before_student_training':True,
            'original_outputs_preserved':True,'new_model_calls':0,'original_passed':before,'audited_passed':after,
            'changed_ids':[r['id'] for r in audited if r['passed']!=saved[r['id']]['passed']],
            'scorer_sha256':sha(Path(__file__).with_name('scoring.py')),'test_outputs_seen':False}
    baseline=ROOT/'runs/tool_distill_v1/evaluation/frozen_val.json'
    if baseline.exists():
        data=json.loads(baseline.read_text(encoding='utf-8'))
        val_tasks={r['id']:r for r in read(DATA/'tasks_val.jsonl')}
        records=[regrade(val_tasks[r['id']],r) for r in data['records']]
        report['baseline_original_passed']=data['passed']
        report['baseline_audited_passed']=sum(r['passed'] for r in records)
        data['records']=records;data['passed']=report['baseline_audited_passed'];data['scoring_version']=VERSION
        write_report=baseline.with_name('frozen_val_audited.json')
        write_report.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (DATA/'scoring_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(canonical(report),flush=True)

if __name__=='__main__':main()
