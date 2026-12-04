"""Round-two integrity checks, validation-only selection and paired reporting."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from model.distillation.output_data import digest, read_rows, canonical

RUN=Path('runs/distill_glm53_round2')


def opaque_evaluation(name,adapter,panel):
    data=RUN/'data';manifest=json.loads((data/'opaque_manifest.json').read_text(encoding='utf-8'))
    for filename,sha in manifest['files'].items():assert digest(data/filename)==sha
    file=RUN/'evaluation'/f'{name}_opaque_{panel}.json'
    if not file.exists():
        subprocess.run([sys.executable,'-m','model.distillation.evaluate','--base','runs/distill_fullsft_base',
                        '--adapter',adapter,'--data-dir',str(data),'--output',str(file),
                        '--panel','opaque_'+panel,'--dataset-format','round2'],check=True,stdout=sys.stderr)
    return json.loads(file.read_text(encoding='utf-8'))


def check():
    from transformers import AutoTokenizer
    data=RUN/'data';m=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    for name,sha in m['files'].items():assert digest(data/name)==sha,name
    assert digest(Path(__file__).with_name('round2_data.py'))==m['scorer_sha256']
    summary=json.loads((data/'teacher_summary.json').read_text(encoding='utf-8'))
    assert summary['finished'] and summary['teacher_accepted']>=1500
    assert digest(data/'train.jsonl')==summary['train_sha256']
    adapter=Path('runs/distill_glm53_pilot/student/epoch_02/adapter/adapter_model.safetensors')
    assert digest(adapter)==m['init_adapter_sha256']
    base=Path('runs/distill_fullsft_base');bm=json.loads((base/'export_manifest.json').read_text(encoding='utf-8'))
    for name,sha in bm['weights'].items():assert digest(base/name)==sha,name
    t=AutoTokenizer.from_pretrained(base,local_files_only=True)
    lengths={}
    for split in ['train','val']:
        rows=read_rows(data/f'{split}.jsonl')
        n=[len(t.apply_chat_template(r['messages'],tokenize=True,enable_thinking=False)) for r in rows]
        assert n and max(n)<=2048,(split,max(n))
        lengths[split]={'examples':len(rows),'max_tokens':max(n)}
    training=read_rows(data/'train.jsonl')
    heldout=read_rows(data/'problems_val.jsonl')+read_rows(data/'problems_test.jsonl')+read_rows(data/'old_development.jsonl')
    keys={canonical(r['messages'][:-1]) for r in training}
    assert not keys & {canonical(r['messages']) for r in heldout}
    old=read_rows(data/'legacy_test.jsonl')
    assert not keys & {canonical([{'role':'user','content':r['prompt']}]) for r in old}
    report={'verified':True,'lengths':lengths,'initial_adapter_sha256':m['init_adapter_sha256'],
            'teacher_summary_sha256':digest(data/'teacher_summary.json'),'fresh_holdouts_not_in_training':True}
    (RUN/'input_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


def select():
    root=RUN/'evaluation';baseline=json.loads((root/'pilot_val.json').read_text(encoding='utf-8'))
    before={r['id']:r for r in baseline['records'] if r['panel']=='old_development'}
    opaque_baseline=opaque_evaluation('pilot',baseline['adapter'],'val')
    options=[]
    for file in sorted(root.glob('epoch_*_val.json')):
        d=json.loads(file.read_text(encoding='utf-8'))
        if file.name.endswith('_opaque_val.json'):continue
        opaque=opaque_evaluation(file.name.removesuffix('_val.json'),d['adapter'],'val')
        current={r['id']:r for r in d['records'] if r['panel']=='old_development'}
        lost=[key for key,r in before.items() if r['passed'] and not current[key]['passed']]
        eligible=not lost and opaque['panels']['opaque_val']['passed']>=opaque_baseline['panels']['opaque_val']['passed']
        score=opaque['panels']['opaque_val']['passed']/opaque['panels']['opaque_val']['total']+d['panels']['old_development']['passed']/d['panels']['old_development']['total']
        options.append({'adapter':d['adapter'],'epoch':int(file.name.split('_')[1]),'eligible':eligible,'score':score,'olddev_new_failures':lost})
    best=max(options,key=lambda x:(x['eligible'],x['score'],-x['epoch']))
    report={'selected':best,'candidates':options,'rule':'Prefer no loss of previously correct old-development cases and no opaque-validation decrease; then mean opaque/old-development score; earliest epoch breaks ties. Tests never select.'}
    (root/'selection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(best['adapter'])


def report():
    root=RUN/'evaluation';models={}
    for name in ['v6','pilot','selected']:
        models[name]=json.loads((root/f'{name}_test.json').read_text(encoding='utf-8'))
    opaque={name:opaque_evaluation(name,d['adapter'],'test') for name,d in models.items()}
    paired={}
    paired_panels={}
    for name in ['v6','pilot']:
        before={r['id']:r for r in models[name]['records'] if r['panel']=='old_business_regression'}
        after={r['id']:r for r in models['selected']['records'] if r['panel']=='old_business_regression'}
        lost=[{'id':key,'family':r['family'],'gold':r['gold'],'before':r['output'],'after':after[key]['output']} for key,r in before.items() if r['passed'] and not after[key]['passed']]
        paired[name]={'new_failures':lost,'newly_correct':[key for key,r in before.items() if not r['passed'] and after[key]['passed']]}
        paired_panels[name]={}
        for panel in ['historical_pilot_test','old_business_regression']:
            old={r['id']:r for r in models[name]['records'] if r['panel']==panel}
            new={r['id']:r for r in models['selected']['records'] if r['panel']==panel}
            paired_panels[name][panel]={
                'new_failures':[{'id':key,'family':r['family'],'gold':r['gold'],'before':r['output'],'after':new[key]['output']} for key,r in old.items() if r['passed'] and not new[key]['passed']],
                'newly_correct':[key for key,r in old.items() if not r['passed'] and new[key]['passed']]}
    result={'method':'larger_verified_output_distillation','teacher':'glm-5.3',
            'teacher_data':json.loads((RUN/'data/teacher_summary.json').read_text(encoding='utf-8')),
            'selection':json.loads((root/'selection.json').read_text(encoding='utf-8')),
            'models':{name:{'adapter':d['adapter'],'adapter_sha256':d['adapter_sha256'],'panels':d['panels']} for name,d in models.items()},
            'primary_opaque_test':{name:d['panels']['opaque_test'] for name,d in opaque.items()},
            'identity_robustness_manifest':'../data/opaque_manifest.json',
            'paired_old_regressions':paired,'deployed':False,
            'paired_regressions_by_panel':paired_panels,
            'limitations':'One seed; synthetic fresh holdout and previously observed regression panels; protocol/source-bound scores, not broad Agent or semantic accuracy.'}
    (root/'experiment_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['models','paired_old_regressions']},ensure_ascii=False),flush=True)
    print(json.dumps({name:{p:{'passed':v['passed'],'total':v['total']} for p,v in d['panels'].items()} for name,d in models.items()},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['check','select','report']);a=p.parse_args()
    {'check':check,'select':select,'report':report}[a.action]()
