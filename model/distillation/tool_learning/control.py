"""Input validation, validation-only epoch selection, and paired final reporting."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .data import DATA,RUN,ROOT,START_SHA,read,sha,write
from .environment import canonical

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def prepare():
    from transformers import AutoTokenizer
    from model.dataset.dataset import QwenSFTEncoder
    frozen=load(DATA/'manifest.json');summary=load(DATA/'teacher_summary.json')
    if not summary['complete'] or summary['accepted_train_episodes']<300 or summary['accepted_val_episodes']<30:
        raise ValueError('Teacher collection incomplete or insufficient validated trajectories')
    for name,h in frozen['files'].items():assert sha(DATA/name)==h,name
    for name,h in frozen['sources'].items():assert sha(ROOT/Path(name.replace('\\','/')))==h,name
    assert sha(DATA/'train.jsonl')==summary['train_sha256']
    assert sha(DATA/'val.jsonl')==summary['validation_sha256']
    audit=load(DATA/'scoring_audit.json')
    assert audit['scorer_sha256']==sha(Path(__file__).with_name('scoring.py'))
    assert sha(ROOT/'runs/frozen/student-distill-r2-20261204/adapter/adapter_model.safetensors')==START_SHA
    base=ROOT/'runs/distill_fullsft_base';export=load(base/'export_manifest.json')
    assert export['source_sha256']=='22d430efa4b9d5079d7a5cc7c095a25f3a7d5496c2c5ab077907543e6741cba0'
    for n,h in export['weights'].items():assert sha(base/n)==h,n
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    encoder=QwenSFTEncoder(tokenizer,max_length=4096)
    counts={};excluded=[];groups={}
    for split in ['train','val']:
        ready=[];lengths=[]
        for row in read(DATA/f'{split}.jsonl'):
            messages=[dict(m) for m in row['messages']]
            tools=row.get('tools')
            if isinstance(tools,str):tools=json.loads(tools)
            for m in messages:
                if isinstance(m.get('tool_calls'),str):m['tool_calls']=json.loads(m['tool_calls'])
            ids=tokenizer.apply_chat_template(messages,tools=tools,tokenize=True,
                                              add_generation_prompt=False,enable_thinking=False)
            if len(ids)>3584:
                excluded.append({'id':row['id'],'split':split,'tokens':len(ids)});continue
            encoded=encoder(row)
            assert encoded['input_ids']==ids,'Training and inference template mismatch'
            assert any(x!=-100 for x in encoded['labels'])
            ready.append(row);lengths.append(len(ids))
        write(DATA/f'{split}_ready.jsonl',ready)
        groups[split]={r['group_id'] for r in ready}
        counts[split]={'rows':len(ready),'max_tokens':max(lengths),'sha256':sha(DATA/f'{split}_ready.jsonl'),
                       'modes':dict(Counter(r['mode'] for r in ready))}
    assert not groups['train']&groups['val']
    assert not groups['train']&{r['group_id'] for r in read(DATA/'tasks_test.jsonl')}
    report={'verified':True,'start_adapter_sha256':START_SHA,'data':counts,
            'length_exclusions':excluded,'no_truncated_targets':True,
            'generation_reserve_tokens':512,'base_shards_verified':True}
    dump(RUN/'input_verification.json',report);print(canonical(report),flush=True)

def select(epochs=3):
    folder=RUN/'evaluation'
    baseline=load(folder/'frozen_development.json')
    baseline_correct={r['id'] for r in baseline['records'] if r['passed']}
    candidates=[]
    for epoch in range(1,epochs+1):
        name=f'epoch_{epoch:02d}'
        tool=load(folder/(name+'_val.json'));old=load(folder/(name+'_development.json'))
        correct={r['id'] for r in old['records'] if r['passed']}
        regressions=sorted(baseline_correct-correct)
        candidates.append({'epoch':epoch,'tool_val_passed':tool['passed'],'tool_val_total':tool['total'],
                           'old_development_passed':old['passed'],'old_development_total':old['total'],
                           'old_development_regressions':regressions,'eligible':not regressions})
    eligible=[r for r in candidates if r['eligible']]
    best=max(eligible or candidates,key=lambda r:(r['tool_val_passed'],r['old_development_passed'],-r['epoch']))
    result={'candidates':candidates,'selected_epoch':best['epoch'],
            'candidate_adapter':f'{RUN.relative_to(ROOT).as_posix()}/student/epoch_{best["epoch"]:02d}/adapter',
            'retention_gate_passed':bool(eligible),'deployed':False,
            'selection_uses_test':False,'fallback_if_no_eligible':'Best validation candidate is evaluated for research only; frozen checkpoint remains the accepted baseline.'}
    dump(folder/'selection.json',result)
    print(result['candidate_adapter'])

def report():
    folder=RUN/'evaluation';selection=load(folder/'selection.json')
    models={name:load(folder/(name+'_test.json')) for name in ['frozen','candidate']}
    before={r['id']:r for r in models['frozen']['records']};after={r['id']:r for r in models['candidate']['records']}
    assert set(before)==set(after)
    delta={'gained':[i for i in before if not before[i]['passed'] and after[i]['passed']],
           'lost':[i for i in before if before[i]['passed'] and not after[i]['passed']]}
    old=load(folder/'candidate_regression.json')
    previous=load(ROOT/'runs/distill_glm53_round2/evaluation/selected_test.json')
    prior={r['id']:r for r in previous['records']}
    regression={}
    for panel in old['panels']:
        current={r['id']:r for r in old['records'] if r['panel']==panel}
        regression[panel]={**old['panels'][panel],
                           'gained':[i for i in current if not prior[i]['passed'] and current[i]['passed']],
                           'lost':[i for i in current if prior[i]['passed'] and not current[i]['passed']]}
    result={'experiment':RUN.name,'start_adapter_sha256':START_SHA,
            'selection':selection,'teacher':load(DATA/'teacher_summary.json'),
            'tool_test':{name:{k:v for k,v in model.items() if k!='records'} for name,model in models.items()},
            'paired_tool_delta':delta,'old_regression':regression,
            'old_round2_opaque':load(folder/'candidate_opaque.json')['panels'],
            'deployed':False,'weight_distribution':'private_local_and_training_server',
            'limitations':['One training seed and a small fictional extraction environment.',
                           'Teacher-accepted training episodes are filtered; evaluation includes all frozen tasks.',
                           'No production ACL, business-write or general semantic accuracy claim.',
                           'No logits KD, environment RL, or student-state correction in this first tool experiment.']}
    if (RUN/'token_initialization.json').exists():
        result['token_repair']=load(RUN/'token_initialization.json')
        result['phase_trainable_parameters']=8192
        result['lora_frozen_during_token_repair']=True
    dump(folder/'experiment_report.json',result)
    print(canonical({k:v for k,v in result.items() if k not in {'teacher','selection'}}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','select','report'])
    p.add_argument('--run-dir',type=Path,default=RUN);p.add_argument('--epochs',type=int,default=3)
    a=p.parse_args();RUN=a.run_dir.resolve()
    if a.command=='select':select(a.epochs)
    else:globals()[a.command]()
