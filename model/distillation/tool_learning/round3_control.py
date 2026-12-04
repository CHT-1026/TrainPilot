"""Check corrective data, select on fresh validation, then report paired regressions."""
import argparse
import json
from pathlib import Path
from collections import Counter
from .round3_data import ROOT,RUN,DATA,START_SHA
from .data import read,write,sha
from .environment import canonical

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def prepare():
    from transformers import AutoTokenizer
    from model.dataset.dataset import QwenSFTEncoder
    m=load(DATA/'manifest.json');a=load(DATA/'assembly.json')
    for n,h in m['files'].items():assert sha(DATA/n)==h,n
    assert sha(Path(__file__).with_name('round3_data.py'))==m['source_sha256']
    assert sha(Path(__file__).with_name('environment.py'))==m['environment_sha256']
    assert sha(Path(__file__).with_name('scoring.py'))==m['scorer_sha256']
    for s in ['train','val']:assert sha(DATA/f'{s}.jsonl')==a[s+'_sha256']
    source=ROOT/'runs/frozen/student-tool-distill-v2-20261204/adapter'
    assert sha(source/'adapter_model.safetensors')==START_SHA
    base=ROOT/'runs/distill_fullsft_base';manifest=load(base/'export_manifest.json')
    for n,h in manifest['weights'].items():assert sha(base/n)==h,n
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True);encoder=QwenSFTEncoder(tok,max_length=4096)
    reports={};excluded=[];groups={}
    for split in ['train','val']:
        ready=[];lengths=[]
        for r in read(DATA/f'{split}.jsonl'):
            messages=[dict(x) for x in r['messages']];tools=r.get('tools')
            if isinstance(tools,str):tools=json.loads(tools)
            for x in messages:
                if isinstance(x.get('tool_calls'),str):x['tool_calls']=json.loads(x['tool_calls'])
            ids=tok.apply_chat_template(messages,tools=tools,tokenize=True,add_generation_prompt=False,enable_thinking=False)
            if len(ids)>3584:excluded.append({'id':r['id'],'split':split,'tokens':len(ids)});continue
            encoded=encoder(r);assert encoded['input_ids']==ids
            assert any(x!=-100 for x in encoded['labels'])
            ready.append(r);lengths.append(len(ids))
        write(DATA/f'{split}_ready.jsonl',ready);groups[split]={r['group_id'] for r in ready}
        reports[split]={'rows':len(ready),'max_tokens':max(lengths),'sha256':sha(DATA/f'{split}_ready.jsonl'),
                        'origins':dict(Counter(r.get('origin','legacy') for r in ready))}
    assert not groups['train']&groups['val']
    assert not groups['train']&{r['group_id'] for r in read(DATA/'tasks_test.jsonl')}
    report={'data':reports,'excluded_overlength':excluded,'source_adapter_sha256':START_SHA,
            'base_shards_verified':True,'all_targets_retained':True,'new_test_not_used_for_training':True}
    save(RUN/'input_verification.json',report);print(canonical(report),flush=True)

def select():
    folder=RUN/'evaluation'
    baseline=load(ROOT/'runs/tool_distill_v2/evaluation/epoch_01_development.json')
    assert baseline['adapter_sha256']==START_SHA
    correct={r['id'] for r in baseline['records'] if r['passed']}
    candidates=[]
    for e in [1,2]:
        tool=load(folder/f'epoch_{e:02d}_val.json');old=load(folder/f'epoch_{e:02d}_development.json')
        regressions=sorted(correct-{r['id'] for r in old['records'] if r['passed']})
        candidates.append({'epoch':e,'fresh_tool_validation':tool['passed'],'validation_total':tool['total'],
                           'old_development':old['passed'],'old_development_regressions':regressions,'eligible':not regressions})
    eligible=[r for r in candidates if r['eligible']]
    best=max(eligible or candidates,key=lambda r:(r['fresh_tool_validation'],r['old_development'],-r['epoch']))
    result={'candidates':candidates,'candidate_adapter':f'runs/tool_distill_v3/student/epoch_{best["epoch"]:02d}/adapter',
            'selected_epoch':best['epoch'],'old_development_gate_passed':bool(eligible),'new_test_used_for_selection':False,
            'deployed':False,'no_eligible_means_research_only':not bool(eligible)}
    result['source_fresh_validation']=load(folder/'baseline_val.json')['passed']
    result['fresh_validation_improved']=best['fresh_tool_validation']>result['source_fresh_validation']
    save(folder/'selection.json',result);print(result['candidate_adapter'])

def report():
    f=RUN/'evaluation';selection=load(f/'selection.json')
    tests={k:load(f/(k+'_test.json')) for k in ['baseline','candidate']}
    assert tests['baseline']['task_file_sha256']==tests['candidate']['task_file_sha256']==sha(DATA/'tasks_test.jsonl')
    def paired(a,b):
        before={r['id']:r for r in a['records']};after={r['id']:r for r in b['records']}
        assert before.keys()==after.keys()
        return {'gained':[i for i in before if not before[i]['passed'] and after[i]['passed']],
                'lost':[i for i in before if before[i]['passed'] and not after[i]['passed']]}
    previous=load(ROOT/'runs/tool_distill_v2/evaluation/candidate_regression.json')
    current=load(f/'candidate_regression.json');original=load(ROOT/'runs/distill_glm53_round2/evaluation/selected_test.json')
    history={}
    for panel in current['panels']:
        rows=[r for r in current['records'] if r['panel']==panel]
        before=[r for r in previous['records'] if r['panel']==panel]
        source={r['id']:r for r in original['records']}
        original_rows=[source[r['id']] for r in rows]
        history[panel]={**current['panels'][panel],'versus_v2':paired({'records':before},{'records':rows}),
                        'versus_original_student':paired({'records':original_rows},{'records':rows})}
    old_panel=load(f/'candidate_opaque.json');prior_panel=load(ROOT/'runs/tool_distill_v2/evaluation/candidate_opaque.json')
    historical={k:load(f/(k+'_historical120.json')) for k in ['baseline','candidate']}
    assert historical['baseline']['adapter_sha256']==START_SHA
    assert historical['baseline']['task_file_sha256']==historical['candidate']['task_file_sha256']
    result={'experiment':'tool_distill_v3','method':'executed trajectory SFT + one student-state teacher-correction round + full old-training replay',
            'source_adapter_sha256':START_SHA,'selection':selection,
            'new_tool_test':{k:{x:y for x,y in v.items() if x!='records'} for k,v in tests.items()},
            'paired_new_tool_delta':paired(tests['baseline'],tests['candidate']),
            'old_120_regression':{k:{x:y for x,y in v.items() if x!='records'} for k,v in historical.items()},
            'old_regressions':history,'old_opaque':{'panels':old_panel['panels'],'versus_v2':paired(prior_panel,old_panel)},
            'teacher_sampling':{k:load(DATA/(k+'_summary.json')) for k in ['demonstrations','corrections']},
            'data':load(DATA/'assembly.json'),'deployed':False,'weights_distribution':'private_local_and_training_server',
            'limitations':['One seed; fictional read-only extraction environment.','Historical 120 is a regression panel, not a fresh holdout.',
                           'Student states come from training tasks only; no teacher logits or environment RL.',
                           'Question variety, replay amount, jointly trainable parameters and training steps all changed.']}
    save(f/'experiment_report.json',result)
    print(canonical({k:v for k,v in result.items() if k not in {'data','selection','teacher_sampling','old_120_regression'}}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','select','report']);a=p.parse_args();globals()[a.command]()
