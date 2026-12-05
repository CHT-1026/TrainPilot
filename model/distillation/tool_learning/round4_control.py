"""Prepare bounded corrective rounds, choose on validation, and report paired holdouts."""
import argparse,json
from collections import Counter
from pathlib import Path
from .round4_data import ROOT,RUN,DATA,START_SHA,REFERENCE_SHA
from .round4_teacher import verify
from .data import read,write,sha
from .environment import canonical

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def parent(round_number):
    return 'runs/frozen/student-tool-distill-v3-20261204/adapter' if round_number==1 else f'runs/tool_distill_v4/round_{round_number-1:02d}/student/adapter'

def prepare(round_number):
    from transformers import AutoTokenizer,DataCollatorForSeq2Seq
    from model.dataset.dataset import QwenSFTEncoder
    m=verify();a=load(DATA/f'round_{round_number:02d}_assembly.json')
    assert sha(DATA/a['training_file'])==a['sha256']
    base=ROOT/'runs/distill_fullsft_base'
    for n,h in load(base/'export_manifest.json')['weights'].items():assert sha(base/n)==h,n
    reference=ROOT/'runs/frozen/student-distill-r2-20261204/adapter'
    assert sha(reference/'adapter_model.safetensors')==REFERENCE_SHA
    expected=START_SHA if round_number==1 else load(RUN/f'round_{round_number-1:02d}/result.json')['adapter_sha256']
    assert sha(ROOT/parent(round_number)/'adapter_model.safetensors')==expected
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True);tok.padding_side='right'
    encoder=QwenSFTEncoder(tok,max_length=4096);rows=read(DATA/a['training_file']);ready=[];lengths=[];encoded_examples=[]
    for row in rows:
        messages=[dict(x) for x in row['messages']];tools=row.get('tools')
        if isinstance(tools,str):tools=json.loads(tools)
        for message in messages:
            if isinstance(message.get('tool_calls'),str):message['tool_calls']=json.loads(message['tool_calls'])
        ids=tok.apply_chat_template(messages,tools=tools,tokenize=True,add_generation_prompt=False,enable_thinking=False)
        if len(ids)>3584:raise ValueError('Round input too long; refusing to truncate '+row['id'])
        e=encoder(row);assert e['input_ids']==ids and any(x!=-100 for x in e['labels'][1:])
        assert e['retention_reference']==row['retention_reference']
        if len(encoded_examples)<2 and (not encoded_examples or e['retention_reference']!=encoded_examples[0]['retention_reference']):encoded_examples.append(e)
        ready.append(row);lengths.append(len(ids))
    assert len(encoded_examples)==2
    batch=DataCollatorForSeq2Seq(tok,padding=True,label_pad_token_id=-100)([{k:v for k,v in e.items() if k!='validation'} for e in encoded_examples])
    assert batch['retention_reference'].tolist()==[e['retention_reference'] for e in encoded_examples]
    assert not {r['group_id'] for r in ready}&{t['group_id'] for s in ['val','test'] for t in read(DATA/f'tasks_{s}.jsonl')}
    name=f'round_{round_number:02d}_train_ready.jsonl';write(DATA/name,ready)
    cfg={'model':'runs/distill_fullsft_base','init_adapter':parent(round_number),'data_path':str((DATA/name).relative_to(ROOT)),
         'validation_data_path':'runs/tool_distill_v4/data/val_ready.jsonl','output_dir':f'runs/tool_distill_v4/round_{round_number:02d}/student',
         'epochs':1,'batch_size':4,'accumulation_steps':2,'max_length':4096,'learning_rate':m['learning_rate'],
         'weight_decay':0.01,'optimizer':'adamw','grad_clip':1.0,'device':'cuda','dtype':'bfloat16','seed':m['seed']+round_number,
         'cpu_threads':4,'log_steps':25,'save_steps':100,'save_training_state':True,'save_epoch_adapters':True,
         'retention_adapter':'runs/frozen/student-distill-r2-20261204/adapter','retention_kl_weight':m['retention_kl_weight'],
         'retention_temperature':m['retention_temperature']}
    folder=RUN/f'round_{round_number:02d}';save(folder/'config.json',cfg)
    result={'round':round_number,'rows':len(ready),'max_tokens':max(lengths),'source_adapter_sha256':expected,
            'retention_reference_sha256':REFERENCE_SHA,'old_reference_rows':sum(x['retention_reference'] for x in ready),
            'training_sha256':sha(DATA/name),'all_targets_retained':True,'base_shards_verified':True,'collator_mask_verified':True}
    save(folder/'input_verification.json',result);print(canonical(result),flush=True)

def result(round_number):
    import torch
    folder=RUN/f'round_{round_number:02d}';manifest=load(folder/'student/run_manifest.json')
    state=torch.load(folder/'student/checkpoint.pt',map_location='cpu',weights_only=True)
    assert state['progress']['completed_epochs']==1
    count=sum(x['exp_avg'].numel() for x in state['optimizer']['state'].values());assert count==6430720,count
    assert manifest['retention_reference']['reference_trainable_parameters']==0
    assert manifest['retention_reference']['adapter_sha256']==REFERENCE_SHA
    assert sha(Path(manifest['initial_adapter']['path'])/'adapter_model.safetensors')==manifest['initial_adapter']['weights_sha256']
    assert sha(ROOT/'runs/frozen/student-distill-r2-20261204/adapter/adapter_model.safetensors')==REFERENCE_SHA
    metrics=read(folder/'student/retention_metrics.jsonl');assert metrics and sum(x['reference_tokens'] for x in metrics)>0
    d={'round':round_number,'adapter':str((folder/'student/adapter').relative_to(ROOT)),
       'adapter_sha256':sha(folder/'student/adapter/adapter_model.safetensors'),'source_adapter_sha256':manifest['initial_adapter']['weights_sha256'],
       'optimizer_parameters_verified':count,'optimizer_tensors':len(state['optimizer']['state']),
       'reference_trainable_parameters':0,'retention_reference_sha256':REFERENCE_SHA,
       'reference_target_tokens':sum(x['reference_tokens'] for x in metrics),
       'mean_kl_per_old_token':sum(x['kl_sum'] for x in metrics)/sum(x['reference_tokens'] for x in metrics),
       'updates':state['progress']['global_step'],'initial_and_source_weights_preserved':True}
    save(folder/'result.json',d);print(canonical(d),flush=True)

def paired(a,b):
    before={x['id']:x for x in a['records']};after={x['id']:x for x in b['records']};assert before.keys()==after.keys()
    return {'gained':[i for i in before if not before[i]['passed'] and after[i]['passed']],
            'lost':[i for i in before if before[i]['passed'] and not after[i]['passed']]}

def select():
    reference=load(ROOT/'runs/tool_distill_v2/evaluation/frozen_development.json')
    assert reference['adapter_sha256']==REFERENCE_SHA
    correct={x['id'] for x in reference['records'] if x['passed']};candidates=[]
    baseline=load(RUN/'evaluation/baseline_val.json');assert baseline['adapter_sha256']==START_SHA
    for r in [1,2,3]:
        tool=load(RUN/f'evaluation/round_{r:02d}_val.json');old=load(RUN/f'evaluation/round_{r:02d}_development.json')
        assert tool['adapter_sha256']==old['adapter_sha256']==load(RUN/f'round_{r:02d}/result.json')['adapter_sha256']
        lost=sorted(correct-{x['id'] for x in old['records'] if x['passed']})
        candidates.append({'round':r,'tool_validation':tool['passed'],'validation_total':tool['total'],
                           'old_development':old['passed'],'old_lost_versus_original':lost,'eligible':not lost})
    eligible=[x for x in candidates if x['eligible']]
    best=max(eligible or candidates,key=lambda x:(x['tool_validation'],x['old_development'],-x['round']))
    d={'candidates':candidates,'selected_round':best['round'],
       'candidate_adapter':f'runs/tool_distill_v4/round_{best["round"]:02d}/student/adapter',
       'old_development_gate_passed':bool(eligible),'source_tool_validation':baseline['passed'],
       'tool_validation_improved':best['tool_validation']>baseline['passed'],'test_used_for_selection':False,
       'deployed':False,'research_only':True}
    save(RUN/'evaluation/selection.json',d);print(d['candidate_adapter'])

def report():
    f=RUN/'evaluation';selection=load(f/'selection.json')
    tests={k:load(f/(k+'_test.json')) for k in ['baseline','candidate']}
    assert tests['baseline']['task_file_sha256']==tests['candidate']['task_file_sha256']==sha(DATA/'tasks_test.jsonl')
    current=load(f/'candidate_regression.json');baseline_old=load(ROOT/'runs/tool_distill_v3/evaluation/candidate_regression.json')
    original=load(ROOT/'runs/distill_glm53_round2/evaluation/selected_test.json');original_map={x['id']:x for x in original['records']}
    history={}
    for name in current['panels']:
        rows=[x for x in current['records'] if x['panel']==name];source=[x for x in baseline_old['records'] if x['panel']==name]
        history[name]={**current['panels'][name],'versus_v3':paired({'records':source},{'records':rows}),
                       'versus_original':paired({'records':[original_map[x['id']] for x in rows]},{'records':rows})}
    opaque=load(f/'candidate_opaque.json');previous=load(ROOT/'runs/tool_distill_v3/evaluation/candidate_opaque.json')
    original_opaque=load(ROOT/'runs/distill_glm53_round2/evaluation/selected_opaque_test.json')
    historical=load(f/'candidate_historical200.json');before_history=load(ROOT/'runs/tool_distill_v3/evaluation/candidate_corrected200.json')
    assert historical['task_file_sha256']==before_history['task_file_sha256']
    full=selection['old_development_gate_passed'] and not any(v[ref]['lost'] for v in history.values() for ref in ['versus_v3','versus_original'])
    full=full and not paired(previous,opaque)['lost'] and not paired(original_opaque,opaque)['lost']
    result={'experiment':'tool_distill_v4','method':'three student-state correction rounds with old-training replay and frozen old-student KL',
        'data':load(DATA/'manifest.json'),'selection':selection,
        'rounds':[load(RUN/f'round_{r:02d}/result.json') for r in [1,2,3]],
        'new_tool_test':{k:{n:v for n,v in d.items() if n!='records'} for k,d in tests.items()},
        'new_tool_paired':paired(tests['baseline'],tests['candidate']),'historical200':{
            'source_passed':before_history['passed'],'candidate_passed':historical['passed'],'total':historical['total'],
            'by_family':historical['by_family'],'paired':paired(before_history,historical),'scope':'Previously examined corrected-v3 tasks; historical regression only.'},
        'old_regressions':history,'old_opaque':{'panels':opaque['panels'],'versus_v3':paired(previous,opaque),'versus_original':paired(original_opaque,opaque)},
        'full_retention_gate_passed':bool(full),'deployed':False,'weights_distribution':'private_local_and_training_server',
        'limitations':['One seed; fictional read-only exact-extraction tasks.','Multiple factors changed; no isolated causal claim for retention KL.',
                       'External teacher supplies trajectories, not logits. Frozen old-student KL is a preservation regularizer.',
                       'Fresh final test used after all rounds and selection; historical panels are not new holdouts.']}
    save(f/'experiment_report.json',result)
    print(canonical({'new_test':{k:d['passed'] for k,d in tests.items()},'selected_round':selection['selected_round'],
                     'old_panels':current['panels'],'full_retention_gate_passed':bool(full)}),flush=True)

def export_phase(round_number):
    import tarfile
    archive=RUN/f'phase_{round_number:02d}_records.tgz'
    if archive.exists():
        print(canonical({'archive':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive)}));return
    paths=[]
    if round_number==0:
        paths=[RUN/'evaluation'/f'{name}.json' for name in ['baseline_val','round_01_student_train']]
    else:
        paths=[RUN/f'evaluation/round_{round_number:02d}_{panel}.json' for panel in ['val','development']]
        if round_number<3:paths.append(RUN/f'evaluation/round_{round_number+1:02d}_student_train.json')
        paths += [RUN/f'round_{round_number:02d}'/name for name in ['result.json','config.json','input_verification.json','student/metrics.jsonl','student/retention_metrics.jsonl','student/run_manifest.json']]
    for path in paths:assert path.exists(),path.name
    with tarfile.open(archive,'w:gz') as t:
        for path in paths:t.add(path,arcname=str(path.relative_to(ROOT)))
    print(canonical({'archive':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','result','select','report','export']);p.add_argument('--round',type=int,default=1)
    a=p.parse_args();assert 0<=a.round<=3
    if a.command=='export':export_phase(a.round);raise SystemExit()
    assert 1<=a.round<=3
    if a.command in ['prepare','result']:globals()[a.command](a.round)
    else:globals()[a.command]()
