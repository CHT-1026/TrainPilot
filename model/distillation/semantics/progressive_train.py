"""Continue the semantic-only adapter on actual business-dialogue state shapes."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path

ROOT=Path("runs/semantic_v2_20261211")
from .remote_train import idle


def main():
    global ROOT
    p=argparse.ArgumentParser();p.add_argument('--train-gpu',required=True);p.add_argument('--eval-gpu',required=True)
    p.add_argument('--run',type=Path,default=ROOT);p.add_argument('--skip-final-tests',action='store_true');a=p.parse_args();ROOT=a.run
    if (ROOT/'training.started').exists():raise FileExistsError('PRESERVE_PROGRESSIVE_EXPERIMENT')
    cfg=json.loads((ROOT/'config.json').read_text())
    from transformers import AutoTokenizer
    from model.dataset.dataset import QwenSFTEncoder
    tok=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True);enc=QwenSFTEncoder(tok,cfg['max_length']);wide=QwenSFTEncoder(tok,100000)
    groups={};prompts={};lengths=[]
    for key in ['data_path','validation_data_path']:
        groups[key]=set();prompts[key]=set()
        for line in Path(cfg[key]).read_text().splitlines():
            row=json.loads(line);x=enc(row);assert x==wide(row) and any(t!=-100 for t in x['labels'][1:])
            lengths.append(len(x['input_ids']));groups[key].add(row['group_id']);prompts[key].add(row['messages'][1]['content'])
    assert not groups['data_path']&groups['validation_data_path'] and not prompts['data_path']&prompts['validation_data_path']
    (ROOT/'preflight.json').write_text(json.dumps({'rows':len(lengths),'max_tokens':max(lengths),'no_truncation':True,'groups_disjoint':True,'prompts_disjoint':True},indent=2))
    assert idle(a.train_gpu) and idle(a.eval_gpu)
    env={**os.environ,'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
    with (ROOT/'training.log').open('wb') as log:
        train=subprocess.Popen(['.venv/bin/python','-u','-m','model.trainer.qwen_lora_sft','--config',str(ROOT/'config.json')],
            stdout=log,stderr=subprocess.STDOUT,env={**env,'CUDA_VISIBLE_DEVICES':a.train_gpu},start_new_session=True)
    (ROOT/'training.started').write_text(json.dumps({'pid':train.pid,'gpu':a.train_gpu}));print('PROGRESSIVE_TRAINING_STARTED',train.pid,flush=True)
    from model.distillation.planning_v2.checkpoint import export
    queue=[];seen=set();current=None;last=0;evals=[]
    while True:
        checkpoint=ROOT/'student/checkpoint.pt'
        if checkpoint.exists() and checkpoint.stat().st_mtime_ns!=last:
            last=checkpoint.stat().st_mtime_ns
            adapter=export(checkpoint,cfg['init_adapter'],ROOT/'candidates',expected_parameters=6430720)
            name=adapter.parent.name
            if name in {'step_0100','step_0200','step_0400'} and name not in seen:
                seen.add(name)
                queue.extend([(name,str(adapter),'progressive',ROOT/'data/selection_progressive.jsonl'),
                              (name,str(adapter),'original',ROOT/'data/selection_original.jsonl')])
        if current and current.poll() is not None:
            assert current.returncode==0,'VALIDATION_FAILED';current=None
        if current is None and queue and idle(a.eval_gpu):
            name,adapter,panel,source=queue.pop(0);output=ROOT/f'validation/{name}_{panel}.json'
            with (ROOT/f'{name}_{panel}.log').open('wb') as log:
                current=subprocess.Popen(['.venv/bin/python','-u','-m','model.distillation.semantics.evaluate','--adapter',adapter,
                    '--source',str(source),'--output',str(output)],stdout=log,stderr=subprocess.STDOUT,
                    env={**env,'CUDA_VISIBLE_DEVICES':a.eval_gpu},start_new_session=True)
            evals.append((name,adapter,panel));print('VALIDATING',name,panel,current.pid,flush=True)
        if train.poll() is not None and not queue and current is None:
            assert train.returncode==0,'TRAINING_FAILED'
            final=export(checkpoint,cfg['init_adapter'],ROOT/'candidates',expected_parameters=6430720)
            if final.parent.name in seen:break
        time.sleep(2)
    candidates=[]
    for name in sorted(seen):
        panels={panel:json.loads((ROOT/f'validation/{name}_{panel}.json').read_text())['summary'] for panel in ['original','progressive']}
        metric=sum(p['exact_match'] for p in panels.values())/2
        unsafe=sum(p['unsafe_confirm'] for p in panels.values())
        candidates.append({'name':name,'mean_exact':metric,'unsafe_confirm':unsafe,'panels':panels})
    best=max(candidates,key=lambda r:(r['mean_exact'],-r['unsafe_confirm'],-int(r['name'][5:])))
    selection={'selected':best['name'],'adapter':str(ROOT/'candidates'/best['name']/'adapter'),'selection':best,'candidates':candidates,'test_used_for_selection':False}
    (ROOT/'selection.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2));print('PROGRESSIVE_SELECTED',best['name'],best['mean_exact'],flush=True)
    if a.skip_final_tests:return
    # Both previously unseen progressive states and old regression are evaluated.
    for gpu,panel,source in [(a.eval_gpu,'new_test',ROOT/'data/test_states.jsonl'),(a.train_gpu,'old_regression',Path('runs/semantic_v1_20261211/data/test.jsonl'))]:
        deadline=time.monotonic()+90
        while not idle(gpu):
            if time.monotonic()>deadline:raise TimeoutError('TEST_GPU_BUSY')
            time.sleep(2)
        with (ROOT/f'{panel}.log').open('wb') as log:
            proc=subprocess.Popen(['.venv/bin/python','-u','-m','model.distillation.semantics.evaluate','--adapter',selection['adapter'],
                '--source',str(source),'--output',str(ROOT/f'{panel}.json')],stdout=log,stderr=subprocess.STDOUT,
                env={**env,'CUDA_VISIBLE_DEVICES':gpu},start_new_session=True)
        (ROOT/f'{panel}.started').write_text(json.dumps({'pid':proc.pid}));print('PROGRESSIVE_TEST_STARTED',panel,proc.pid,flush=True)


if __name__=='__main__':main()
