"""Train-only teacher expression diversity and supervised student-state collection.

This is output SFT, not logits KD or RL. The student visits real LangGraph states
on fictional TRAIN episodes. Original labels are kept only when valid in the
visited context; no test trace or production database enters training.
"""
import argparse,asyncio,concurrent.futures,copy,hashlib,json,random
from pathlib import Path
from unittest.mock import patch

from .data import canonical,training_row,write

ROOT=Path('runs/semantic_v3_20261211')
PREVIOUS=Path('runs/semantic_v2_20261211')


def teacher_augmentation():
    from .teacher import augment,client
    if (ROOT/'teacher.json').exists():raise FileExistsError('PRESERVE_DIALOGUE_TEACHER')
    ROOT.mkdir(parents=True,exist_ok=True)
    styles=['简短的口语请求','礼貌地请对方代办','用能否/可不可以表达代办需求，而非询问办事教程',
            '有些犹豫但明确要办理','使用日常办公沟通的表达','表达为先填写草稿再核对']
    rows=[json.loads(s) for s in (PREVIOUS/'data/train_states.jsonl').read_text(encoding='utf-8').splitlines()]
    groups=[('empty_request',128),('progressive_type_',64),('progressive_reason_',32),('progressive_dates_',32)]
    chosen=[]
    for prefix,count in groups:
        group=[r for r in rows if r['family'].startswith(prefix)]
        rng=random.Random('teacher-diversity-'+prefix);rng.shuffle(group)
        for i in range(count):
            row=copy.deepcopy(group[i%len(group)])
            row['id']+=f'_diverse_{i:03d}'
            row['paraphrase_style']=styles[i%len(styles)]
            chosen.append(row)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool,(ROOT/'teacher.progress.jsonl').open('w',encoding='utf-8') as stream:
        for result in pool.map(augment,chosen):
            results.append(result);stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush()
            if len(results)%32==0:print(json.dumps({'teacher_done':len(results),'accepted':sum(r['accepted'] for r in results)}),flush=True)
    # Exact message overlaps with ANY existing validation/test expression are
    # excluded. This mechanical check never reads labels or model predictions.
    forbidden=set()
    for name in ['val_states','test_states']:
        forbidden.update(json.loads(s)['context']['message'] for s in (PREVIOUS/f'data/{name}.jsonl').read_text(encoding='utf-8').splitlines())
    accepted=[];seen=set()
    for result in results:
        if not result['accepted']:continue
        case=result['case'];key=canonical(case['context'])
        if case['context']['message'] in forbidden or key in seen:continue
        seen.add(key);accepted.append(case)
    write(ROOT/'teacher_accepted.jsonl',accepted)
    report={'model':client().model,'data':'Fictional TRAIN contexts only','attempted':len(results),
            'accepted_before_dedup':sum(r['accepted'] for r in results),'accepted':len(accepted),
            'reported_tokens':sum(r['reported_tokens'] for r in results),'records':results}
    (ROOT/'teacher.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False),flush=True)


async def collect_visited(args):
    from . import progressive_graph_eval as graph_eval
    from .batched_model import BatchBroker
    from agent.app.semantics.schema import SemanticDecision
    from agent.app.semantics.interpreter import validate_context
    from agent.app.semantics.slots import canonicalize_slots
    output=ROOT/'visited_train.jsonl'
    if output.exists():raise FileExistsError('PRESERVE_STUDENT_VISITED_STATES')
    ROOT.mkdir(parents=True,exist_ok=True)
    episodes=[json.loads(s) for s in (PREVIOUS/'data/train_episodes.jsonl').read_text().splitlines()]
    episodes=sorted(episodes,key=lambda e:hashlib.sha256(('visited-train-before-model-'+e['id']).encode()).hexdigest())[:240]
    broker=BatchBroker({'semantic':args.adapter});services=graph_eval.Services();semaphore=asyncio.Semaphore(12)
    records=[];rollouts=[];invalid=[]
    async def one(e):
        async with semaphore:
            def observe(index,context):
                turn=e['turns'][index];gold=SemanticDecision.model_validate(turn['gold'])
                try:
                    gold=validate_context(canonicalize_slots(gold,context),context)
                except ValueError:
                    invalid.append({'id':e['id'],'turn':index,'why':'original_label_invalid_in_student_state'});return
                records.append({'id':e['id']+f'_visited_t{index}','group_id':e['id'],'split':'train','family':turn['family'],
                                'source':'student_visited_actual_graph_train_state_with_synthetic_gold','context':copy.deepcopy(context),'gold':gold.model_dump()})
            row=await graph_eval.episode_run(e,broker,services,observe);rollouts.append(row)
            if len(rollouts)%40==0:print(json.dumps({'visited_episodes':len(rollouts),'accepted_states':len(records)}),flush=True)
    try:
        with patch('agent.app.workflows.chat_nodes.query.leave_service',services),patch('agent.app.workflows.chat_nodes.execute.leave_service',services),\
             patch('agent.app.workflows.chat_nodes.approval.leave_service',services),patch('agent.app.workflows.chat_nodes.delete.leave_service',services),\
             patch('agent.app.workflows.chat_nodes_factory.create_policy_nodes',graph_eval.no_policy_nodes),patch('agent.app.workflows.fact_memory.list_facts',return_value=[]):
            await asyncio.gather(*(one(e) for e in episodes))
    finally:broker.close()
    unique=list({canonical(r['context']):r for r in records}.values());write(output,unique)
    (ROOT/'visited_train_audit.json').write_text(json.dumps({'episodes':len(episodes),'accepted_states_before_dedup':len(records),'unique_states':len(unique),
        'skipped_original_label_invalid':len(invalid),'source_adapter':broker.hashes,'no_test_or_production_data':True,
        'outcome_passed':sum(r['outcome_passed'] for r in rollouts),'skipped':invalid,'rollouts':rollouts},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('VISITED_COMPLETE',len(unique),flush=True)


def assemble():
    data=ROOT/'data';data.mkdir(parents=True,exist_ok=True)
    if (ROOT/'config.json').exists():raise FileExistsError('PRESERVE_DIALOGUE_TRAINING')
    original=[json.loads(s) for s in (PREVIOUS/'data/sft_train.jsonl').read_text(encoding='utf-8').splitlines()]
    extra=[];counts={};weighted_keys={}
    for name in ['teacher_accepted','visited_train']:
        rows=[json.loads(s) for s in (ROOT/f'{name}.jsonl').read_text(encoding='utf-8').splitlines()]
        counts[name]=len(rows);converted=[training_row(r) for r in rows];extra.extend(converted)
        weighted_keys[name]={r['messages'][1]['content'] for r in converted}
    unique={r['messages'][1]['content']:r for r in original+extra}
    heldout=[json.loads(s) for s in (data/'expression_states.jsonl').read_text(encoding='utf-8').splitlines()]
    forbidden_contexts={canonical(r['context']) for r in heldout}
    assert not set(unique)&forbidden_contexts,'NEW_HOLDOUT_PROMPT_OVERLAP'
    # Weighting is explicit replay, not additional independent data.
    weights={'teacher_accepted':4,'visited_train':2};combined=[]
    for key,row in unique.items():
        repeat=max([1]+[weights[name] for name,keys in weighted_keys.items() if key in keys])
        combined.extend(copy.deepcopy(row) for _ in range(repeat))
    random.Random(2026121141).shuffle(combined);write(data/'sft_train.jsonl',combined)
    for panel in ['progressive','original']:
        src=PREVIOUS/f'data/selection_{panel}.jsonl';(data/f'selection_{panel}.jsonl').write_bytes(src.read_bytes())
    cfg=json.loads((PREVIOUS/'config.json').read_text())
    cfg.update(data_path=str(data/'sft_train.jsonl'),output_dir=str(ROOT/'student'),init_adapter='runs/frozen/student-semantic-v2-20261211/adapter',
               epochs=1,max_updates=400,learning_rate=1e-5,seed=2026121141,save_steps=100)
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
    manifest={'method':'SFT with teacher TRAIN paraphrases and student-visited TRAIN contexts; no logits/RL',
              'original_replay_rows':len(original),'extra_before_dedup':counts,'unique_train_contexts':len(unique),
              'explicit_replay_weights':weights,'train_rows':len(combined),
              'selection':'same frozen 256 progressive validation +256 original validation; exact mean then unsafe count then earlier step',
              'test_role':'All earlier inspected tests are regression only; never used for labels, SFT, or selection',
              'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in data.glob('*.jsonl')}}
    (data/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['teacher','collect','assemble']);p.add_argument('--adapter');a=p.parse_args()
    if a.mode=='teacher':teacher_augmentation()
    elif a.mode=='collect':
        if not a.adapter:p.error('--adapter required for collection')
        asyncio.run(collect_visited(a))
    else:assemble()


if __name__=='__main__':main()
