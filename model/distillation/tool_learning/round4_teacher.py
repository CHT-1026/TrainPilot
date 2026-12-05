"""Local-only API teacher; aggregate train-state corrections without exposing credentials."""
import argparse,json,random,threading,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from .round4_data import ROOT,RUN,DATA,START_SHA,critical
from .data import read,write,sha
from .environment import canonical
from .rollout import run
from .round3_teacher import CollectorLock,training_rows

def verify():
    m=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    for n,h in m['files'].items():assert sha(DATA/n)==h,n
    from pathlib import Path
    assert sha(Path(__file__).with_name('environment.py'))==m['environment_sha256']
    assert sha(Path(__file__).with_name('scoring.py'))==m['scorer_sha256']
    assert sha(Path(__file__).with_name('round4_data.py'))==m['generator_sha256']
    return m

def collect(mode,round_number=1,workers=6):
    import httpx
    from dotenv import dotenv_values
    m=verify();lock=CollectorLock(DATA/'teacher.lock');lock.acquire()
    settings=dotenv_values(ROOT/'agent/.env.local');assert settings.get('OPENAI_MODEL')=='glm-5.3'
    url=settings['OPENAI_API_BASE'].rstrip('/')+'/chat/completions';key=settings['OPENAI_API_KEY']
    ledger=DATA/'teacher_requests.jsonl';history=read(ledger) if ledger.exists() else []
    budget={'requests':len(history),'tokens':sum(x.get('usage',{}).get('total_tokens',0) for x in history),'reserved':0}
    mutex=threading.Lock();seeds={}
    if mode=='bootstrap':tasks=read(DATA/'bootstrap_tasks.jsonl');prefix='bootstrap'
    else:
        prefix=f'round_{round_number:02d}_corrections'
        source=json.loads((RUN/f'evaluation/round_{round_number:02d}_student_train.json').read_text(encoding='utf-8'))
        expected=START_SHA if round_number==1 else json.loads((RUN/f'round_{round_number-1:02d}/result.json').read_text(encoding='utf-8'))['adapter_sha256']
        assert source['adapter_sha256']==expected
        assert source['task_file_sha256']==sha(DATA/f'round_{round_number:02d}_student_tasks.jsonl')
        all_tasks={t['id']:t for t in read(DATA/f'round_{round_number:02d}_tasks_train.jsonl')}
        counts=Counter();tasks=[]
        for row in source['records']:
            if row['passed'] or counts[row['family']]>=m['max_corrections_per_family']:continue
            t=all_tasks[row['id']];assert t['split']=='train';tasks.append(t);counts[t['family']]+=1
            seeds[t['id']]=[] if t['family']=='no_tool' else row['calls'][:m['correction_seed_calls_limit']]
        write(DATA/(prefix+'_tasks.jsonl'),tasks)
    output=DATA/(prefix+'.jsonl');saved={r['id']:r for r in read(output)} if output.exists() else {}
    pending=[t for t in tasks if t['id'] not in saved]
    def append(path,value):
        with path.open('a',encoding='utf-8') as f:f.write(canonical(value)+'\n')
    def episode(task):
        with httpx.Client(trust_env=False,timeout=120) as client:
            def complete(messages,tools):
                payload={'model':'glm-5.3','messages':messages,'tools':tools,'tool_choice':'auto','temperature':0,
                         'max_tokens':4096,'thinking':{'type':'enabled'},'reasoning_effort':'low'}
                reserve=len(canonical(payload).encode('utf-8'))+4096
                for attempt in range(2):
                    with mutex:
                        cap=m['teacher_budget']
                        if budget['requests']>=cap['max_requests'] or budget['tokens']+budget['reserved']+reserve>cap['max_reported_tokens']:
                            raise RuntimeError('TeacherBudgetExceeded')
                        budget['requests']+=1;budget['reserved']+=reserve
                    usage={};status=None;error=None
                    try:
                        response=client.post(url,headers={'Authorization':'Bearer '+key},json=payload)
                        status=response.status_code;response.raise_for_status();data=response.json();usage=data.get('usage') or {}
                    except (httpx.HTTPError,ValueError) as exc:error=type(exc).__name__
                    finally:
                        with mutex:
                            budget['reserved']-=reserve;budget['tokens']+=usage.get('total_tokens',0)
                            append(ledger,{'phase':prefix,'id':task['id'],'status_code':status,'error':error,'usage':usage,'attempt':attempt+1})
                    if error:
                        if attempt==0 and (status is None or status in {429,500,502,503,504}):time.sleep(1);continue
                        raise RuntimeError('TeacherHTTPError_'+str(status))
                    choice=data['choices'][0]
                    return {'message':choice['message'],'stop_reason':choice.get('finish_reason'),'usage':usage}
            return run(task,complete,seed_calls=seeds.get(task['id'],()))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(episode,t) for t in pending]
            for future in as_completed(futures):
                result=future.result();saved[result['id']]=result;append(output,result)
                if len(saved)%10==0:print(canonical({'phase':prefix,'completed':len(saved),'accepted':sum(r['passed'] for r in saved.values()),'requests':budget['requests'],'tokens':budget['tokens']}),flush=True)
        summary={'phase':prefix,'planned':len(tasks),'completed':len(saved),'accepted':sum(r['passed'] for r in saved.values()),
                 'complete':len(saved)==len(tasks),'requests_total':budget['requests'],'reported_tokens_total':budget['tokens'],
                 'statuses':dict(Counter(r['status'] for r in saved.values())),
                 'semantic_failures_resampled':False,'teacher_sees_gold':False,'source_split':'train'}
        (DATA/(prefix+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        print(canonical(summary),flush=True)
    finally:lock.release()

def take(pool,count,rng):
    assert pool
    output=[]
    while len(output)<count:
        part=list(pool);rng.shuffle(part);output.extend(part[:count-len(output)])
    return output

def assemble(round_number):
    m=verify();examples=[];latest=[];excluded=Counter();episodes=Counter()
    for prefix,taskfile in [('bootstrap','bootstrap_tasks.jsonl')]+[(f'round_{r:02d}_corrections',f'round_{r:02d}_tasks_train.jsonl') for r in range(1,round_number+1)]:
        assert json.loads((DATA/(prefix+'_summary.json')).read_text(encoding='utf-8'))['complete']
        tasks={t['id']:t for t in read(DATA/taskfile)}
        for result in sorted(read(DATA/(prefix+'.jsonl')),key=lambda x:x['id']):
            if not result['passed']:continue
            rows=training_rows(tasks[result['id']],result,prefix);examples.extend(rows);episodes[prefix]+=1
            excluded[prefix]+=sum(x['role']=='assistant' for x in result['messages'][result.get('teacher_start_message_index',2):])-len(rows)
            if prefix==f'round_{round_number:02d}_corrections':latest.extend(rows)
    old=read(DATA/'old_replay.jsonl');random.Random(m['seed']).shuffle(old)
    start=(round_number-1)*m['old_cyclic_rows'];cyclic=[old[i%len(old)] for i in range(start,start+m['old_cyclic_rows'])]
    rng=random.Random(m['seed']+round_number)
    old_rows=cyclic+take([x for x in old if critical(x)],m['old_critical_rows'],rng)
    native=take(read(DATA/'tool_replay.jsonl'),m['historical_tool_rows'],rng)
    fresh=take(examples+latest,m['new_teacher_rows'],rng)
    combined=[]
    for rows,keep,origin in [(old_rows,True,'old_retention_replay'),(native,False,'prior_tool_replay'),(fresh,False,'aggregated_teacher')]:
        for source in rows:
            row=dict(source);row['retention_reference']=keep;row['source_origin']=row.get('origin','');row['origin']=origin;combined.append(row)
    assert len(combined)==m['rows_per_round']
    rng.shuffle(combined);name=f'round_{round_number:02d}_train.jsonl';write(DATA/name,combined)
    assert not {r['group_id'] for r in combined}&{t['group_id'] for s in ['val','test'] for t in read(DATA/f'tasks_{s}.jsonl')}
    summary={'round':round_number,'rows':len(combined),'old_reference_rows':len(old_rows),'historical_tool_rows':len(native),
             'new_teacher_rows_with_repetition':len(fresh),'unique_available_teacher_decisions':len({x['id'] for x in examples}),
             'latest_correction_decisions':len(latest),'accepted_teacher_episodes':dict(episodes),
             'invalid_teacher_decisions_excluded':dict(excluded),'training_file':name,'sha256':sha(DATA/name),
             'student_actions_are_masked_context':True,'source_split':'train'}
    (DATA/f'round_{round_number:02d}_assembly.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(canonical(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['bootstrap','corrections','assemble']);p.add_argument('--round',type=int,default=1);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();assert 1<=a.round<=3
    if a.mode=='assemble':assemble(a.round)
    else:collect(a.mode,a.round,a.workers)
