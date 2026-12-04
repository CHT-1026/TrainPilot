"""Executed demonstrations plus teacher continuation from student-visited training states."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import random
import threading
import time

from .round3_data import ROOT,RUN,DATA
from .data import read,write,sha
from .environment import TOOLS,canonical
from .rollout import run

class CollectorLock:
    def __init__(self,path):self.path=path
    def acquire(self,timeout=0):
        self.file=self.path.open('a+b')
        if self.path.stat().st_size==0:self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    def release(self):self.file.close()

def training_rows(task,result,origin):
    from model.serving.tool_protocol import template_messages
    messages=template_messages(result['messages'])
    for m in messages:
        if m.get('tool_calls'):m['tool_calls']=canonical(m['tool_calls'])
    start=result.get('teacher_start_message_index',2)
    returned={m['tool_call_id']:json.loads(m['content']) for m in result['messages'] if m['role']=='tool'}
    def valid_action(message):
        calls=message.get('tool_calls')
        if isinstance(calls,str):calls=json.loads(calls)
        return not calls or all('error' not in returned[c['id']] for c in calls)
    return [{'id':result['id']+f':{origin}:{i}','group_id':task['group_id'],
             'mode':'executed_tool_decision','family':task['family'],'origin':origin,
             'source_episode_id':task['id'],'supervise_last_assistant':True,
             'messages':messages[:i+1],'tools':canonical(TOOLS)}
            for i,m in enumerate(messages) if i>=start and m['role']=='assistant' and valid_action(m)]

def collect(mode,workers,limit):
    import httpx
    from dotenv import dotenv_values
    lockfile=CollectorLock(DATA/'teacher.lock');lockfile.acquire()
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    for name,h in manifest['files'].items():assert sha(DATA/name)==h,name
    assert sha(Path(__file__).with_name('round3_data.py'))==manifest['source_sha256']
    assert sha(Path(__file__).with_name('environment.py'))==manifest['environment_sha256']
    assert sha(Path(__file__).with_name('scoring.py'))==manifest['scorer_sha256']
    settings=dotenv_values(ROOT/'agent/.env.local')
    assert settings.get('OPENAI_MODEL')=='glm-5.3'
    url=settings['OPENAI_API_BASE'].rstrip('/')+'/chat/completions';key=settings['OPENAI_API_KEY']
    ledger=DATA/'teacher_requests.jsonl';prior=read(ledger) if ledger.exists() else []
    budget={'requests':len(prior),'tokens':sum(x.get('usage',{}).get('total_tokens',0) for x in prior),'reserved':0}
    cap=manifest['teacher_budget'];mutex=threading.Lock()
    rows=read(DATA/'tasks_train.jsonl')+read(DATA/'tasks_val.jsonl')
    seeds={}
    if mode=='corrections':
        tasks={r['id']:r for r in read(DATA/'student_train_tasks.jsonl')}
        student=json.loads((RUN/'evaluation/student_training_rollouts.json').read_text(encoding='utf-8'))
        assert student['adapter_sha256']==manifest['start_adapter_sha256']
        assert student['task_file_sha256']==sha(DATA/'student_train_tasks.jsonl')
        rows=[];counts=Counter()
        for r in student['records']:
            if r['passed'] or counts[r['family']]>=manifest['correction_max_per_family']:continue
            t=tasks[r['id']];assert t['split']=='train'
            rows.append(t);counts[r['family']]+=1
            # A needless call on a greeting cannot be undone; label the real initial state instead.
            seeds[t['id']]=[] if t['family']=='no_tool' else r['calls'][:manifest['correction_seed_calls_limit']]
        write(DATA/'correction_tasks.jsonl',rows)
    output=DATA/(mode+'_episodes.jsonl');saved={r['id']:r for r in read(output)} if output.exists() else {}
    pending=[t for t in rows if t['id'] not in saved]
    if limit:pending=pending[:limit]
    def append(path,value):
        with path.open('a',encoding='utf-8') as f:f.write(canonical(value)+'\n')
    def episode(task):
        with httpx.Client(trust_env=False,timeout=120) as client:
            def complete(messages,tools):
                payload={'model':'glm-5.3','messages':messages,'tools':tools,'tool_choice':'auto',
                         'temperature':0,'max_tokens':4096,'thinking':{'type':'enabled'},'reasoning_effort':'low'}
                reservation=len(canonical(payload).encode('utf-8'))+4096
                for attempt in range(2):
                    with mutex:
                        if budget['requests']>=cap['max_requests'] or budget['tokens']+budget['reserved']+reservation>cap['max_reported_tokens']:
                            raise RuntimeError('TeacherBudgetExceeded')
                        budget['requests']+=1;budget['reserved']+=reservation
                    usage={};status=None;error=None;data=None
                    try:
                        response=client.post(url,headers={'Authorization':'Bearer '+key},json=payload)
                        status=response.status_code;response.raise_for_status();data=response.json();usage=data.get('usage') or {}
                    except (httpx.HTTPError,ValueError) as exc:error=type(exc).__name__
                    finally:
                        with mutex:
                            budget['reserved']-=reservation;budget['tokens']+=usage.get('total_tokens',0)
                            append(ledger,{'id':task['id'],'mode':mode,'status_code':status,'error':error,'usage':usage,'attempt':attempt+1})
                    if error:
                        if attempt==0 and (status is None or status in {429,500,502,503,504}):time.sleep(1);continue
                        raise RuntimeError('TeacherHTTPError_'+str(status))
                    choice=data['choices'][0]
                    return {'message':choice['message'],'stop_reason':choice.get('finish_reason'),'usage':usage}
                raise RuntimeError('TeacherRetryExceeded')
            return run(task,complete,seed_calls=seeds.get(task['id'],()))
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures={executor.submit(episode,t):t for t in pending}
            for f in as_completed(futures):
                result=f.result();saved[result['id']]=result;append(output,result)
                if len(saved)%10==0 or limit:
                    print(canonical({'mode':mode,'episodes':len(saved),'accepted':sum(r['passed'] for r in saved.values()),
                                     'requests':budget['requests'],'tokens':budget['tokens']}),flush=True)
        summary={'mode':mode,'planned_episodes':len(rows),'completed':len(saved),'accepted':sum(r['passed'] for r in saved.values()),
                 'requests_total':budget['requests'],'reported_tokens_total':budget['tokens'],
                 'seeded_student_calls':sum(r['seed_call_count'] for r in saved.values()),
                 'statuses':dict(Counter(r['status'] for r in saved.values())),
                 'complete':len(saved)==len(rows),'semantic_failures_resampled':False,'teacher_sees_gold':False}
        (DATA/(mode+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        print(canonical(summary),flush=True)
    finally:lockfile.release()

def assemble():
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    for name in ['demonstrations','corrections']:
        assert json.loads((DATA/(name+'_summary.json')).read_text(encoding='utf-8'))['complete'],name
    assert json.loads((DATA/'demonstrations_summary.json').read_text(encoding='utf-8'))['accepted']>=400
    tasks={r['id']:r for s in ['train','val'] for r in read(DATA/f'tasks_{s}.jsonl')}
    examples=[];validation=[];counts=Counter();episode_counts=Counter();excluded=Counter()
    for name in ['demonstrations','corrections']:
        for r in read(DATA/(name+'_episodes.jsonl')):
            if not r['passed']:continue
            t=tasks[r['id']];rows=training_rows(t,r,name)
            decisions=sum(m['role']=='assistant' for m in r['messages'][r.get('teacher_start_message_index',2):])
            excluded[name+'/'+t['split']]+=decisions-len(rows)
            episode_counts[name+'/'+t['split']]+=1
            if t['split']=='val':validation.extend(rows);continue
            for _ in range(3 if name=='corrections' else 1):examples.extend(rows)
            counts[name]+=len(rows)
    combined=read(DATA/'old_replay.jsonl')+read(DATA/'prior_tools.jsonl')+examples
    # Keep deliberate correction weighting; do not count repeats as independent cases.
    random.Random(manifest['seed']).shuffle(combined)
    write(DATA/'train.jsonl',combined);write(DATA/'val.jsonl',validation)
    train_groups={r['group_id'] for r in combined}
    assert not train_groups&{r['group_id'] for s in ['val','test'] for r in read(DATA/f'tasks_{s}.jsonl')}
    summary={'accepted_episodes':dict(episode_counts),'new_decisions_before_weighting':dict(counts),
             'correction_weight':3,'old_replay_rows':4204,'prior_tool_decisions':1654,
             'training_rows':len(combined),'validation_decisions':len(validation),
             'train_sha256':sha(DATA/'train.jsonl'),'val_sha256':sha(DATA/'val.jsonl'),
             'student_states_from_train_only':True,'student_actions_are_context_not_labels':True,
             'invalid_teacher_decisions_excluded':dict(excluded),
             'invalid_teacher_actions_preserved_as_masked_context':True,
             'seed_history_normalization':'one assistant message per reexecuted call'}
    (DATA/'assembly.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(canonical(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['demonstrations','corrections','assemble'])
    p.add_argument('--workers',type=int,default=6);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    if a.mode=='assemble':assemble()
    else:collect(a.mode,a.workers,a.limit)
