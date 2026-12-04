"""Bounded API collection: teacher sees only the question and real observations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
import time

from .data import DATA, ROOT, read, sha, write
from .environment import TOOLS, canonical
from .rollout import run

class BudgetExceeded(RuntimeError): pass

def collect(folder=DATA,workers=4,smoke=0,retry_http=False):
    import httpx
    from dotenv import dotenv_values
    from model.serving.tool_protocol import template_messages
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for n,h in manifest['files'].items():
        if sha(folder/n)!=h:raise ValueError('Frozen input changed: '+n)
    for n,h in manifest['sources'].items():
        if sha(ROOT/Path(n.replace('\\','/')))!=h:raise ValueError('Frozen environment changed: '+n)
    settings=dotenv_values(ROOT/'agent/.env.local')
    if settings.get('OPENAI_MODEL')!='glm-5.3':raise ValueError('Expected verified teacher configuration')
    endpoint=settings['OPENAI_API_BASE'].rstrip('/')+'/chat/completions'
    key=settings['OPENAI_API_KEY']
    output=folder/'teacher_episodes.jsonl'; events_file=folder/'teacher_requests.jsonl'
    saved_source=folder/'teacher_episodes_audited.jsonl'
    if not saved_source.exists():saved_source=output
    saved={r['id']:r for r in read(saved_source)} if saved_source.exists() else {}
    events=read(events_file) if events_file.exists() else []
    budget={'requests':len(events),'reported_tokens':sum(e.get('usage',{}).get('total_tokens',0) for e in events),'reserved':0}
    limits=manifest['teacher_budget'];lock=threading.Lock()
    rows=read(folder/'tasks_train.jsonl')+read(folder/'tasks_val.jsonl')
    if smoke:
        selected=[];counts=Counter()
        for task in rows:
            if task['split']=='train' and counts[task['family']]<smoke:
                selected.append(task);counts[task['family']]+=1
        rows=selected
    pending=[r for r in rows if r['id'] not in saved or
             (retry_http and saved[r['id']]['status']=='RuntimeError' and saved[r['id']]['rounds']==0)]

    def append(path,value):
        with path.open('a',encoding='utf-8') as f:f.write(canonical(value)+'\n')

    def episode(task):
        with httpx.Client(trust_env=False,timeout=100) as client:
            def complete(messages,tools):
                body={'model':'glm-5.3','messages':messages,'tools':tools,'tool_choice':'auto',
                      'temperature':0,'max_tokens':4096,'thinking':{'type':'enabled'},'reasoning_effort':'low'}
                # Conservative byte upper bound protects the shared token budget while calls are in flight.
                reservation=len(canonical(body).encode('utf-8'))+4096
                for attempt in range(2):
                    with lock:
                        if budget['requests']>=limits['max_requests'] or budget['reported_tokens']+budget['reserved']+reservation>limits['max_reported_tokens']:
                            raise BudgetExceeded('teacher_budget')
                        budget['requests']+=1;budget['reserved']+=reservation
                    usage={};status=None;data=None;error=None
                    try:
                        response=client.post(endpoint,headers={'Authorization':'Bearer '+key},json=body)
                        status=response.status_code;response.raise_for_status();data=response.json()
                        usage=data.get('usage') or {}
                    except (httpx.HTTPError,ValueError) as exc:
                        error=type(exc).__name__
                    finally:
                        with lock:
                            budget['reserved']-=reservation
                            budget['reported_tokens']+=usage.get('total_tokens',0)
                            append(events_file,{'id':task['id'],'status_code':status,'error':error,'usage':usage,'attempt':attempt+1})
                    if error:
                        if attempt==0 and (status is None or status in {429,500,502,503,504}):
                            time.sleep(1);continue
                        raise RuntimeError('teacher_http_or_json_error_'+str(status))
                    choice=data['choices'][0]
                    return {'message':choice['message'],'stop_reason':choice.get('finish_reason'),
                            'usage':usage,'model':data.get('model')}
                raise RuntimeError('teacher_retry_exhausted')
            return run(task,complete)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures={executor.submit(episode,t):t for t in pending}
        for future in as_completed(futures):
            task=futures[future]
            result=future.result()
            with lock:
                saved[task['id']]=result;append(output,result)
            if len(saved)%10==0 or smoke:
                print(canonical({'episodes':len(saved),'accepted':sum(r['passed'] for r in saved.values()),
                                 'requests':budget['requests'],'reported_tokens':budget['reported_tokens'],
                                 'last_family':task['family'],'last_passed':result['passed']}),flush=True)
    lookup={r['id']:r for r in read(folder/'tasks_train.jsonl')+read(folder/'tasks_val.jsonl')}
    accepted=[];validation=[];accepted_episodes=Counter()
    for id,result in saved.items():
        if not result['passed']:continue
        task=lookup[id]
        training_messages=template_messages(result['messages'])
        for message in training_messages:
            if message.get('tool_calls'):
                message['tool_calls']=canonical(message['tool_calls'])
        accepted_episodes[task['split']]+=1
        for i,message in enumerate(training_messages):
            if message['role']!='assistant':continue
            row={'id':id+f':decision:{i}','group_id':task['group_id'],
                 'mode':'executed_tool_decision','family':task['family'],
                 'origin':'glm53_real_tool_execution','source_episode_id':id,
                 'supervise_last_assistant':True,
                 'messages':training_messages[:i+1],'tools':canonical(TOOLS)}
            (accepted if task['split']=='train' else validation).append(row)
    replay=read(folder/'replay.jsonl')
    write(folder/'train.jsonl',accepted+replay)
    if validation:write(folder/'val.jsonl',validation)
    summary={'teacher':'glm-5.3','thinking':'enabled','reasoning_effort':'low','max_tokens_per_call':4096,
             'tasks_sampled':len(saved),'accepted_train_episodes':accepted_episodes['train'],
             'accepted_val_episodes':accepted_episodes['val'],
             'training_decisions':len(accepted),'validation_decisions':len(validation),
             'replay_rows':len(replay),'training_rows':len(accepted)+len(replay),
             'requests':budget['requests'],'reported_tokens':budget['reported_tokens'],
             'by_family':{f:{'total':sum(r['family']==f for r in saved.values()),
                             'passed':sum(r['family']==f and r['passed'] for r in saved.values())}
                          for f in manifest['families']},
             'statuses':dict(Counter(r['status'] for r in saved.values())),
             'train_sha256':sha(folder/'train.jsonl'),
             'validation_sha256':sha(folder/'val.jsonl') if validation else None,
             'gold_or_metadata_sent_to_teacher':False,'failed_semantic_cases_resampled':False,
             'complete':len(saved)==540}
    episodes=list(saved.values())
    summary['actual_tool_calls']=dict(Counter(c['name'] for r in episodes for c in r['calls']))
    summary['successful_empty_recoveries']=sum(r['passed'] and any(
        c['name']=='search' and c['result'].get('hits')==[] and i<len(r['calls'])-1
        for i,c in enumerate(r['calls'])) for r in episodes)
    summary['successful_read_pagination']=sum(r['passed'] and any(
        c['name']=='read' and c['arguments'].get('offset',0)>0 for c in r['calls']) for r in episodes)
    (folder/'teacher_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(canonical(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=DATA)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--smoke-per-family',type=int,default=0)
    p.add_argument('--retry-http-errors',action='store_true')
    a=p.parse_args();collect(a.data_dir,a.workers,a.smoke_per_family,a.retry_http_errors)
