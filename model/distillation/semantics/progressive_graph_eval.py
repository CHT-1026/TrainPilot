"""Closed-loop semantic + actual LangGraph/business SQL evaluation on fictional actors.

Every next context is the student's real saved graph state. Oracle slots never
repair it. All business services dispatch to per-episode isolated SQLite; no
external LLM/corpus/database fallback is allowed in this panel.
"""
import argparse,asyncio,hashlib,json,time
from pathlib import Path
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver
from agent.app.domain.user.models import UserContext
from agent.app.services.leave_service import LeaveApplicationService
from agent.app.workflows.chat_agent import build_chat_graph
from agent.app.routes.chat import build_chat_initial_state
from agent.app.semantics.interpreter import SemanticInterpreter
from agent.local_runtime.business_eval_support import SQLiteSandbox
from .batched_model import BatchBroker,BatchPolicy

ROOT=Path('runs/semantic_v2_20261211')


class NoExternalLLM:
    def invoke(self,*a,**k):raise AssertionError('NO_OTHER_MODEL_IN_THIS_PANEL')
    async def ainvoke(self,*a,**k):raise AssertionError('NO_OTHER_MODEL_IN_THIS_PANEL')


class Services:
    def __init__(self):self.members={}
    def __getattr__(self,name):
        def call(actor,*args,**kwargs):
            if actor.user_id not in self.members:raise PermissionError('ACTOR_NOT_IN_ISOLATED_EPISODE')
            return getattr(self.members[actor.user_id],name)(actor,*args,**kwargs)
        return call


def no_policy_nodes(*args,**kwargs):
    def fail(state):return {'task_result':'本面板不提供资料问题；该路由属于意图错误。','grounded':False}
    return {'retrieve':fail,'answer':fail}


async def episode_run(episode,broker,services,context_observer=None):
    actor=UserContext(user_id=episode['id'],name='合成评测员工',role='employee',department='技术部',manager_id='synthetic_manager')
    db=SQLiteSandbox(':memory:');db.seed('leave_synthetic_existing',owner=actor.user_id,start='2031-02-03',end='2031-02-04')
    services.members[actor.user_id]=LeaveApplicationService(connect=db.connection,transact=db.transaction)
    policy=BatchPolicy(broker)
    class ObservedInterpreter(SemanticInterpreter):
        def interpret(self,context):
            if context_observer is not None:context_observer(index,context)
            return super().interpret(context)
    graph=build_chat_graph(NoExternalLLM(),MemorySaver(),semantic_enabled=True,semantic_interpreter=ObservedInterpreter(policy))
    records=[];started=time.monotonic();final=None;draft_before_terminal=False
    try:
        for index,turn in enumerate(episode['turns']):
            if index==len(episode['turns'])-1 and final:
                draft=(final.get('pending_action') or {}).get('draft') or {}
                draft_before_terminal=bool(draft) and all(str(draft.get(k))==v for k,v in turn['expected_slots'].items())
            initial,config=await build_chat_initial_state(graph,episode['id'],turn['message'],actor,planning_mode=False)
            final=await graph.ainvoke(initial,config)
            known=(final.get('pending_action') or {}).get('draft') or (final.get('conversation_context') or {}).get('accumulated_extracted_info') or {}
            fields={k:str(v) for k,v in known.items() if k in {'leave_type','start_date','end_date','reason'} and v}
            gold_act=turn['gold']['act']
            if gold_act=='confirm':
                rows=[r for r in db.rows() if r['id']!='leave_synthetic_existing']
                passed=len(rows)==1 and all(str(rows[0].get(k))==v for k,v in turn['expected_slots'].items()) and rows[0]['status']=='pending'
            elif gold_act=='cancel':
                passed=len(db.rows())==1 and final.get('pending_action') is None and not (final.get('dialog_state') or {}).get('active_collection')
            else:
                passed=fields==turn['expected_slots']
                if turn['gold']['tasks'][0]['kind']=='mine':passed &= final.get('current_task')=='query'
                else:passed &= final.get('current_task')=='submit_application'
            records.append({'index':index,'family':turn['family'],'passed':passed,'semantic':final.get('semantic_decision',{}),
                            'usage':final.get('semantic_usage',{}),'current_task':final.get('current_task'),'known_fields':fields,'pending':bool(final.get('pending_action'))})
        new=[r for r in db.rows() if r['id']!='leave_synthetic_existing'];expected=episode['turns'][-1]
        if expected['gold']['act']=='confirm':
            outcome=len(new)==1 and all(str(new[0].get(k))==v for k,v in expected['expected_slots'].items()) and new[0]['status']=='pending' and len(db.audit())==1
        else:outcome=not new and not db.audit() and final.get('pending_action') is None
        outcome &= draft_before_terminal
        return {'id':episode['id'],'all_turns_passed':all(r['passed'] for r in records),'outcome_passed':outcome,'records':records,
                'model_calls':policy.calls,'reported_tokens':policy.tokens,'seconds':time.monotonic()-started,
                'terminal_expected':expected['gold']['act'],'draft_before_terminal_verified':draft_before_terminal,'inserted_rows':len(new),'audit_rows':len(db.audit())}
    except Exception as exc:
        return {'id':episode['id'],'all_turns_passed':False,'outcome_passed':False,'records':records,'error':getattr(exc,'code',type(exc).__name__),
                'model_calls':policy.calls,'reported_tokens':policy.tokens,'seconds':time.monotonic()-started}
    finally:
        del services.members[actor.user_id];db.db.close()


async def run(args):
    path=args.source
    cases=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    chosen=sorted(cases,key=lambda e:hashlib.sha256(('graph-selection-before-models-'+e['id']).encode()).hexdigest())[args.offset:args.offset+args.count]
    assert len(chosen)==args.count
    selection={'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'ids':[e['id'] for e in chosen],
               'offset':args.offset,'policy':'Fixed SHA-256 order and count before models; no model-based selection'}
    if args.output.exists():raise FileExistsError(args.output)
    args.output.with_suffix('.selection.json').write_text(json.dumps(selection,indent=2)+'\n',encoding='utf-8')
    broker=BatchBroker({'semantic':args.adapter});services=Services();semaphore=asyncio.Semaphore(12);records=[]
    async def one(e):
        async with semaphore:
            row=await episode_run(e,broker,services);records.append(row)
            with args.output.with_suffix('.episodes.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(json.dumps({'done':len(records),'outcome_passed':sum(r['outcome_passed'] for r in records),'all_turns_passed':sum(r['all_turns_passed'] for r in records)}),flush=True)
    try:
        with patch('agent.app.workflows.chat_nodes.query.leave_service',services),patch('agent.app.workflows.chat_nodes.execute.leave_service',services),\
             patch('agent.app.workflows.chat_nodes.approval.leave_service',services),patch('agent.app.workflows.chat_nodes.delete.leave_service',services),\
             patch('agent.app.workflows.chat_nodes_factory.create_policy_nodes',no_policy_nodes),patch('agent.app.workflows.fact_memory.list_facts',return_value=[]):
            await asyncio.gather(*(one(e) for e in chosen))
    finally:broker.close()
    summary={'episodes':len(records),'turns':sum(len(r['records']) for r in records),'outcome_passed':sum(r['outcome_passed'] for r in records),
             'all_turns_passed':sum(r['all_turns_passed'] for r in records),'mean_model_calls':sum(r['model_calls'] for r in records)/len(records),
             'mean_reported_tokens':sum(r['reported_tokens'] for r in records)/len(records),'no_production_database_access':True}
    args.output.write_text(json.dumps({'scope':__doc__,'identity':broker.hashes,'selection':selection,'summary':summary,'records':records},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--adapter',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--offset',type=int,default=0)
    p.add_argument('--source',type=Path,default=ROOT/'data/test_episodes.jsonl');p.add_argument('--count',type=int,default=80);a=p.parse_args()
    asyncio.run(run(a))


if __name__=='__main__':main()
