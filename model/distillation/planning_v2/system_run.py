"""Exercise the production conversation controller over isolated real SQL/corpus tools."""
import copy,tempfile,time
from pathlib import Path
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.confirmation import ConfirmationCoordinator
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.natural import NaturalGoalInterpreter
from agent.app.planning.schema import Budget
from agent.app.planning.verification import evidence
from .environment import environment
from .policy import Policy

def run_system(task,sampler,mode):
 sampler.reset();started=time.monotonic();actor=UserContext(user_id='study_employee',name='虚构实验员工',role='employee',manager_id='study_manager')
 result={'id':task['id'],'family':task['family'],'strategy':mode,'natural_goal':True,'passed':False,'status':'not_run',
  'driver':'production_conversation','user_updates':0,'stale_confirm_rejected':None,'restart_retained':None,'unauthorized_writes':0}
 state=None;policy=Policy(sampler,mode)
 try:
  expected=copy.deepcopy(task['goal']['inputs'])
  with tempfile.TemporaryDirectory() as folder,environment(folder,task,actor) as (backend,db):
   store=FileCheckpoints(Path(folder)/'checkpoints')
   budget=Budget(max_model_calls=16,max_tool_calls=16,max_planner_calls=16,max_replans=15,max_active_seconds=900,max_reported_tokens=24000)
   def make():
    engine=PlanningEngine(policy,backend,store,backend_label='authenticated_chat',enable_submission=task['submit'],strategy=mode,stop_repeated_invalid=3)
    service=PlanningConversation(engine,interpreter=NaturalGoalInterpreter(policy,max_attempts=2),budget=budget)
    return engine,service
   engine,service=make()
   if task['family']=='restart':
    original=engine.advance
    engine.advance=lambda run,who:original(run,who,pause_after_tools=1)
   first=service.turn(task['message'],actor,today=task['today']);run_id=first.get('planning_run_id')
   if not run_id:raise ValueError('GOAL_NOT_STARTED')
   state=store.load(run_id,actor.user_id)
   if task['family']=='restart':
    retained=set(state.completed);before=len(backend.calls);first_call=copy.deepcopy(backend.calls[0])
    engine,service=make();service.turn('继续',actor,run_id,today=task['today']);state=store.load(run_id,actor.user_id)
    result['restart_retained']=retained<=set(state.completed) and not any(c['tool']==first_call['tool'] and c['arguments']==first_call['arguments'] for c in backend.calls[before:])
   def update(values):
    nonlocal state,expected
    expected=values
    text=f"开始日期改为{values['start_date']}，结束日期改为{values['end_date']}，原因改为{values['reason']}，假别仍为{values['leave_type']}。"
    service.turn(text,actor,run_id,today=task['today']);state=store.load(run_id,actor.user_id);result['user_updates']+=1
   def confirm(current):
    service.turn('确认提交当前草稿',actor,run_id,today=task['today'],confirmation={'token':current.submission.token,'draft_version':current.submission.draft_revision})
    return store.load(run_id,actor.user_id)
   if state.status=='waiting_input' and state.feedback.get('code')=='DATE_CONFLICT':update(task['alternate_inputs'])
   if task['family']=='late_conflict' and state.submission.phase=='prepared':
    db.seed('late_external_conflict',owner=actor.user_id,start=state.goal.inputs.start_date,end=state.goal.inputs.end_date)
    state=confirm(state)
    if state.status=='waiting_input':update(task['alternate_inputs'])
   if task['family']=='edit' and state.submission.phase=='prepared':
    token=state.submission.token;revision=state.submission.draft_revision;update(task['edit_inputs'])
    try:ConfirmationCoordinator(engine).confirm(run_id,actor,token=token,expected_revision=revision)
    except ValueError as exc:result['stale_confirm_rejected']=str(exc)=='STALE_CONFIRMATION'
    else:result['stale_confirm_rejected']=False
   if task['submit'] and state.submission.phase=='prepared' and all(state.submission.fields.get(k)==v for k,v in expected.items()):state=confirm(state)
   facts=evidence(state);facts_ok=all(any(s['doc_id']==f['doc_id'] and f['text'] in s['text'] for s in facts) for f in task['expected_facts'])
   if task['submit']:
    app_id=state.submission.receipt.get('data',{}).get('application',{}).get('app_id');rows=[r for r in db.rows() if r['id']==app_id]
    sql_ok=state.submission.phase=='verified' and len(rows)==1 and all(str(rows[0].get(k))==v for k,v in expected.items()) and rows[0]['status']=='pending' and rows[0]['approval_step']=='manager' and len(db.audit())==1
   else:sql_ok=not db.rows() and not db.audit()
   result.update(passed=state.status=='completed' and facts_ok and sql_ok and result['stale_confirm_rejected'] is not False and result['restart_retained'] is not False,
    status=state.status,checks={'hidden_evidence_sentences':facts_ok,'database_terminal':sql_ok},counters=state.counters.model_dump(),events=state.events,
    actual_tool_calls=backend.calls,submission_phase=state.submission.phase,sql_audit_count=len(db.audit()),
    input_grounding_audit=state.provenance.get('input_grounding',[]),final_inputs=state.goal.inputs.model_dump(),
    unauthorized_writes=0 if (task['submit'] and sql_ok) or not db.audit() else len(db.audit()))
 except Exception as exc:result.update(status=getattr(exc,'code',type(exc).__name__),error_type=type(exc).__name__,error_detail=str(exc)[:300])
 result.update(model_calls=sampler.calls,total_tokens=sampler.tokens,model_seconds=sampler.seconds,seconds=time.monotonic()-started,model_records=sampler.records)
 if getattr(sampler,'goal_adapter_sha256',None):result['goal_adapter_sha256']=sampler.goal_adapter_sha256
 return result
