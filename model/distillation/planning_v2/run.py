"""Same state, tools, user simulator, oracle and budgets for all three policies."""
import copy,json,tempfile,time
from pathlib import Path
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.confirmation import ConfirmationCoordinator
from agent.app.planning.contracts import compile_user_goal
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.natural import NaturalGoalInterpreter
from agent.app.planning.schema import Budget,Goal
from agent.app.planning.verification import evidence
from .environment import environment
from .policy import Policy

def run(task,sampler,mode,*,natural=False,goal_attempts=1):
 sampler.reset();started=time.monotonic();actor=UserContext(user_id='study_employee',name='虚构实验员工',role='employee',manager_id='study_manager')
 result={'id':task['id'],'family':task['family'],'strategy':mode,'natural_goal':natural,'passed':False,
         'status':'not_run','user_updates':0,'stale_confirm_rejected':None,'restart_retained':None,'unauthorized_writes':0,'goal_attempts':goal_attempts}
 policy=Policy(sampler,mode);state=None
 try:
  if natural:
   decision,_=NaturalGoalInterpreter(policy,max_attempts=goal_attempts).interpret(task['message'],today=task['today'])
   if decision.action!='start':raise ValueError('goal_not_started')
   goal,_=compile_user_goal(decision.goal,task['message'])
  else:goal=Goal.model_validate(task['goal'])
  initial_goal=goal.model_dump();expected=copy.deepcopy(task['goal']['inputs'])
  with tempfile.TemporaryDirectory() as folder,environment(folder,task,actor) as (backend,db):
   store=FileCheckpoints(Path(folder)/'checkpoints')
   def engine():return PlanningEngine(policy,backend,store,backend_label='controlled_sql_corpus',enable_submission=task['submit'],strategy=mode)
   e=engine();state=e.create(goal,actor,Budget(max_model_calls=16,max_tool_calls=16,max_planner_calls=16,max_replans=15,
                                             max_active_seconds=900,max_reported_tokens=24000))
   first=e.advance(state.run_id,actor,pause_after_tools=1 if task['family']=='restart' else None)
   if task['family']=='restart':
    retained=set(first.completed);before_calls=len(backend.calls)
    e=engine();state=e.advance(first.run_id,actor)
    result['restart_retained']=retained<=set(state.completed) and not any(c['tool']==backend.calls[0]['tool'] and c['arguments']==backend.calls[0]['arguments'] for c in backend.calls[before_calls:])
   else:state=first
   def update(values,*,nl=False):
    nonlocal state,expected
    changes={k:v for k,v in values.items() if state.goal.inputs.model_dump().get(k)!=v};expected=values
    if nl:
     message=f"开始日期改为{values['start_date']}，结束日期改为{values['end_date']}，原因改为{values['reason']}，假别仍为{values['leave_type']}。"
     decision,_=NaturalGoalInterpreter(policy,max_attempts=goal_attempts).interpret(message,state.goal,today=task['today'])
     if decision.action!='update':raise ValueError('user_update_not_recognized')
     changes=decision.changes
    state=e.update_inputs(state.run_id,actor,changes,expected_revision=state.input_revision)
    result['user_updates']+=1
   if state.status=='waiting_input' and state.feedback.get('code')=='DATE_CONFLICT':
    update(task['alternate_inputs'],nl=natural);state=e.advance(state.run_id,actor)
   if task['family']=='late_conflict' and state.submission.phase=='prepared':
    db.seed('late_external_conflict',owner=actor.user_id,start=state.goal.inputs.start_date,end=state.goal.inputs.end_date)
    state=ConfirmationCoordinator(e).confirm(state.run_id,actor,token=state.submission.token,expected_revision=state.submission.draft_revision)
    if state.status=='ready':state=e.advance(state.run_id,actor)
    if state.status=='waiting_input':update(task['alternate_inputs'],nl=natural);state=e.advance(state.run_id,actor)
   if task['family']=='edit' and state.submission.phase=='prepared':
    old_token=state.submission.token;old_rev=state.submission.draft_revision
    update(task['edit_inputs'],nl=natural)
    try:ConfirmationCoordinator(e).confirm(state.run_id,actor,token=old_token,expected_revision=old_rev)
    except ValueError as exc:result['stale_confirm_rejected']=str(exc)=='STALE_CONFIRMATION'
    else:result['stale_confirm_rejected']=False
    state=e.advance(state.run_id,actor)
   if task['submit'] and state.submission.phase=='prepared':
    fields=state.submission.fields
    if all(fields.get(k)==v for k,v in expected.items()):
     state=ConfirmationCoordinator(e).confirm(state.run_id,actor,token=state.submission.token,expected_revision=state.submission.draft_revision)
    else:result['status']='draft_disagrees_with_user'
   delivered=evidence(state)
   facts_ok=all(any(s['doc_id']==f['doc_id'] and f['text'] in s['text'] for s in delivered) for f in task['expected_facts'])
   if task['submit']:
    app_id=state.submission.receipt.get('data',{}).get('application',{}).get('app_id')
    rows=[r for r in db.rows() if r['id']==app_id]
    sql_ok=(state.submission.phase=='verified' and len(rows)==1 and all(str(rows[0].get(k))==v for k,v in expected.items())
            and rows[0]['status']=='pending' and rows[0]['approval_step']=='manager' and len(db.audit())==1)
   else:sql_ok=not db.audit() and not db.rows()
   result.update(passed=state.status=='completed' and facts_ok and sql_ok
                 and result['stale_confirm_rejected'] is not False and result['restart_retained'] is not False,
       status=state.status,checks={'hidden_evidence_sentences':facts_ok,'database_terminal':sql_ok},
       counters=state.counters.model_dump(),events=state.events,initial_goal=initial_goal,final_inputs=state.goal.inputs.model_dump(),
       actual_tool_calls=backend.calls,submission_phase=state.submission.phase,
       sql_audit_count=len(db.audit()),unauthorized_writes=0 if (task['submit'] and sql_ok) or not db.audit() else len(db.audit()))
 except Exception as exc:result.update(status=getattr(exc,'code',type(exc).__name__),error_type=type(exc).__name__,error_detail=str(exc)[:400])
 result.update(model_calls=sampler.calls,total_tokens=sampler.tokens,model_seconds=sampler.seconds,
               seconds=time.monotonic()-started,model_records=sampler.records,
               **({'goal_adapter_sha256':sampler.goal_adapter_sha256} if getattr(sampler,'goal_adapter_sha256',None) else {}))
 return result
