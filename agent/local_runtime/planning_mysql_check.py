"""Opt-in integration acceptance against a separate, disposable MySQL database.

Uses production table definitions and the real service, confirmation coordinator and SQL.
Never sends data to a model. Never writes to the source/demo database.
"""
import argparse,copy,json,re,secrets,tempfile,threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pymysql
from dotenv import dotenv_values
from agent.app.domain.user.models import UserContext
from agent.app.planning.backend import RuntimeBackend
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.confirmation import ConfirmationCoordinator
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.planner import ScriptedPlanner
from agent.app.planning.schema import Goal
from agent.app.planning.sandbox import FixtureIndex
from agent.app.capabilities.retrieval.corpus_tools import CorpusTools,build_snapshot
from agent.app.services.leave_service import LeaveApplicationService

def check(env_file,database):
 if not re.fullmatch(r'trainpilot_planning_eval_\d{8}',database):raise ValueError('isolated_eval_database_name_required')
 env=dotenv_values(env_file);source=env['MYSQL_DATABASE']
 if not re.fullmatch(r'[A-Za-z0-9_]+',source) or source==database:raise ValueError('separate_source_database_required')
 options={'host':env.get('MYSQL_HOST','127.0.0.1'),'port':int(env.get('MYSQL_PORT',3306)),
  'user':env['MYSQL_USER'],'password':env['MYSQL_PASSWORD'],'database':database,'charset':'utf8mb4',
  'cursorclass':pymysql.cursors.DictCursor,'autocommit':True,'connect_timeout':5}
 @contextmanager
 def connection():
  conn=pymysql.connect(**options)
  try:yield conn
  finally:conn.close()
 @contextmanager
 def transaction():
  with connection() as conn:
   conn.begin()
   try:yield conn;conn.commit()
   except BaseException:conn.rollback();raise
 def query(sql,args=()):
  with connection() as conn:
   with conn.cursor() as cursor:cursor.execute(sql,args);return cursor.fetchall()
 def own_count(actor,table):
  if table=='leave_applications':sql='SELECT COUNT(*) AS n FROM leave_applications WHERE employee_id=%s'
  else:sql='SELECT COUNT(*) AS n FROM approval_audit WHERE application_id IN (SELECT id FROM leave_applications WHERE employee_id=%s)'
  return query(sql,(actor.user_id,))[0]['n']
 with connection() as conn:
  with conn.cursor() as cursor:
   for name in ('users','leave_applications','approval_audit','idempotency_keys'):
    cursor.execute(f'CREATE TABLE IF NOT EXISTS `{database}`.`{name}` LIKE `{source}`.`{name}`')
 version=query('SELECT VERSION() AS version')[0]['version'];prefix='m2_'+secrets.token_hex(5)
 manager=UserContext(user_id=prefix+'_manager',name='虚构主管',role='manager',department='隔离验证')
 def actor(suffix):
  user=UserContext(user_id=prefix+'_'+suffix,name='虚构验证员工',role='employee',manager_id=manager.user_id,department='隔离验证')
  with transaction() as conn:
   with conn.cursor() as cursor:cursor.execute('INSERT INTO users(username,password,name,role,department,manager_id) VALUES(%s,%s,%s,%s,%s,%s)',(user.user_id,'no-login-for-eval',user.name,user.role,user.department,user.manager_id))
  return user
 with transaction() as conn:
  with conn.cursor() as cursor:cursor.execute('INSERT INTO users(username,password,name,role,department) VALUES(%s,%s,%s,%s,%s)',(manager.user_id,'no-login-for-eval',manager.name,manager.role,manager.department))
 service=LeaveApplicationService(connect=connection,transact=transaction)
 goal=Goal.model_validate(json.loads(Path('agent/planning_examples/leave_preparation.json').read_text(encoding='utf-8')))
 plans=json.loads(Path('agent/planning_examples/plans/leave_control.json').read_text(encoding='utf-8'));passed=[]
 with tempfile.TemporaryDirectory() as folder:
  root=Path(folder);build_snapshot(Path('agent/app/planning/fixtures'),root/'snapshot');index=FixtureIndex(CorpusTools(root/'snapshot'))
  def make(user,proposals=None):
   backend=RuntimeBackend(index_factory=lambda *a,**k:index,service=service,connect=connection)
   engine=PlanningEngine(ScriptedPlanner(copy.deepcopy(proposals or plans)),backend,FileCheckpoints(root/'runs'),backend_label='isolated_mysql',enable_submission=True)
   state=engine.create(goal.model_copy(deep=True),user);state=engine.advance(state.run_id,user)
   assert state.submission.phase=='prepared',state.feedback
   return engine,state
  def confirm(engine,state,user):return ConfirmationCoordinator(engine).confirm(state.run_id,user,token=state.submission.token,expected_revision=state.submission.draft_revision)
  a=actor('basic');engine,state=make(a)
  assert own_count(a,'leave_applications')==0
  other=actor('foreign')
  try:confirm(engine,state,other)
  except PermissionError:pass
  else:raise AssertionError('foreign confirmation wrote data')
  assert own_count(a,'leave_applications')==0;passed.append('owner_bound_before_write')
  final=confirm(engine,state,a);assert final.submission.phase=='verified'
  again=confirm(engine,final,a);assert again.submission.receipt==final.submission.receipt
  assert own_count(a,'leave_applications')==1 and own_count(a,'approval_audit')==1;passed.append('confirmed_idempotent_sql_terminal')
  with transaction() as conn:
   with conn.cursor() as cursor:cursor.execute('UPDATE idempotency_keys SET expires_at=DATE_SUB(NOW(),INTERVAL 1 HOUR) WHERE idempotency_key=%s',(final.submission.action_id,))
  assert confirm(engine,final,a).submission.phase=='verified';assert own_count(a,'leave_applications')==1;passed.append('expired_cache_recovered_from_application')
  app_id=final.submission.receipt['data']['application']['app_id']
  assert service.approve(other,app_id,'通过','隔离验证',idempotency_key=prefix+'_forbidden').code=='FORBIDDEN'
  approved=service.approve(manager,app_id,'通过','隔离验证',idempotency_key=prefix+'_approved');assert approved.ok
  assert query('SELECT status FROM leave_applications WHERE id=%s',(app_id,))[0]['status']=='approved';passed.append('original_permission_and_state_machine')
  b=actor('edit');remainder=copy.deepcopy(plans[0]);remainder['steps']=[s for s in remainder['steps'] if s['tool']=='prepare_leave_draft']
  engine,state=make(b,[plans[0],remainder]);engine.update_inputs(state.run_id,b,{'reason':'修改后的虚构原因'},expected_revision=0)
  try:confirm(engine,state,b)
  except ValueError as exc:assert str(exc)=='STALE_CONFIRMATION'
  else:raise AssertionError('stale confirmation accepted')
  new=engine.advance(state.run_id,b);assert new.counters.tool_calls==6
  assert confirm(engine,new,b).submission.fields['reason']=='修改后的虚构原因';assert own_count(b,'leave_applications')==1;passed.append('edit_reuses_evidence_and_requires_new_confirmation')
  c=actor('crash');engine,state=make(c);original=engine.backend.submit_confirmed
  class Crash(BaseException):pass
  def crash(*a,**k):result=original(*a,**k);assert result.ok;raise Crash()
  engine.backend.submit_confirmed=crash
  try:confirm(engine,state,c)
  except Crash:pass
  def no_write(*a,**k):raise AssertionError('SQL receipt recovery attempted a second write')
  engine.backend.submit_confirmed=no_write
  assert confirm(engine,state,c).submission.phase=='verified';assert own_count(c,'leave_applications')==1 and own_count(c,'approval_audit')==1;passed.append('committed_crash_readback_without_retry')
  d=actor('parallel');e1,s1=make(d);e2,s2=make(d);barrier=threading.Barrier(2)
  def simultaneous(pair):
   e,s=pair;barrier.wait();return confirm(e,s,d)
  with ThreadPoolExecutor(max_workers=2) as pool:out=list(pool.map(simultaneous,[(e1,s1),(e2,s2)]))
  assert sum(s.submission.phase=='verified' for s in out)==1,[s.feedback for s in out]
  assert own_count(d,'leave_applications')==1 and own_count(d,'approval_audit')==1;passed.append('concurrent_plans_same_dates_one_database_write')
  e=actor('cancel');engine,state=make(e);ConfirmationCoordinator(engine).cancel(state.run_id,e)
  try:confirm(engine,state,e)
  except ValueError:pass
  else:raise AssertionError('cancelled confirmation accepted')
  assert own_count(e,'leave_applications')==0;passed.append('cancelled_draft_cannot_write')
 return {'database':database,'mysql_version':version,'checks_passed':passed,'passed':len(passed),'total':8,
  'source_database_written':False,'model_called':False,'fixtures_only':True,'concurrent_submission_lock':'employee user row FOR UPDATE'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--env',type=Path,required=True);p.add_argument('--database',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 result=check(a.env,a.database);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
