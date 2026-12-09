"""Actual local student -> public fixture tools -> confirmed isolated MySQL terminal state."""
import argparse,hashlib,json,re,secrets,tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
import pymysql
from dotenv import dotenv_values,load_dotenv

def check(env_file,database,*,edit=False):
 env=dotenv_values(env_file);source=env['MYSQL_DATABASE']
 if not re.fullmatch(r'trainpilot_planning_eval_\d{8}',database) or source==database:raise ValueError('separate_isolated_database_required')
 if urlsplit(env['OPENAI_API_BASE']).hostname not in {'127.0.0.1','localhost','::1'}:raise ValueError('local_student_required')
 options=dict(host=env.get('MYSQL_HOST','127.0.0.1'),port=int(env.get('MYSQL_PORT',3306)),user=env['MYSQL_USER'],
  password=env['MYSQL_PASSWORD'],database=database,charset='utf8mb4',cursorclass=pymysql.cursors.DictCursor,autocommit=True)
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
   with conn.cursor() as c:c.execute(sql,args);return c.fetchall()
 def fingerprint():
  with pymysql.connect(**{**options,'database':source}) as conn:
   rows={}
   with conn.cursor() as c:
    for table in ('leave_applications','approval_audit','idempotency_keys'):c.execute(f'SELECT * FROM {table} ORDER BY 1');rows[table]=c.fetchall()
  return hashlib.sha256(json.dumps(rows,sort_keys=True,default=str).encode()).hexdigest()
 before=fingerprint();load_dotenv(env_file,override=True)
 from agent.app.core.config import get_settings
 get_settings.cache_clear()
 from agent.app.workflows.chat_nodes.planning import make_conversation
 from agent.app.domain.user.models import UserContext
 from agent.app.planning.checkpoint import FileCheckpoints
 from agent.app.planning.sandbox import PublicFixtureBackend,FixtureIndex
 from agent.app.capabilities.retrieval.corpus_tools import CorpusTools,build_snapshot
 from agent.app.services.leave_service import LeaveApplicationService
 prefix='m2_model_'+secrets.token_hex(5);manager=prefix+'_manager';employee=prefix+'_employee'
 with transaction() as conn:
  with conn.cursor() as c:
   for username,role,supervisor in [(manager,'manager',None),(employee,'employee',manager)]:
    c.execute('INSERT INTO users(username,password,name,role,department,manager_id) VALUES(%s,%s,%s,%s,%s,%s)',
     (username,'no-login-for-eval','虚构模型验证人员',role,'隔离验证',supervisor))
 actor=UserContext(user_id=employee,name='虚构模型验证员工',role='employee',manager_id=manager,department='隔离验证')
 with tempfile.TemporaryDirectory() as folder:
  root=Path(folder);build_snapshot(Path('agent/app/planning/fixtures'),root/'snapshot');index=FixtureIndex(CorpusTools(root/'snapshot'))
  service=make_conversation();service.engine.backend=PublicFixtureBackend(index_factory=lambda *a,**k:index,
   service=LeaveApplicationService(connect=connection,transact=transaction),connect=connection)
  service.engine.backend_label='isolated_mysql_actual_student';service.engine.store=FileCheckpoints(root/'checkpoints')
  initial=service.turn('请查年假制度和我自己的申请，检查2030-03-04到2030-03-05是否冲突，再准备年假草稿，原因是隔离环境虚构事务，等我确认。',actor,today='2026-12-09')
  first=initial['planning_summary'];assert first['status']=='awaiting_confirmation',first['status'];run=initial['planning_run_id']
  updated=first
  if edit:
   updated=service.turn('原因改为隔离环境更新后的事务，其他不变。',actor,run,today='2026-12-09')['planning_summary']
   assert updated['status']=='awaiting_confirmation' and first['confirmation']!=updated['confirmation'],('edit_did_not_prepare',updated['status'],updated['counters'])
  invalid=first['confirmation'] if edit else {**first['confirmation'],'token':'0'*48}
  service.turn('确认',actor,run,confirmation=invalid)
  assert not query('SELECT id FROM leave_applications WHERE employee_id=%s',(employee,))
  done=service.turn('确认当前版本',actor,run,confirmation=updated['confirmation'])['planning_summary'];assert done['submission_verified']
  again=service.turn('重复确认',actor,run,confirmation=updated['confirmation'])['planning_summary'];assert again['database_terminal']==done['database_terminal']
  rows=query('SELECT * FROM leave_applications WHERE employee_id=%s',(employee,));assert len(rows)==1
  row=rows[0];assert row['status']=='pending' and row['approval_step']=='manager' and row['reason']==('隔离环境更新后的事务' if edit else '隔离环境虚构事务')
  assert str(row['start_date'])=='2030-03-04' and str(row['end_date'])=='2030-03-05' and row['leave_type']=='年假'
  audit=query('SELECT id FROM approval_audit WHERE application_id=%s',(row['id'],));assert len(audit)==1
  counters=done['counters'];identity=done['planner']
 after=fingerprint();assert before==after,'Source demo database changed'
 return {'passed':True,'model_called':True,'database':'isolated_mysql','public_fixture_only':True,'source_demo_tables_unchanged':True,
  'draft_modified_new_confirmation':edit,'invalid_confirmation_rejected_without_write':True,'repeat_confirmation_one_row_one_audit':True,
  'terminal_state':'pending/manager','exact_dates_type_reason_verified':True,'model_calls':counters['model_calls'],
  'tool_calls':counters['tool_calls'],'reported_tokens':counters['reported_tokens'],'student_roles':identity}

def main():
 p=argparse.ArgumentParser();p.add_argument('--env',type=Path,required=True);p.add_argument('--database',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--edit',action='store_true');a=p.parse_args()
 result=check(a.env,a.database,edit=a.edit);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print('ACTUAL_STUDENT_MYSQL_END_TO_END_PASSED')
if __name__=='__main__':main()
