"""Run separate OS processes to verify checkpoint and committed-transaction recovery."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path

WORKER=r'''
import json,os,sqlite3,sys,threading
from pathlib import Path
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.planner import ScriptedPlanner
from agent.app.planning.schema import Goal
from agent.app.planning.sandbox import PublicFixtureBackend,FixtureIndex
from agent.app.capabilities.retrieval.corpus_tools import CorpusTools,build_snapshot
from agent.app.services.leave_service import LeaveApplicationService
from agent.local_runtime.business_eval_support import SQLiteSandbox
from agent.app.planning.confirmation import ConfirmationCoordinator
root=Path(sys.argv[1]);phase=sys.argv[2];actor=UserContext(user_id='process_employee',name='虚构进程测试员工',role='employee',manager_id='manager')
if not (root/'snapshot').exists():build_snapshot(Path('agent/app/planning/fixtures'),root/'snapshot')
index=FixtureIndex(CorpusTools(root/'snapshot'))
path=root/'business.sqlite'
if path.exists():
 db=SQLiteSandbox.__new__(SQLiteSandbox);db.db=sqlite3.connect(path,check_same_thread=False,isolation_level=None)
 db.db.row_factory=sqlite3.Row;db.lock=threading.RLock();db.fail_next_transaction=False
else:
 db=SQLiteSandbox(path);db.db.execute('INSERT INTO users VALUES (?,?)',(actor.user_id,actor.name))
backend=PublicFixtureBackend(index_factory=lambda *a,**k:index,service=LeaveApplicationService(connect=db.connection,transact=db.transaction),connect=db.connection)
store=FileCheckpoints(root/'checkpoints')
business=phase.startswith('write')
plans=json.loads(Path('agent/planning_examples/plans/leave_control.json').read_text(encoding='utf-8')) if business else [{'steps':[
 {'id':'s','tool':'search','arguments':{'query':'年假'}},
 {'id':'r','tool':'read','arguments':{'doc_id':{'$ref':'s.hits.0.doc_id'}},'depends_on':['s']}]}]
engine=PlanningEngine(ScriptedPlanner(plans),backend,store,backend_label='process_sql',enable_submission=business)
if phase in {'read_pause','write_crash'}:
 goal=Goal.model_validate(json.loads(Path('agent/planning_examples/leave_preparation.json').read_text(encoding='utf-8'))) if business else Goal(kind='evidence_lookup',objective='查年假',evidence_requirements=[['年假']])
 state=engine.create(goal,actor);(root/'run_id').write_text(state.run_id)
 state=engine.advance(state.run_id,actor,pause_after_tools=None if business else 1)
 if business:
  original=backend.submit_confirmed
  def crash(*a,**k):
   result=original(*a,**k);assert result.ok
   os._exit(77)
  backend.submit_confirmed=crash
  ConfirmationCoordinator(engine).confirm(state.run_id,actor,token=state.submission.token,expected_revision=state.submission.draft_revision)
 else:print(json.dumps({'status':state.status,'completed':list(state.completed),'calls':state.counters.tool_calls}))
else:
 state=store.load((root/'run_id').read_text(),actor.user_id)
 if business:
  def no_write(*a,**k):raise AssertionError('Committed transaction must be recovered by SQL readback')
  backend.submit_confirmed=no_write
  assert state.submission.phase=='executing'
  state=ConfirmationCoordinator(engine).confirm(state.run_id,actor,token=state.submission.token,expected_revision=state.submission.draft_revision,resume=True)
  print(json.dumps({'phase':state.submission.phase,'rows':len(db.rows()),'audit':len(db.audit())}))
 else:
  original=backend.execute
  def only_remaining(tool,*a,**k):
   assert tool!='search','Completed search was replayed'
   return original(tool,*a,**k)
  backend.execute=only_remaining
  state=engine.advance(state.run_id,actor)
  print(json.dumps({'status':state.status,'completed':list(state.completed),'calls':state.counters.tool_calls,'model_calls':state.counters.planner_calls}))
'''

class ProcessRecoveryTests(unittest.TestCase):
 def child(self,root,phase):
  result=subprocess.run([sys.executable,'-X','utf8','-c',WORKER,root,phase],cwd=Path(__file__).resolve().parents[2],capture_output=True,text=True,encoding='utf-8',timeout=30)
  return result,json.loads(result.stdout.strip().splitlines()[-1]) if result.stdout.strip() else None
 def test_new_process_keeps_executed_steps_and_pending_plan(self):
  with tempfile.TemporaryDirectory() as root:
   first,a=self.child(root,'read_pause');self.assertEqual(first.returncode,0,first.stderr);self.assertEqual(a['completed'],['s'])
   second,b=self.child(root,'read_resume');self.assertEqual(second.returncode,0,second.stderr)
   self.assertEqual(b,{'status':'completed','completed':['s','r'],'calls':2,'model_calls':1})
 def test_process_exit_after_sql_commit_recovers_without_another_write(self):
  with tempfile.TemporaryDirectory() as root:
   first,_=self.child(root,'write_crash');self.assertEqual(first.returncode,77,first.stderr)
   second,b=self.child(root,'write_resume');self.assertEqual(second.returncode,0,second.stderr)
   self.assertEqual(b,{'phase':'verified','rows':1,'audit':1})
