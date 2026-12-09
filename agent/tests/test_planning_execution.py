"""Actual SQL writes, current-draft confirmation, selective reuse and crash recovery."""
from contextlib import ExitStack
import copy,json
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.confirmation import ConfirmationCoordinator
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.planner import ScriptedPlanner
from agent.app.planning.sandbox import sandbox_backend
from agent.app.planning.schema import Goal

ROOT=Path(__file__).resolve().parents[1]
PLAN=json.loads((ROOT/'planning_examples/plans/leave_control.json').read_text(encoding='utf-8'))[0]
GOAL=json.loads((ROOT/'planning_examples/leave_preparation.json').read_text(encoding='utf-8'))

class ExecutionTests(unittest.TestCase):
 def setUp(self):
  self.stack=ExitStack();self.addCleanup(self.stack.close)
  self.root=self.stack.enter_context(tempfile.TemporaryDirectory())
  self.actor=UserContext(user_id='eval_employee',name='虚构员工',role='employee')
  self.backend,self.db=self.stack.enter_context(sandbox_backend(self.root,self.actor))
  self.store=FileCheckpoints(Path(self.root)/'runs')
 def make(self,plans=None):
  return PlanningEngine(ScriptedPlanner(copy.deepcopy(plans or [PLAN])),self.backend,self.store,backend_label='sql_fixture',enable_submission=True)
 def ready(self,engine):
  state=engine.create(Goal.model_validate(GOAL),self.actor)
  return engine.advance(state.run_id,self.actor)
 def confirm(self,engine,state):
  return ConfirmationCoordinator(engine).confirm(state.run_id,self.actor,token=state.submission.token,expected_revision=state.submission.draft_revision)
 def test_confirm_creates_one_real_row_and_repeat_returns_same_receipt(self):
  engine=self.make();state=self.ready(engine);before=len(self.db.rows())
  self.assertEqual(state.submission.phase,'prepared');self.assertEqual(len(self.db.audit()),0)
  confirmed=self.confirm(engine,state);self.assertEqual(confirmed.submission.phase,'verified')
  self.assertEqual(len(self.db.rows()),before+1);self.assertEqual(len(self.db.audit()),1)
  again=self.confirm(engine,confirmed)
  self.assertEqual(again.submission.receipt,confirmed.submission.receipt)
  self.assertEqual(len(self.db.rows()),before+1)
 def test_modified_draft_reuses_sources_and_invalidates_old_confirmation(self):
  remainder=copy.deepcopy(PLAN);remainder['steps']=[s for s in remainder['steps'] if s['tool']=='prepare_leave_draft']
  engine=self.make([PLAN,remainder]);first=self.ready(engine)
  updated=engine.update_inputs(first.run_id,self.actor,{'reason':'修改后的个人事务'},expected_revision=0)
  self.assertEqual(len(updated.completed),4)
  with self.assertRaisesRegex(ValueError,'STALE_CONFIRMATION'):self.confirm(engine,first)
  second=engine.advance(first.run_id,self.actor)
  self.assertEqual(second.counters.tool_calls,6)
  self.assertNotEqual(first.submission.token,second.submission.token)
  self.assertEqual(second.submission.draft_revision,2)
  done=self.confirm(engine,second)
  self.assertEqual(done.submission.receipt['data']['application']['reason'],'修改后的个人事务')
 def test_committed_write_survives_crash_before_checkpoint(self):
  engine=self.make();first=self.ready(engine);original=self.backend.submit_confirmed
  class Crash(BaseException):pass
  def crash(*a,**k):original(*a,**k);raise Crash()
  with patch.object(self.backend,'submit_confirmed',side_effect=crash):
   with self.assertRaises(Crash):self.confirm(engine,first)
  stored=self.store.load(first.run_id,self.actor.user_id)
  self.assertEqual(stored.submission.phase,'executing')
  with patch.object(self.backend,'submit_confirmed',side_effect=AssertionError('must recover by reading SQL')):
   restored=self.confirm(engine,stored)
  self.assertEqual(restored.submission.phase,'verified');self.assertEqual(len(self.db.audit()),1)
 def test_foreign_actor_and_forged_nonce_cannot_write(self):
  engine=self.make();state=self.ready(engine)
  foreign=UserContext(user_id='another',name='他人',role='admin')
  with self.assertRaises(PermissionError):
   ConfirmationCoordinator(engine).confirm(state.run_id,foreign,token=state.submission.token,expected_revision=1)
  with self.assertRaisesRegex(ValueError,'STALE_CONFIRMATION'):
   ConfirmationCoordinator(engine).confirm(state.run_id,self.actor,token='0'*48,expected_revision=1)
  self.assertEqual(self.db.audit(),[])
 def test_new_conflict_requires_replanning_and_new_confirmation(self):
  engine=self.make();state=self.ready(engine)
  self.db.seed('external_conflict',owner=self.actor.user_id,start=GOAL['inputs']['start_date'],end=GOAL['inputs']['end_date'])
  refreshed=self.confirm(engine,state)
  self.assertEqual(refreshed.status,'ready');self.assertEqual(refreshed.submission.phase,'none')
  self.assertTrue(any(r.step.tool=='read' for r in refreshed.completed.values()))
  self.assertFalse(any(r.step.tool=='prepare_leave_draft' for r in refreshed.completed.values()))
  self.assertEqual(self.db.audit(),[])
 def test_fabricated_step_outputs_and_completion_checks_are_rejected(self):
  bad=copy.deepcopy(PLAN);bad['steps'][0]['outputs']=['fake_done'];engine=self.make([bad])
  result=self.ready(engine)
  self.assertNotEqual(result.status,'completed');self.assertEqual(result.counters.tool_calls,0)
  self.assertEqual(self.db.audit(),[])
 def test_cancellation_invalidates_confirmation_and_cannot_resume(self):
  engine=self.make();state=self.ready(engine)
  cancelled=ConfirmationCoordinator(engine).cancel(state.run_id,self.actor)
  self.assertEqual(cancelled.status,'cancelled')
  with self.assertRaisesRegex(ValueError,'STALE_CONFIRMATION'):self.confirm(engine,state)
  self.assertEqual(engine.advance(state.run_id,self.actor).status,'cancelled');self.assertEqual(self.db.audit(),[])
 def test_cancel_after_uncertain_commit_reads_receipt_without_retrying(self):
  engine=self.make();state=self.ready(engine);original=self.backend.submit_confirmed
  class Crash(BaseException):pass
  def crash(*a,**k):original(*a,**k);raise Crash()
  with patch.object(self.backend,'submit_confirmed',side_effect=crash):
   with self.assertRaises(Crash):self.confirm(engine,state)
  with patch.object(self.backend,'submit_confirmed',side_effect=AssertionError('cancel must never write')):
   final=ConfirmationCoordinator(engine).cancel(state.run_id,self.actor)
  self.assertEqual(final.submission.phase,'verified');self.assertEqual(len(self.db.audit()),1)
 def test_explicit_continue_keeps_run_and_does_not_reinterpret_or_repeat_steps(self):
  from agent.app.planning.conversation import PlanningConversation
  engine=self.make();first=self.ready(engine)
  class NoInterpretation:
   def interpret(self,*a,**k):raise AssertionError('Continue must use the saved run, not create a new goal')
  result=PlanningConversation(engine,interpreter=NoInterpretation()).turn('继续',self.actor,first.run_id)
  self.assertEqual(result['planning_run_id'],first.run_id);self.assertEqual(result['planning_summary']['counters']['tool_calls'],5)
  self.assertEqual(result['planning_summary']['confirmation']['token'],first.submission.token);self.assertEqual(self.db.audit(),[])
 def test_repeated_identical_invalid_plan_stops_early_without_tools(self):
  bad={'steps':[{'id':'bad','tool':'submit_leave','arguments':{}}]}
  engine=PlanningEngine(ScriptedPlanner([bad]*8),self.backend,self.store,backend_label='sql_fixture',stop_repeated_invalid=3)
  state=engine.create(Goal.model_validate(GOAL),self.actor);result=engine.advance(state.run_id,self.actor)
  self.assertEqual(result.status,'blocked');self.assertEqual(result.feedback['code'],'REPEATED_INVALID_PLAN')
  self.assertEqual(result.counters.planner_calls,3);self.assertEqual(result.counters.tool_calls,0);self.assertEqual(self.db.audit(),[])
 def test_repeated_malformed_output_stops_and_never_executes_or_echoes_it(self):
  from agent.app.planning.planner import invalid_json_failure
  planner=ScriptedPlanner([PLAN])
  planner.propose=lambda *a,**kw:(_ for _ in ()).throw(invalid_json_failure('{"private_value":secret}',17))
  engine=PlanningEngine(planner,self.backend,self.store,backend_label='sql_fixture',stop_repeated_invalid=3)
  state=engine.create(Goal.model_validate(GOAL),self.actor);result=engine.advance(state.run_id,self.actor)
  self.assertEqual(result.feedback['code'],'REPEATED_INVALID_PLAN');self.assertEqual(result.counters.planner_calls,3)
  self.assertEqual(result.counters.reported_tokens,51);self.assertNotIn('private_value',json.dumps(result.events));self.assertEqual(self.db.audit(),[])
 def test_compact_observation_retains_facts_but_excludes_service_metadata(self):
  from agent.app.planning.compact import compact_context
  engine=self.make();state=self.ready(engine)
  for r in state.completed.values():
   if r.step.tool=='read':r.data['total_segments']=999
   if r.step.tool=='my_leave_applications':r.data.update(limit=10,offset=0)
  view=compact_context(state)
  read=next(r for r in view['completed'] if r['tool']=='read')
  mine=next(r for r in view['completed'] if r['tool']=='my_leave_applications')
  self.assertNotIn('total_segments',read['result']);self.assertNotIn('limit',mine['result'])
  self.assertTrue(read['result']['segments']);self.assertIn('next_offset',read['result'])
  self.assertEqual(next(r for r in state.completed.values() if r.step.tool=='read').data['total_segments'],999)
 def test_reading_only_a_real_title_is_not_body_evidence(self):
  from agent.app.planning.verification import assess,evidence
  engine=self.make();state=self.ready(engine)
  titles={h['doc_id']:h['title'] for r in state.completed.values() for h in r.data.get('hits',[])}
  for r in state.completed.values():
   if r.step.tool=='read':
    for segment in r.data['segments']:segment['text']=titles[segment['doc_id']]
  self.assertTrue(evidence(state));self.assertFalse(assess(state)['evidence_requirement_0'])
  self.assertFalse(assess(state)['distinct_documents'])
