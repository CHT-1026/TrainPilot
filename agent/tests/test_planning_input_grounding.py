"""User text, not model guesses, is authoritative for business fields and continuation."""
import copy,json,tempfile,unittest
from pathlib import Path
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.input_grounding import ground_leave_inputs
from agent.app.planning.planner import ScriptedPlanner
from agent.app.planning.sandbox import sandbox_backend
from agent.tests.test_natural_planning import Interpreter

class UserGroundingTests(unittest.TestCase):
 def test_type_label_is_not_negation_and_longest_leave_type_wins(self):
  fields,_=ground_leave_inputs({'leave_type':'年假'},'假别年假；原因办理个人事务。')
  self.assertEqual(fields['leave_type'],'年假')
  fields,_=ground_leave_inputs({'leave_type':'产假'},'我要请陪产假，因为照顾家人。')
  self.assertEqual(fields['leave_type'],'陪产假')
  fields,_=ground_leave_inputs({'leave_type':'年假'},'不要年假，我请病假，因为复查。')
  self.assertEqual(fields['leave_type'],'病假')
 def test_unprovided_today_and_generic_reason_are_rejected(self):
  fields,audit=ground_leave_inputs({'leave_type':'年假','start_date':'2026-12-09','end_date':'','reason':'准备请假'},'帮我准备年假草稿，日期和原因我稍后补充。',today='2026-12-09')
  self.assertEqual(fields,{'leave_type':'年假','start_date':'','end_date':'','reason':''})
  self.assertEqual(audit['rejected_unbound_model_fields'],['reason','start_date'])
 def test_explicit_dates_and_reason_override_stale_model_values(self):
  fields,_=ground_leave_inputs({'start_date':'2026-12-09','reason':'个人事务'},'开始2040-04-02，结束2040-04-03，原因是办理家庭事务，还是年假。',today='2026-12-09')
  self.assertEqual(fields,{'leave_type':'年假','start_date':'2040-04-02','end_date':'2040-04-03','reason':'办理家庭事务'})
 def test_short_end_date_inherits_explicit_start_year(self):
  fields,_=ground_leave_inputs({},'2040年4月2日到4月3日请年假，原因是办理家庭事务。',today='2026-12-09')
  self.assertEqual(fields['start_date'],'2040-04-02');self.assertEqual(fields['end_date'],'2040-04-03')
 def test_invalid_explicit_edit_clears_old_date_instead_of_reusing_stale_draft(self):
  fields,_=ground_leave_inputs({},'结束日期改为2040-02-31，其他不变。',previous={'leave_type':'年假','start_date':'2040-02-20','end_date':'2040-02-21','reason':'个人事务'})
  self.assertEqual(fields['end_date'],'');self.assertEqual(fields['start_date'],'2040-02-20')
 def test_relative_dates_are_computed_only_from_explicit_user_words(self):
  fields,_=ground_leave_inputs({'start_date':'2026-12-09','end_date':'2026-12-09'},'下周一到下周二请年假，因为办理家庭事务。',today='2026-12-09')
  self.assertEqual(fields['start_date'],'2026-12-14');self.assertEqual(fields['end_date'],'2026-12-15')
 def test_field_completion_preserves_run_and_skips_semantic_reclassification(self):
  goal={'kind':'leave_preparation','objective':'准备年假草稿','evidence_requirements':[['年假']],
   'inputs':{'leave_type':'年假','start_date':'2026-12-09','end_date':'','reason':'准备请假'}}
  actor=UserContext(user_id='grounding_employee',name='虚构员工',role='employee')
  plan=json.loads(Path('agent/planning_examples/plans/leave_control.json').read_text(encoding='utf-8'))[0]
  with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
   engine=PlanningEngine(ScriptedPlanner([copy.deepcopy(plan)]),backend,FileCheckpoints(Path(root)/'runs'),backend_label='grounding_sql',enable_submission=True)
   service=PlanningConversation(engine,interpreter=Interpreter([{'action':'start','goal':goal}]))
   first=service.turn('帮我准备年假草稿，日期和原因我稍后补充。',actor,today='2026-12-09')
   self.assertEqual(first['planning_summary']['status'],'waiting_input');self.assertEqual(first['planning_summary']['goal']['inputs']['start_date'],'')
   second=service.turn('开始2030-03-04，结束2030-03-05，原因是办理家庭事务，还是年假。',actor,first['planning_run_id'],today='2026-12-09')
   self.assertEqual(second['planning_run_id'],first['planning_run_id']);self.assertEqual(second['planning_summary']['status'],'awaiting_confirmation')
   self.assertEqual(second['planning_summary']['draft']['reason'],'办理家庭事务');self.assertEqual(db.audit(),[])
