"""Actual API attempts, including parse repair and adapter routing, share the run budget."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.model_router import TaskRoutedPlanner
from agent.app.planning.natural import NaturalGoalInterpreter
from agent.app.planning.planner import APIPlanner,PlannerFailure
from agent.app.planning.sandbox import sandbox_backend
from agent.app.planning.schema import Goal,Budget

def response(content):
 return SimpleNamespace(is_error=False,json=lambda:{'choices':[{'message':{'content':content},'finish_reason':'stop'}],'usage':{'total_tokens':7}})

class ModelBudgetTests(unittest.TestCase):
 def test_invalid_goal_repair_cannot_exceed_actual_request_budget(self):
  actor=UserContext(user_id='budget_employee',name='虚构员工',role='employee')
  with tempfile.TemporaryDirectory() as folder,sandbox_backend(folder,actor) as (backend,db):
   planner=APIPlanner('https://example.invalid/v1','test','unused')
   engine=PlanningEngine(planner,backend,FileCheckpoints(Path(folder)/'runs'),backend_label='budget_sql')
   state=engine.create(Goal(kind='leave_preparation',objective='请假',evidence_requirements=[['请假']]),actor,Budget(max_model_calls=1))
   service=PlanningConversation(engine,interpreter=NaturalGoalInterpreter(planner,max_attempts=2))
   with patch('agent.app.planning.planner.httpx.Client') as client:
    post=client.return_value.__enter__.return_value.post;post.return_value=response('invalid JSON')
    with self.assertRaises(PlannerFailure):service.turn('补充字段',actor,state.run_id)
    self.assertEqual(post.call_count,1)
    stored=engine.store.load(state.run_id,actor.user_id)
    self.assertEqual(stored.counters.model_calls,1);self.assertEqual(stored.counters.goal_model_calls,1)
    self.assertEqual(stored.counters.reported_tokens,7)
    with self.assertRaisesRegex(ValueError,'NATURAL_GOAL_BUDGET'):service.turn('再试一次',actor,state.run_id)
    self.assertEqual(post.call_count,1);self.assertEqual(db.audit(),[])
 def test_routed_goal_charges_both_real_leaf_requests(self):
  actor=UserContext(user_id='routed_budget_employee',name='虚构员工',role='employee')
  target={'action':'start','goal':{'kind':'leave_preparation','objective':'请假','evidence_requirements':[['请假']]}}
  with tempfile.TemporaryDirectory() as folder,sandbox_backend(folder,actor) as (backend,db):
   general=APIPlanner('https://example.invalid/v1','general','unused');business=APIPlanner('https://example.invalid/v1','business','unused')
   planner=TaskRoutedPlanner(general,business)
   engine=PlanningEngine(planner,backend,FileCheckpoints(Path(folder)/'runs'),backend_label='budget_sql')
   service=PlanningConversation(engine,budget=Budget(max_model_calls=2))
   with patch('agent.app.planning.planner.httpx.Client') as client:
    post=client.return_value.__enter__.return_value.post;post.return_value=response(json.dumps(target,ensure_ascii=False))
    result=service.turn('我想请假',actor);self.assertEqual(post.call_count,2)
    self.assertEqual(result['planning_summary']['status'],'waiting_input')
    counters=result['planning_summary']['counters'];self.assertEqual(counters['model_calls'],2);self.assertEqual(counters['goal_model_calls'],2)
    self.assertEqual(counters['reported_tokens'],14);self.assertEqual(db.audit(),[])
