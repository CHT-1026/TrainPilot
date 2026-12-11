"""The authenticated HTTP/SSE graph forwards version-bound confirmation to actual SQL."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,AsyncMock
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.planner import ScriptedPlanner
from agent.app.planning.sandbox import sandbox_backend
from agent.app.workflows.chat_agent import build_chat_graph
from agent.tests.test_natural_planning import Interpreter
from agent.tests.test_chat_features import MemoryRedis,USER,sse_events

class ConfirmationHTTPTests(unittest.TestCase):
 def test_http_sse_edit_stale_and_idempotent_confirmation(self):
  from agent.app.routes import chat
  from agent.app.routes.auth import get_user_context
  goal=json.loads(Path('agent/planning_examples/leave_preparation.json').read_text(encoding='utf-8'))
  plan=json.loads(Path('agent/planning_examples/plans/leave_control.json').read_text(encoding='utf-8'))[0]
  remaining=copy.deepcopy(plan);remaining['steps']=[s for s in remaining['steps'] if s['tool']=='prepare_leave_draft']
  with tempfile.TemporaryDirectory() as root,sandbox_backend(root,USER) as (backend,db):
   engine=PlanningEngine(ScriptedPlanner([plan,remaining]),backend,FileCheckpoints(Path(root)/'runs'),backend_label='http_sql',enable_submission=True)
   service=PlanningConversation(engine,interpreter=Interpreter([{'action':'start','goal':goal},{'action':'update','changes':{'reason':'修改后的个人事务'}}]))
   class NoCalls:
    async def ainvoke(self,*a,**k):raise AssertionError('Confirmation must not invoke the model')
   graph=build_chat_graph(NoCalls(),MemorySaver(),semantic_enabled=False);app=FastAPI();app.include_router(chat.router)
   app.dependency_overrides[get_user_context]=lambda:USER
   with TestClient(app) as client,patch.object(chat,'get_redis_client',return_value=MemoryRedis()),patch.object(chat,'get_chat_graph',new=AsyncMock(return_value=graph)),patch.object(chat,'check_rate_limit',return_value=(True,59,0)),patch('agent.app.workflows.fact_memory.list_facts',return_value=[]),patch('agent.app.workflows.chat_nodes.planning.make_conversation',return_value=service):
    fields=goal['inputs'];message=f"准备{fields['start_date']}至{fields['end_date']}的{fields['leave_type']}草稿，原因是{fields['reason']}。"
    first=client.post('/api/chat',json={'user_message':message,'planning_mode':True})
    self.assertEqual(first.status_code,200,first.text);one=first.json()['data'];thread=one['thread_id'];old=one['planning']['confirmation']
    self.assertEqual(db.audit(),[])
    updated=client.post('/api/chat',json={'thread_id':thread,'user_message':'原因改为修改后的个人事务','planning_mode':True})
    self.assertEqual(updated.status_code,200,updated.text);new=updated.json()['data']['planning']['confirmation'];self.assertNotEqual(old,new)
    stale=client.post('/api/chat',json={'thread_id':thread,'user_message':'确认','planning_confirmation':old})
    self.assertEqual(stale.status_code,200,stale.text);self.assertEqual(db.audit(),[])
    confirmed=client.post('/api/chat/stream',json={'thread_id':thread,'user_message':'确认提交','planning_confirmation':new})
    self.assertEqual(confirmed.status_code,200,confirmed.text)
    receipt=next(data for kind,data in sse_events(confirmed.text) if kind=='complete')['planning']
    self.assertTrue(receipt['submission_verified']);self.assertEqual(len(db.audit()),1)
    self.assertEqual(db.rows()[0]['reason'],'修改后的个人事务')
    repeated=client.post('/api/chat',json={'thread_id':thread,'user_message':'确认提交','planning_confirmation':new})
    self.assertEqual(repeated.status_code,200,repeated.text);self.assertTrue(repeated.json()['data']['planning']['submission_verified']);self.assertEqual(len(db.audit()),1)
