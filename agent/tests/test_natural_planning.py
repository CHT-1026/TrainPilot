"""Natural-language boundaries and the authenticated graph's planning branch."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import AsyncMock

from langgraph.checkpoint.memory import MemorySaver

from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.natural import GoalDecision
from agent.app.planning.planner import ScriptedPlanner
from agent.app.planning.sandbox import sandbox_backend
from agent.app.planning.schema import Goal
from agent.app.workflows.chat_agent import build_chat_graph
from agent.app.workflows.chat_nodes.planning import create_planning_nodes


class Interpreter:
    def __init__(self, decisions): self.decisions = iter(decisions)
    def interpret(self, *args, **kwargs): return GoalDecision.model_validate(next(self.decisions)), 9


class NaturalPlanningTests(unittest.IsolatedAsyncioTestCase):
    def test_goal_validation_feedback_allows_one_bounded_model_repair(self):
        from agent.app.planning.natural import NaturalGoalInterpreter
        from agent.app.planning.planner import PlannerReply
        class Client:
            def __init__(self):self.contexts=[]
            def request_json(self, system, context, **kwargs):
                self.contexts.append(context)
                if len(self.contexts)==1:return PlannerReply({"action":"start","goal":None},3)
                return PlannerReply({"action":"start","goal":{"kind":"evidence_lookup","objective":"查年假","evidence_requirements":[["年假"]]}},5)
        client=Client();interpreter=NaturalGoalInterpreter(client,max_attempts=2)
        decision,used=interpreter.interpret("查年假")
        self.assertEqual(used,8);self.assertEqual(decision.action,"start")
        self.assertEqual(len(client.contexts),2)
        self.assertEqual(client.contexts[1]["feedback"]["code"],"INVALID_GOAL_CONTRACT")
        self.assertEqual([r["accepted"] for r in interpreter.last_trace],[False,True])

    def test_goal_contract_cannot_smuggle_runtime_state_or_identity(self):
        for decision in ({"action": "continue", "changes": {"reason": "x"}},
                         {"action": "update", "changes": {"user_id": "other"}},
                         {"action": "start", "goal": {"kind": "completed"}},
                         {"action": "cancel", "completed": True}):
            with self.assertRaises(ValueError): GoalDecision.model_validate(decision)

    def test_natural_goal_is_executed_then_preserved_across_turns(self):
        actor = UserContext(user_id="eval_employee", name="员工", role="employee")
        goal = Goal(kind="evidence_lookup", objective="查年假制度", evidence_requirements=[["年假"]])
        plan = {"steps": [
            {"id": "s", "tool": "search", "arguments": {"query": "年假"}},
            {"id": "r", "tool": "read", "arguments": {"doc_id": {"$ref": "s.hits.0.doc_id"}}, "depends_on": ["s"]}]}
        with tempfile.TemporaryDirectory() as root, sandbox_backend(root, actor) as (backend, db):
            engine = PlanningEngine(ScriptedPlanner([plan]), backend, FileCheckpoints(Path(root)/"runs"), backend_label="sandbox")
            service = PlanningConversation(engine, interpreter=Interpreter([
                {"action": "start", "goal": goal.model_dump()}, {"action": "continue"}, {"action": "cancel"}]))
            before = db.rows(); first = service.turn("查年假制度", actor)
            self.assertEqual(first["planning_summary"]["status"], "completed")
            second = service.turn("继续", actor, first["planning_run_id"])
            self.assertEqual(second["planning_summary"]["counters"]["tool_calls"], 2)
            self.assertEqual(second["planning_run_id"], first["planning_run_id"])
            third = service.turn("取消", actor, first["planning_run_id"])
            self.assertEqual(third["planning_run_id"], "")
            self.assertEqual(before, db.rows())

    def test_literal_type_repair_after_update_clears_stale_missing_field_state(self):
        import json
        actor=UserContext(user_id="eval_employee",name="员工",role="employee")
        original=Goal(kind="leave_preparation",objective="准备年假草稿",evidence_requirements=[["本人申请"]])
        plan=json.loads((Path(__file__).resolve().parents[1]/"planning_examples/plans/leave_control.json").read_text(encoding="utf-8"))[0]
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            engine=PlanningEngine(ScriptedPlanner([plan]),backend,FileCheckpoints(Path(root)/"runs"),backend_label="sandbox")
            interpreter=Interpreter([{"action":"start","goal":original.model_dump()},
                {"action":"update","changes":{"leave_type":"","start_date":"2030-03-04","end_date":"2030-03-05","reason":"办理家庭事务"}}])
            service=PlanningConversation(engine,interpreter=interpreter)
            first=service.turn("准备年假草稿，日期和原因稍后提供",actor)
            self.assertEqual(first["planning_summary"]["status"],"waiting_input")
            second=service.turn("开始2030-03-04结束2030-03-05，原因办理家庭事务，还是年假",actor,first["planning_run_id"])
            self.assertEqual(second["planning_summary"]["status"],"completed")
            self.assertEqual(second["planning_summary"]["draft"]["leave_type"],"年假")
            self.assertEqual(db.audit(),[])

    async def test_graph_planning_skips_intent_recognizer_and_llm_rewrite(self):
        class NoCalls:
            async def ainvoke(self, *a, **k): raise AssertionError("unexpected non-planning model call")
        class Service:
            def turn(self, message, actor, run_id):
                return {"task_result": "已执行两个工具。", "planning_run_id": "a"*32,
                        "planning_summary": {"status": "completed"}, "grounded": True, "citations": []}
        with patch("agent.app.workflows.chat_nodes.planning.make_conversation", return_value=Service()):
            graph = build_chat_graph(NoCalls(), MemorySaver())
            state = await graph.ainvoke({"planning_mode": True, "user_message": "查制度", "messages": [],
                "user": UserContext(user_id="eval_employee", name="员工", role="employee").model_dump()},
                {"configurable": {"thread_id": "planning_test"}})
        self.assertEqual(state["response"], "已执行两个工具。")
        self.assertEqual(state["current_task"], "plan_task")
        self.assertEqual(state["planning_summary"]["status"], "completed")

    def test_private_endpoint_is_checked_before_natural_interpretation(self):
        from agent.app.planning.backend import RuntimeBackend
        from agent.app.planning.compact import CompactPlanner
        class NoInterpretation:
            def interpret(self, *a, **k): raise AssertionError("private data must not reach model")
        with tempfile.TemporaryDirectory() as root:
            engine = PlanningEngine(CompactPlanner("https://example.invalid/v1", "reference", "unused"),
                                    RuntimeBackend(), FileCheckpoints(root))
            service = PlanningConversation(engine, interpreter=NoInterpretation())
            with self.assertRaises(PermissionError):
                service.turn("私人业务目标", UserContext(user_id="eval", name="员工", role="employee"))

    def test_natural_attempt_limit_survives_failed_interpretations(self):
        from agent.app.planning.schema import Budget
        actor = UserContext(user_id="eval_employee", name="员工", role="employee")
        with tempfile.TemporaryDirectory() as root, sandbox_backend(root, actor) as (backend, db):
            engine = PlanningEngine(ScriptedPlanner([]), backend, FileCheckpoints(Path(root)/"runs"), backend_label="sandbox")
            goal=Goal(kind="leave_preparation", objective="准备年假", evidence_requirements=[["年假"]])
            state=engine.create(goal,actor,Budget(max_goal_calls=1))
            class Failing:
                calls=0
                def interpret(self,*a,**k): self.calls+=1; raise ValueError("bad_json")
            interpreter=Failing();service=PlanningConversation(engine,interpreter=interpreter)
            with self.assertRaises(ValueError): service.turn("补充",actor,state.run_id)
            with self.assertRaisesRegex(ValueError,"NATURAL_GOAL_BUDGET"):
                service.turn("补充",actor,state.run_id)
            self.assertEqual(interpreter.calls,1)

    async def test_new_chat_turn_gets_mode_from_request_and_clears_previous_summary(self):
        from agent.app.routes.chat import build_chat_initial_state
        class Graph:
            async def aget_state(self, config):
                class Snapshot:
                    values={"planning_run_id":"a"*32,"planning_summary":{"status":"completed"},"planning_mode":True}
                return Snapshot()
        actor=UserContext(user_id="eval",name="员工",role="employee")
        with patch("agent.app.workflows.fact_memory.list_facts",return_value=[]):
            state,_=await build_chat_initial_state(Graph(),"thread","继续",actor,planning_mode=True)
            self.assertTrue(state["planning_mode"])
            self.assertEqual(state["planning_run_id"],"a"*32)
            self.assertEqual(state["planning_summary"],{})
            state,_=await build_chat_initial_state(Graph(),"thread","普通聊天",actor)
            self.assertFalse(state["planning_mode"])

    def test_http_and_sse_return_same_planning_receipt(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from agent.app.routes import chat
        from agent.app.routes.auth import get_user_context
        from agent.tests.test_chat_features import MemoryRedis, USER, sse_events
        import json
        class Graph:
            async def aget_state(self, config): return None
            async def ainvoke(self, initial, config):
                assert initial["planning_mode"] is True
                return {**initial,"response":"规划完成","planning_summary":{"status":"completed","steps":[]}}
            async def astream(self, initial, config, **kwargs):
                yield ("values", await self.ainvoke(initial,config))
        app=FastAPI();app.include_router(chat.router)
        app.dependency_overrides[get_user_context]=lambda:USER
        with TestClient(app) as client, patch.object(chat,"get_redis_client",return_value=MemoryRedis()), \
             patch.object(chat,"get_chat_graph",new=AsyncMock(return_value=Graph())), \
             patch.object(chat,"check_rate_limit",return_value=(True,59,0)), \
             patch("agent.app.workflows.fact_memory.list_facts",return_value=[]):
            first=client.post("/api/chat",json={"user_message":"查制度","planning_mode":True})
            self.assertEqual(first.status_code,200)
            receipt=first.json()["data"]["planning"]
            second=client.post("/api/chat/stream",json={"user_message":"查制度","planning_mode":True})
            complete=next(data for kind,data in sse_events(second.text) if kind=="complete")
            self.assertEqual(receipt,complete["planning"])

