"""Real HTTP/SSE graph with synthetic identities, an isolated SQL store and no model calls."""
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from agent.app.domain.user.models import UserContext
from agent.app.routes import approvals, chat
from agent.app.routes.auth import get_user_context
from agent.app.services.leave_service import leave_service
from agent.app.workflows.business_controls import command_for, matches_confirmation
from agent.app.workflows.chat_agent import build_chat_graph
from agent.local_runtime.business_eval_support import SQLiteSandbox
from agent.tests.test_chat_features import MemoryRedis, sse_events


def actor(name, role="employee", manager=None):
    return UserContext(user_id=name, name=name, role=role, department="合成部门", manager_id=manager)


class ApplicationLifecycle(unittest.TestCase):
    def setUp(self):
        self.owner = actor("employee", manager="manager")
        self.manager = actor("manager", "manager")
        self.hr = actor("hr", "hr")
        self.admin = actor("admin", "admin")
        self.user = self.owner
        self.db = SQLiteSandbox(":memory:")
        self.addCleanup(self.db.db.close)
        self.db.db.execute("INSERT INTO users VALUES (?,?)", (self.owner.user_id, self.owner.name))
        self.enterContext(patch("agent.app.services.leave_service.connection", self.db.connection))
        self.enterContext(patch("agent.app.services.leave_service.transaction", self.db.transaction))
        self.interpreter = Mock()
        self.interpreter.interpret.side_effect = AssertionError("Business controls must not call a model")
        graph = build_chat_graph(Mock(), MemorySaver(), semantic_enabled=True, semantic_interpreter=self.interpreter)
        app = FastAPI()
        app.include_router(chat.router)
        app.include_router(approvals.router)
        app.dependency_overrides[get_user_context] = lambda: self.user
        self.enterContext(patch.object(chat, "get_redis_client", return_value=MemoryRedis()))
        self.enterContext(patch.object(chat, "get_chat_graph", new=AsyncMock(return_value=graph)))
        self.enterContext(patch.object(chat, "check_rate_limit", return_value=(True, 59, 0)))
        self.enterContext(patch("agent.app.workflows.fact_memory.list_facts", return_value=[]))
        self.client = self.enterContext(TestClient(app))
        self.app_id = self.create("2030-03-04", "2030-03-08")

    def tearDown(self):
        self.interpreter.interpret.assert_not_called()

    def create(self, start, end):
        result = leave_service.submit(self.owner, {"start_date": start, "end_date": end,
                                      "reason": "合成事务", "leave_type": "年假"})
        self.assertTrue(result.ok, result)
        return result.data["application"]["app_id"]

    def get(self, path):
        response = self.client.get("/api/approvals/" + path)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]

    def turn(self, message, thread=None, **extra):
        response = self.client.post("/api/chat", json={"user_message": message, "thread_id": thread, **extra})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]

    def payload(self, preview, message):
        action = preview["pending_action"]
        return {"thread_id": preview["thread_id"], "user_message": message,
                "action_confirmation": {key: action[key] for key in ("action_id", "draft_version")}}

    def test_manager_then_hr_and_progress_from_employee(self):
        self.assertTrue(self.get(self.app_id + "/progress")["can_withdraw"])
        self.user = self.manager
        self.assertEqual(self.get("pending")["total"], 1)
        first = self.turn("通过 " + self.app_id + "，审批意见：交接已安排")
        self.assertEqual(len(self.db.audit()), 1)
        saved = self.client.get("/api/chat/history", params={"thread_id": first["thread_id"]}).json()["data"]
        self.assertEqual(saved["pending_action"], first["pending_action"])
        view = self.turn("查询 " + self.app_id + " 的审批进度", first["thread_id"])
        self.assertEqual(view["pending_action"], first["pending_action"])
        self.assertIn("待主管审批", view["response"])
        payload = self.payload(first, "确认通过")
        reply = self.client.post("/api/chat/stream", json=payload)
        data = next(d for kind, d in sse_events(reply.text) if kind == "complete")
        self.assertEqual(data["last_result"]["data"]["application"]["approval_step"], "hr")
        self.assertEqual(self.get("pending")["total"], 0)
        self.assertEqual(self.client.post("/api/chat", json=payload).status_code, 409)
        self.user = self.hr
        self.assertEqual(self.get("pending")["total"], 1)
        preview = self.turn("通过 " + self.app_id)
        self.assertTrue(self.turn("确认通过", preview["thread_id"])["last_result"]["ok"])
        self.user = self.owner
        progress = self.get(self.app_id + "/progress")
        self.assertEqual(progress["application"]["status"], "approved")
        self.assertFalse(progress["can_withdraw"])
        self.assertEqual([x["role"] for x in progress["timeline"]], ["employee", "manager", "hr"])
        self.assertIn("已批准", leave_service.mine(self.owner).message)
        self.assertEqual(len(self.db.audit()), 3)

    def test_wrong_decision_question_and_stale_button_do_not_approve(self):
        self.user = self.manager
        self.assertIsNone(self.turn("驳回 " + self.app_id)["pending_action"])
        preview = self.turn("驳回 " + self.app_id + "，审批意见：请补充交接安排")
        for message in ["确认通过", "确认驳回？", "确认提交"]:
            self.assertEqual(self.turn(message, preview["thread_id"])["pending_action"], preview["pending_action"])
        stale = self.payload(preview, "确认驳回")
        stale["action_confirmation"]["draft_version"] += 1
        self.assertEqual(self.client.post("/api/chat", json=stale).status_code, 409)
        event = self.client.post("/api/chat/stream", json=stale)
        self.assertIn("已失效", next(d["error"] for k, d in sse_events(event.text) if k == "error"))
        self.assertEqual(len(self.db.audit()), 1)
        self.assertTrue(self.turn("确认驳回", preview["thread_id"])["last_result"]["ok"])
        self.user = self.owner
        message = self.turn(self.app_id + "为什么被驳回？")["response"]
        self.assertIn("请补充交接安排", message)
        self.assertIn("已驳回", message)
        self.assertIn("已驳回", leave_service.mine(self.owner).message)

    def test_original_preview_cannot_act_on_new_hr_stage(self):
        self.user = self.admin
        old = self.turn("通过 " + self.app_id)
        self.user = self.owner
        withdrawal = self.turn("撤销申请 " + self.app_id)
        self.assertTrue(leave_service.approve(self.manager, self.app_id, "通过").ok)
        for user, preview, message in [(self.owner, withdrawal, "确认撤销"), (self.admin, old, "确认通过")]:
            self.user = user
            reply = self.client.post("/api/chat", json=self.payload(preview, message)).json()["data"]
            self.assertEqual(reply["last_result"]["code"], "CONFLICT")
            self.assertIsNone(reply["pending_action"])
        self.assertEqual(self.db.rows()[0]["approval_step"], "hr")
        self.assertEqual(len(self.db.audit()), 2)

    def test_withdraw_preview_is_not_withdrawal_and_replays_once(self):
        preview = self.turn("撤销申请 " + self.app_id)
        self.assertEqual(self.db.rows()[0]["status"], "pending")
        self.assertIsNone(self.turn("取消", preview["thread_id"])["pending_action"])
        self.assertEqual(self.db.rows()[0]["status"], "pending")
        fresh = self.turn("撤销申请 " + self.app_id)
        old_payload = self.payload(preview, "确认撤销")
        old_payload["thread_id"] = fresh["thread_id"]
        self.assertEqual(self.client.post("/api/chat", json=old_payload).status_code, 409)
        payload = self.payload(fresh, "确认撤销")
        self.assertEqual(self.client.post("/api/chat", json=payload).status_code, 200)
        self.assertEqual(self.client.post("/api/chat", json=payload).status_code, 409)
        self.assertEqual(len(self.db.audit()), 2)
        self.assertIn("已取消", leave_service.mine(self.owner).message)
        self.assertEqual(self.get(self.app_id + "/progress")["timeline"][-1]["label"], "撤销申请")

    def test_progress_and_inbox_access_and_pagination(self):
        self.assertEqual(self.client.get("/api/approvals/pending").status_code, 403)
        for user in [actor("stranger"), actor("peer", "manager")]:
            self.user = user
            self.assertEqual(self.client.get("/api/approvals/" + self.app_id + "/progress").status_code, 404)
            self.assertNotIn("合成事务", self.turn(self.app_id + "进度")["response"])
            self.assertFalse(self.get("mine")["items"])
        self.user = self.owner
        self.create("2030-03-11", "2030-03-11")
        for path, user in [("mine", self.owner), ("pending", self.manager)]:
            self.user = user
            pages = [self.get(path + "?limit=1&offset=" + str(i)) for i in range(2)]
            self.assertEqual(len({p["items"][0]["app_id"] for p in pages}), 2)
            self.assertTrue(all(p["total"] == 2 for p in pages))
            self.assertEqual(self.client.get("/api/approvals/" + path + "?limit=0").status_code, 422)

    def test_self_approval_excluded_for_hr_and_admin(self):
        for user in [self.hr, self.admin]:
            self.user = user
            self.db.db.execute("UPDATE leave_applications SET employee_id=?, approval_step='hr'", (user.user_id,))
            self.assertEqual(self.get("pending")["total"], 0)
            self.assertEqual(self.get("pending")["items"], [])
            self.assertFalse(self.get(self.app_id + "/progress")["can_approve"])

    def test_command_boundaries(self):
        for text in ["不要通过 leave_123", "通过 leave_123 并撤销 leave_456", "翻译“通过 leave_123”", "撤销申请 leave_123？"]:
            self.assertIsNone(command_for(text))
        for message in ["确认通过", "确认撤销", "确认？", "确认提交吗", "不要提交"]:
            self.assertFalse(matches_confirmation(message, {"action_type": "submit_leave"}))

    def test_pending_date_notice_does_not_change_the_decision(self):
        from datetime import date
        from agent.app.domain.leave.presenter import pending_notice
        row = {"status": "pending", "start_date": "2030-03-04", "end_date": "2030-03-05"}
        self.assertFalse(pending_notice(row, today=date(2030, 3, 3)))
        self.assertIn("开始日", pending_notice(row, today=date(2030, 3, 4)))
        self.assertIn("日期已过", pending_notice(row, today=date(2030, 3, 6)))
        self.assertEqual(row["status"], "pending")
        self.assertFalse(pending_notice({**row, "status": "approved"}, today=date(2030, 3, 6)))
        self.db.db.execute("UPDATE leave_applications SET start_date='2020-03-02', end_date='2020-03-06'")
        self.user = self.manager
        with patch("agent.app.services.leave_service.retrieve", return_value=[]):
            reply = self.client.post(f"/api/approvals/{self.app_id}/suggestion").json()
        self.assertIn("先核实", reply["data"]["recommendation"])
        self.assertIn("日期已过", reply["message"])
        self.assertEqual(len(self.db.audit()), 1)
