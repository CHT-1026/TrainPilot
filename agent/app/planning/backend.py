"""Adapters reuse the real ACL index, leave repository and draft validator; no write tools."""
from datetime import date
import json

from agent.app.domain.common.results import ToolResult
from agent.app.domain.leave import repository
from agent.app.infra.mysql import connection
from agent.app.services.leave_service import leave_service
from agent.app.workflows.chat_nodes.leave import create_leave_nodes
from .catalog import available, validate_arguments


class RuntimeBackend:
    data_scope = "private_runtime"

    def __init__(self, *, index_factory=None, service=None, connect=None):
        if index_factory is None:
            from agent.app.capabilities.retrieval.index_tools import IndexTools
            index_factory = IndexTools
        self.index_factory = index_factory
        self.service = service or leave_service
        self.connect = connect or connection

    def execute(self, tool, arguments, actor, goal, input_revision):
        if tool not in available(goal.kind):
            return ToolResult.failure("TOOL_NOT_ALLOWED", "该工具不属于当前任务契约")
        validate_arguments(tool, arguments)
        try:
            if tool in {"search", "read", "list"}:
                parameters = dict(arguments)
                if tool == "search": parameters.setdefault("top_k", 3)
                if tool == "read": parameters.setdefault("limit", 2)
                data = self.index_factory(actor, as_of=goal.as_of).run(tool, parameters)
                if data.get("error"):
                    return ToolResult.failure("RETRIEVAL_ERROR", data["error"], data=data, retryable=True)
                key = {"search": "hits", "read": "segments", "list": "documents"}[tool]
                if not data.get(key):
                    return ToolResult.failure("EMPTY_RESULT", "本次查询没有返回资料，可修改查询或目录条件", data=data, retryable=True)
                return ToolResult.success(data=data)
            if tool == "my_leave_applications":
                return self.service.mine(actor, limit=arguments.get("limit", 10), offset=arguments.get("offset", 0))
            expected = goal.inputs.model_dump()
            if any(arguments[k] != expected[k] for k in arguments):
                return ToolResult.failure("INPUT_MISMATCH", "日期与草稿字段必须来自用户提供的当前输入")
            if tool == "check_leave_conflicts":
                start, end = date.fromisoformat(arguments["start_date"]), date.fromisoformat(arguments["end_date"])
                if end < start:
                    return ToolResult.failure("INVALID_INPUT", "结束日期早于开始日期")
                with self.connect() as conn:
                    overlap = repository.find_overlap(conn, actor.user_id, start, end)
                return ToolResult.success(data={"clear": not bool(overlap), **arguments,
                    "conflict": {k: str(v) for k, v in (overlap or {}).items()}})
            if tool == "prepare_leave_draft":
                with self.connect() as conn:
                    overlap = repository.find_overlap(conn, actor.user_id,
                        date.fromisoformat(arguments["start_date"]), date.fromisoformat(arguments["end_date"]))
                if overlap:
                    return ToolResult.failure("DATE_CONFLICT", "最新申请记录与草稿日期冲突")
                result = create_leave_nodes()["submit_leave"]({"extracted_info": arguments,
                                                               "draft_version": input_revision})
                if not result.get("pending_action"):
                    return ToolResult.failure("INVALID_INPUT", result["task_result"])
                draft = result["pending_action"]["draft"]
                display = (f"已准备请假草稿：\n- 类型：{draft['leave_type']}\n"
                           f"- 时间：{draft['start_date']} 至 {draft['end_date']}\n"
                           f"- 工作日：{draft['working_days']} 天\n- 原因：{draft['reason']}\n\n"
                           "本入口仅准备草稿，尚未提交申请。")
                return ToolResult.success(data={"pending_action": result["pending_action"],
                                                "draft_text": display})
        except Exception as exc:
            # Do not include connection strings, API headers or raw exception messages in trajectories.
            return ToolResult.failure("BACKEND_UNAVAILABLE", type(exc).__name__, retryable=True)
        return ToolResult.failure("TOOL_NOT_ALLOWED", "未实现的工具")

    def evidence_current(self, actor, goal, segments):
        try:
            self.index_factory(actor, as_of=goal.as_of).validate_citations([
                {"doc_id": s["doc_id"], "locator": s["locator"], "quote": s["text"]} for s in segments])
            return True
        except Exception:
            return False

    def business_fingerprint(self,actor):
        import hashlib
        with self.connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT id,status,version FROM leave_applications WHERE employee_id = %s ORDER BY id",(actor.user_id,))
                rows=cursor.fetchall()
        return hashlib.sha256(json.dumps(rows,sort_keys=True,default=str).encode()).hexdigest()

    def submit_confirmed(self,actor,draft,action_id,*,trace_id=""):
        return self.service.submit(actor,draft,idempotency_key=action_id,trace_id=trace_id)

    def submission_receipt(self,actor,action_id):
        with self.connect() as conn:
            cached=repository.get_idempotent(conn,action_id,user_id=actor.user_id,endpoint="leave.submit")
            if not cached:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT * FROM leave_applications WHERE employee_id = %s AND idempotency_key = %s",(actor.user_id,action_id))
                    row=cursor.fetchone()
                if row:
                    from agent.app.domain.leave.presenter import serialize_application,format_receipt
                    app=serialize_application(row)
                    cached=ToolResult.success(data={"application":app},message=format_receipt(app)).to_dict()
        return cached

    def verify_submission(self,actor,receipt,expected,action_id):
        if not receipt or not receipt.get("ok"):return False
        app=(receipt.get("data") or {}).get("application") or {}
        with self.connect() as conn:row=repository.get_application(conn,app.get("app_id",""))
        if not row or row.get("employee_id")!=actor.user_id:return False
        return (all(str(row.get(k,""))==str(v) for k,v in expected.items() if k in {"leave_type","start_date","end_date","reason"})
                and row.get("status") in {"pending","approved"} and row.get("idempotency_key")==action_id)


def validate_observation(tool, data, arguments, actor):
    if not isinstance(data, dict) or len(json.dumps(data, ensure_ascii=False)) > 24000:
        raise ValueError("invalid_or_oversized_observation")
    if tool in {"search", "list", "read"}:
        key = {"search": "hits", "list": "documents", "read": "segments"}[tool]
        rows = data.get(key)
        if not isinstance(rows, list) or not rows:
            raise ValueError("empty_or_invalid_evidence")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("doc_id"), str) or not row["doc_id"]:
                raise ValueError("invalid_document_id")
            if tool == "read" and (row["doc_id"] != arguments["doc_id"]
                    or not isinstance(row.get("locator"), str) or not row["locator"]
                    or not isinstance(row.get("text"), str) or not row["text"].strip()):
                raise ValueError("invalid_read_observation")
        if tool == "read" and len(rows) > arguments.get("limit", 2):
            raise ValueError("read_page_contract_violated")
    elif tool == "my_leave_applications":
        if not isinstance(data.get("items"), list) or not isinstance(data.get("total"), int):
            raise ValueError("invalid_application_list")
        if any(r.get("employee_id") != actor.user_id for r in data["items"]):
            raise ValueError("application_scope_mismatch")
    elif tool == "check_leave_conflicts":
        if type(data.get("clear")) is not bool or any(data.get(k) != v for k, v in arguments.items()):
            raise ValueError("invalid_conflict_observation")
    elif tool == "prepare_leave_draft":
        if not isinstance(data.get("pending_action"), dict):
            raise ValueError("invalid_draft_observation")
