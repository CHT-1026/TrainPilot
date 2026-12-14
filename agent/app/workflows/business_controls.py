"""Deterministic commands for a specific application and a reviewed chat action."""
import re

from agent.app.domain.leave.state_machine import normalize_decision

_ID = r"leave_[a-zA-Z0-9_-]{1,58}"
_PROGRESS = re.compile(
    rf"(?:请|帮我|请帮我)?(?:查一下|查询|查看|查查|查|看看)?(?:我的)?(?:请假)?(?:申请|单号)?\s*"
    rf"({_ID})\s*(?:的)?(?:审批进度|审批记录|进度|状态|到哪了|通过了吗|批了吗|谁在审批|为什么被驳回)[？?。]?"
)
_APPROVE = re.compile(rf"(通过|驳回)\s*({_ID})(?:[，,]\s*审批意见[：:](.{{1,500}}))?")
_WITHDRAW = re.compile(rf"撤销申请\s*({_ID})")
_COMMON = {"确认", "确认执行", "确认操作", "确认当前草稿"}


def confirmation_label(pending):
    kind = pending.get("action_type")
    if kind == "approve":
        decision = normalize_decision((pending.get("draft") or {}).get("decision"))
        return {"approved": "确认通过", "rejected": "确认驳回"}.get(decision)
    return {"submit_leave": "确认提交", "cancel_leave": "确认撤销"}.get(kind)


def matches_confirmation(message, pending):
    label = confirmation_label(pending)
    text = re.sub(r"[\s。！!]+$", "", message.strip())
    allowed = _COMMON | {label}
    if label == "确认提交":
        allowed |= {"同意提交", "可以提交", "提交吧"}
    if label == "确认撤销":
        allowed.add("确认取消")
    return bool(label and text in allowed)


def command_for(text):
    """Only parse complete, single-operation commands. A preview cannot write."""
    text = text.strip()
    match = _PROGRESS.fullmatch(text)
    if match:
        return "progress", {"app_id": match[1]}
    match = _WITHDRAW.fullmatch(text)
    if match:
        return "withdraw", {"app_id": match[1]}
    match = _APPROVE.fullmatch(text)
    if match:
        return "approve", {"app_id": match[2], "decision": match[1], "comments": (match[3] or "").strip()}
    return None


def business_control(state):
    """Route literal record reads, previews and confirmations without inference."""
    text = state["user_message"].strip()
    pending = state.get("pending_action")
    base = {"semantic_goal_decision": None, "semantic_decision": {}, "extracted_info": {},
            "semantic_usage": {"requests": 0, "reported_tokens": 0, "source": "program_business_control"},
            "answer_method": "program_business_control", "source_kind": "business_record"}

    def clarify(message):
        return {**base, "intent": "clarify", "semantic_route": "semantic_reply",
                "current_task": "semantic_reply", "task_result": message}

    if pending and not state.get("planning_run_id"):
        if matches_confirmation(text, pending):
            return {**base, "intent": "confirm_action", "current_task": "confirm_action",
                    "semantic_route": "task_executor", "semantic_decision": {"act": "confirm", "tasks": []}}
        if text.startswith("确认") and (text.endswith(("?", "？")) or text in {
                "确认通过", "确认驳回", "确认提交", "确认撤销", "确认取消"}):
            return clarify("确认内容与待办不一致或含有疑问，未执行操作。请核对当前预览。")
    command = command_for(text)
    if not command:
        return None
    kind, slots = command
    if kind in {"approve", "withdraw"} and (state.get("planning_run_id") or pending or
            (state.get("dialog_state") or {}).get("active_collection")):
        return clarify("当前会话还有其他任务，已保留。请先处理该任务，或新建会话再预览这笔操作。")
    intent, task = {"progress": ("query_status", "application_progress"),
                    "approve": ("approve", "approve_application"),
                    "withdraw": ("delete_application", "delete_application")}[kind]
    return {**base, "intent": intent, "current_task": task, "semantic_route": "task_executor",
            "semantic_decision": {"act": "request", "tasks": [{"kind": kind, "slots": slots}]},
            "extracted_info": slots}
