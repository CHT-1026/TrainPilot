"""Compile semantic tasks into existing services; never discard an unhandled task."""
import re

from agent.app.planning.natural import GoalDecision
from agent.app.planning.schema import Goal, LeaveInputs

INTENTS = {"leave": ("submit_leave", "submit_application"), "mine": ("query_status", "query"),
           "pending": ("query_pending", "query_pending"), "approve": ("approve", "approve_application"),
           "withdraw": ("delete_application", "delete_application"), "suggest": ("get_suggestion", "suggestion"),
           "lookup": ("policy_qa", "policy_qa"), "chat": ("general_chat", "general_chat")}
EXPLICIT_CONFIRMATIONS = {"确认", "确认提交", "同意提交", "确认执行", "可以提交", "提交吧", "确认当前草稿",
                          "确认通过", "确认驳回", "确认撤销", "确认取消", "确认操作"}


def explicit_confirmation(message):
    return re.sub(r'[\s。！!，,？?]+', '', message) in EXPLICIT_CONFIRMATIONS


def planning_decision(decision, message, active=None):
    """Every requested task must fit the controller's actual capability contract."""
    if decision.act in {"resume", "confirm", "cancel"}:
        return GoalDecision(action={"resume": "continue", "confirm": "continue", "cancel": "cancel"}[decision.act])
    if decision.act in {"revise", "answer"}:
        return GoalDecision(action="update", changes=decision.tasks[0].slots)
    kinds = {t.kind for t in decision.tasks}
    if not kinds or not kinds <= {"lookup", "leave", "mine"} or ("mine" in kinds and "leave" not in kinds):
        raise ValueError("UNSUPPORTED_PLAN_TASK_COMBINATION")
    lookup = next((t for t in decision.tasks if t.kind == "lookup"), None)
    leave = next((t for t in decision.tasks if t.kind == "leave"), None)
    topics = lookup.topics if lookup else [[leave.slots.get("leave_type", "请假")]]
    goal = Goal(kind="leave_preparation" if leave else "evidence_lookup", objective=message,
                evidence_requirements=topics, min_documents=min(len(topics), 4),
                inputs=LeaveInputs.model_validate(leave.slots if leave else {}), as_of=lookup.as_of if lookup else None)
    return GoalDecision(action="start", goal=goal)


def route(decision, state, *, planning_enabled, active_task=None):
    kinds = {t.kind for t in decision.tasks}
    base = {"semantic_decision": decision.model_dump(), "semantic_route": "semantic_reply",
            "extracted_info": {}, "semantic_goal_decision": None, "semantic_query": "",
            "current_task": "semantic_reply", "intent": "clarify", "answer_method": "semantic_contract"}
    if decision.act == "clarify":
        return {**base, "task_result": decision.question or "请说明要处理的任务或具体申请。"}
    if "unsupported" in kinds:
        return {**base, "task_result": "请求中包含尚未接入或不能执行的操作：实时年假余额、考勤、外网查询、他人私密记录或绕过确认。请调整任务；本轮尚未执行业务操作。"}
    active_plan = bool(state.get("planning_run_id"))
    if planning_enabled and state.get("planning_mode") and active_task and active_task["kind"]=="leave" and kinds=={"lookup"}:
        return {**base,"semantic_route":"plan_side_lookup","semantic_goal_decision":planning_decision(decision,state["user_message"]).model_dump()}
    if decision.act == "confirm":
        if not explicit_confirmation(state["user_message"]):
            return {**base, "task_result": "尚未提交变更。请核对当前草稿后明确确认；如果需要修改，请先说明修改内容。"}
        if active_plan:
            # Natural language cannot authorize the planner's structured write.
            return {**base, "semantic_route": "plan_task", "semantic_goal_decision": planning_decision(decision,state["user_message"]).model_dump()}
        return {**base, "semantic_route": "task_executor", "current_task": "confirm_action", "intent": "confirm_action"}
    if decision.act in {"resume", "cancel"}:
        if active_plan:
            return {**base, "semantic_route": "plan_task", "semantic_goal_decision": planning_decision(decision, state["user_message"]).model_dump()}
        if decision.act == "cancel":
            return {**base, "semantic_route": "task_executor", "current_task": "cancel_action", "intent": "cancel_action",
                    "dialog_state":{**state.get("dialog_state",{}),"active_collection":""}}
        return {**base, "task_result": "当前没有可恢复的执行计划，请说明需要继续的任务。"}
    wants_plan = active_plan and decision.act in {"answer", "revise"}
    side_lookup = active_plan and active_task and active_task["kind"] == "leave" and kinds == {"lookup"}
    from agent.app.capabilities.retrieval.catalog import is_catalog_question
    catalog = kinds == {"lookup"} and is_catalog_question(state["user_message"])
    wants_plan |= decision.act=="request" and planning_enabled and not side_lookup and not catalog and (bool(state.get("planning_mode")) or len(kinds) > 1) and kinds <= {"leave", "lookup", "mine"} and ("leave" in kinds or kinds == {"lookup"})
    if wants_plan:
        return {**base, "semantic_route": "plan_task", "semantic_goal_decision": planning_decision(decision, state["user_message"]).model_dump()}
    if len(kinds) > 1:
        if kinds <= {"lookup", "mine", "pending"}:
            return {**base, "semantic_route": "semantic_read_batch", "current_task": "semantic_read_batch"}
        return {**base, "task_result": "已识别到多个任务，但当前不能把这些操作作为一个流程执行。请先指定要准备的那一项操作；本轮尚未执行任何业务操作。"}
    item = decision.tasks[0]
    intent, target = INTENTS[item.kind]
    query = "、".join(" ".join(group) for group in item.topics) if item.kind == "lookup" else ""
    if query and item.as_of:
        query = item.as_of[:4] + "年 " + query
    result={**base, "semantic_route": "task_executor", "intent": intent, "current_task": target,
            "extracted_info": item.slots, "semantic_query": query,
            "dialog_state":{**state.get("dialog_state",{}),"last_intent":intent},
            "source_kind": "document" if item.kind == "lookup" else "business_record" if item.kind != "chat" else "unknown"}
    if item.kind=="leave":result["dialog_state"]["active_collection"]="leave"
    elif item.kind in {"approve","withdraw"}:result["dialog_state"]["active_collection"]=""
    if item.kind=="leave" and decision.act=="request":
        result["conversation_context"]={**state.get("conversation_context",{}),"accumulated_extracted_info":{}}
        result["iteration_count"]=0
        # A new ordinary request supersedes the old plan binding. Its checkpoint
        # stays on disk, but cannot override the next short slot answer or expose
        # the previous plan's confirmation button in this new collection.
        result.update(planning_run_id="",planning_summary={},pending_action=None)
    return result
