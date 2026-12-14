"""One understanding entry for ordinary chat and planning, with full task coverage."""
import asyncio
import inspect
import logging
from urllib.parse import urlsplit

from agent.app.core.config import get_settings

logger = logging.getLogger(__name__)


def make_interpreter():
    from agent.app.planning.planner import APIPlanner
    from agent.app.semantics.interpreter import SemanticInterpreter
    settings = get_settings()
    host = (urlsplit(settings.openai_api_base).hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"} and host != settings.planning_private_data_host.lower():
        raise PermissionError("SEMANTIC_PRIVATE_ENDPOINT_NOT_AUTHORIZED")
    model = settings.semantic_model or settings.planning_goal_model or settings.openai_model
    return SemanticInterpreter(APIPlanner(settings.openai_api_base, model, settings.openai_api_key,
                                          thinking=settings.openai_enable_thinking))


def create_semantic_nodes(nodes, *, interpreter=None):
    async def understand(state):
        from agent.app.semantics.context import context_from_state
        from agent.app.semantics.routing import route
        # Structured confirmation is already owner/version bound and must never
        # pass through a model interpretation (including API outages).
        if state.get("planning_confirmation"):
            return {"semantic_route": "plan_task", "semantic_decision": {}, "semantic_usage": {}, "semantic_goal_decision": None}
        try:
            from agent.app.workflows.business_controls import business_control
            control = business_control(state)
            if control:
                return control
            from agent.app.semantics.routing import explicit_cancellation,draft_status_question
            from agent.app.planning.conversation import RESUME_COMMANDS
            bound=bool(state.get('planning_run_id') or state.get('pending_action') or (state.get('dialog_state') or {}).get('active_collection'))
            if bound and draft_status_question(state['user_message']):
                return {'semantic_route':'draft_status','semantic_decision':{},'semantic_goal_decision':None,
                        'semantic_usage':{'requests':0,'reported_tokens':0,'source':'program_owned_draft_status'}}
            from langgraph.config import get_stream_writer
            try:get_stream_writer()({"type":"status","stage":"understanding","phase":"progress"})
            except RuntimeError:pass
            context = context_from_state(state)
            from agent.app.planning.input_grounding import is_field_continuation
            from agent.app.semantics.slots import labeled_leave_update
            if state.get('planning_run_id') and is_field_continuation(state['user_message']) and labeled_leave_update(context):
                return {'semantic_route':'plan_task','semantic_decision':{},'semantic_goal_decision':None,
                        'semantic_usage':{'requests':0,'reported_tokens':0,'source':'program_labeled_leave_update'}}
            if context['active_task'] and (explicit_cancellation(state['user_message']) or state['user_message'].strip() in RESUME_COMMANDS):
                cancel=explicit_cancellation(state['user_message'])
                if state.get('planning_run_id'):
                    update={'semantic_route':'plan_task','semantic_goal_decision':None}
                elif cancel:
                    from agent.app.semantics.schema import SemanticDecision
                    update=route(SemanticDecision(act='cancel'),state,planning_enabled=get_settings().planning_enabled,active_task=context['active_task'])
                else:update={'semantic_route':'draft_status','semantic_goal_decision':None}
                return {**update,'semantic_decision':{'act':'cancel' if cancel else 'resume','tasks':[],'question':''},
                        'semantic_usage':{'requests':0,'reported_tokens':0,'source':'program_explicit_control'}}
            from agent.app.semantics.routing import explicit_confirmation
            if state.get("planning_run_id") and context["active_task"] and context["active_task"].get("confirmation") and explicit_confirmation(state["user_message"]):
                return {"semantic_route":"plan_task","semantic_decision":{"act":"confirm","tasks":[],"question":""},
                        "semantic_usage":{"requests":0,"reported_tokens":0,"source":"program_confirmation_guidance"},"semantic_goal_decision":None}
            decision, usage = await asyncio.to_thread((interpreter or make_interpreter()).interpret, context)
            update = route(decision, state, planning_enabled=get_settings().planning_enabled,active_task=context["active_task"])
            return {**update, "semantic_usage": usage, "turn": state.get("turn", 0) + 1}
        except Exception as exc:
            code = getattr(exc, "code", "SEMANTIC_CONTEXT_INVALID")
            if type(exc) is ValueError and str(exc)=="SEMANTIC_CHECKPOINT_RESTART_REQUIRED":
                return {"semantic_route":"semantic_reply","current_task":"semantic_reply","intent":"clarify",
                        "planning_run_id":"","planning_summary":{"status":"restart_required"},
                        "semantic_decision":{},"semantic_goal_decision":None,"semantic_usage":{"error_code":str(exc)},
                        "task_result":"原计划不符合更新后的任务契约，执行记录已保留。请重新发送目标，系统会按当前数据重新规划。"}
            logger.warning("Semantic interpretation failed code=%s type=%s", code, type(exc).__name__)
            return {"semantic_route": "semantic_reply", "current_task": "semantic_reply", "intent": "clarify",
                    "semantic_decision": {}, "semantic_goal_decision": None, "semantic_usage": {"error_code": code},
                    "task_result": "本轮需求尚未通过理解校验，未执行业务操作。请说明要查的资料、申请，或要修改的草稿字段。"}

    def reply(state):
        return {"task_result": state.get("task_result", "")}

    async def read_batch(state):
        labels = {"lookup": "资料查询", "mine": "本人申请", "pending": "待审批申请"}
        outputs, citations = [], []
        grounded = True
        for task in state["semantic_decision"]["tasks"]:
            query="、".join(" ".join(g) for g in task["topics"])
            if query and task.get("as_of"):query=task["as_of"][:4]+"年 "+query
            working = {**state, "semantic_query": query,
                       "extracted_info": {}, "retrieved_chunks": [], "citations": [], "grounded": False}
            targets = ["retrieve", "answer"] if task["kind"] == "lookup" else ["query" if task["kind"] == "mine" else "query_pending"]
            for name in targets:
                result = nodes[name](working)
                if inspect.isawaitable(result):
                    result = await result
                working.update(result)
            outputs.append(f"{labels[task['kind']]}：\n{working.get('task_result', '本项未产生结果。')}")
            citations.extend(working.get("citations", []))
            if task["kind"] == "lookup":
                grounded &= bool(working.get("grounded"))
        return {"task_result": "\n\n".join(outputs), "citations": citations, "grounded": grounded,
                "current_task": "semantic_read_batch", "answer_method": "semantic_read_batch"}

    return {"semantic_understanding": understand, "semantic_reply": reply, "semantic_read_batch": read_batch}
