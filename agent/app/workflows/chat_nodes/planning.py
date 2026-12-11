"""Opt-in natural-language planning in the authenticated chat graph."""
import asyncio
import logging
from pathlib import Path
from urllib.parse import urlsplit

from agent.app.core.config import get_settings
from agent.app.workflows.chat_nodes.common import actor_from_state

logger = logging.getLogger(__name__)


def make_conversation():
    from agent.app.planning.backend import RuntimeBackend
    from agent.app.planning.checkpoint import FileCheckpoints
    from agent.app.planning.compact import CompactPlanner
    from agent.app.planning.conversation import PlanningConversation
    from agent.app.planning.engine import PlanningEngine
    settings = get_settings()
    if not settings.planning_enabled:
        raise ValueError("PLANNING_DISABLED")
    planner = CompactPlanner(settings.openai_api_base, settings.planning_model or settings.openai_model,
                             settings.openai_api_key, thinking=settings.openai_enable_thinking)
    host = (urlsplit(planner.base_url).hostname or "").lower()
    # Local inference needs no network grant. Remote private observations require a configured exact host.
    if host not in {"127.0.0.1", "localhost", "::1"} and host != settings.planning_private_data_host.lower():
        raise PermissionError("PLANNING_PRIVATE_ENDPOINT_NOT_AUTHORIZED")
    if host in {"127.0.0.1", "localhost", "::1"}:
        import httpx
        info_url = planner.base_url.removesuffix("/v1") + "/local/model-info"
        with httpx.Client(trust_env=False, timeout=5) as client:
            response = client.get(info_url); response.raise_for_status(); info = response.json()
        if info.get("max_new_tokens", 0) < 1280:
            raise ValueError("PLANNING_GENERATION_BUDGET_TOO_SMALL")
        if planner.model == "trainpilot-planner":
            if not info.get("planner_adapter_sha256"):
                raise ValueError("PLANNING_ADAPTER_NOT_LOADED")
            planner.deployment = {"model_kind": "local_student", "adapter_sha256": info["planner_adapter_sha256"]}
        else:
            planner.deployment = {"model_kind": "local_student", "adapter_sha256": info.get("adapter_sha256")}
        if settings.planning_business_model:
            if settings.planning_business_model != info.get("planner_business_model") or not info.get("planner_business_adapter_sha256"):
                raise ValueError("BUSINESS_PLANNING_ADAPTER_NOT_LOADED")
            from agent.app.planning.model_router import TaskRoutedPlanner
            business=CompactPlanner(settings.openai_api_base,settings.planning_business_model,
                                    settings.openai_api_key,thinking=settings.openai_enable_thinking)
            business.deployment={"model_kind":"local_student","adapter_sha256":info["planner_business_adapter_sha256"]}
            planner=TaskRoutedPlanner(planner,business)
    if settings.planning_goal_model:
        from agent.app.planning.model_router import GoalRoutedPlanner
        goal=CompactPlanner(settings.openai_api_base,settings.planning_goal_model,settings.openai_api_key,thinking=settings.openai_enable_thinking)
        if host in {"127.0.0.1","localhost","::1"}:
            if settings.planning_goal_model!=info.get("goal_model") or not info.get("goal_adapter_sha256"):
                raise ValueError("GOAL_ADAPTER_NOT_LOADED")
            goal.deployment={"model_kind":"local_student","adapter_sha256":info["goal_adapter_sha256"]}
        planner=GoalRoutedPlanner(goal,planner)
    root = Path(__file__).resolve().parents[4]
    engine = PlanningEngine(planner, RuntimeBackend(), FileCheckpoints(root / "runs/planning_chat"),
        backend_label="authenticated_chat", private_endpoint_sha256=planner.identity["endpoint_sha256"],
        enable_submission=settings.planning_allow_submission,stop_repeated_invalid=3)
    from agent.app.planning.schema import Budget
    return PlanningConversation(engine,budget=Budget(max_model_calls=16,max_planner_calls=16,max_replans=15,
        max_tool_calls=16,max_reported_tokens=24000,max_active_seconds=900))


def create_planning_nodes(*, conversation_factory=None):
    async def plan_task(state):
        base = {"intent": "planning", "current_task": "plan_task", "answer_method": "model_planning",
                "pending_action": None, "last_result": None, "extracted_info": {},
                "conversation_context":{**state.get("conversation_context",{}),"accumulated_extracted_info":{}},
                "dialog_state":{**state.get("dialog_state",{}),"active_collection":""}}
        try:
            service = (conversation_factory or make_conversation)()
            from langgraph.config import get_stream_writer
            try:
                writer = get_stream_writer()
            except RuntimeError:
                writer = None
            if writer and hasattr(service, "engine"):
                service.engine.on_event = lambda event: writer({"type": "planning", "event": event})
            options={}
            if state.get("planning_confirmation"):options={"confirmation":state["planning_confirmation"],"trace_id":state.get("trace_id","")}
            elif state.get("semantic_goal_decision"):
                options={"interpretation":{"decision":state["semantic_goal_decision"],"usage":state["semantic_usage"],
                                            "tasks":state["semantic_decision"]["tasks"]}}
            result = await asyncio.to_thread(service.turn, state["user_message"], actor_from_state(state),
                                             state.get("planning_run_id") or None,**options)
            return {**base, **result}
        except Exception as exc:
            code = getattr(exc, "code", type(exc).__name__)
            logger.warning("Planning turn failed code=%s type=%s", code, type(exc).__name__)
            if isinstance(exc, ValueError) and str(exc).startswith("checkpoint_"):
                return {**base, "planning_run_id": "", "planning_summary": {"status": "restart_required"},
                        "task_result": "原计划对应的模型或程序已更新，执行记录已保留。请重新发送目标，系统会从当前数据重新规划。",
                        "citations": [], "grounded": False}
            return {**base, "task_result": "规划模型未能生成通过校验的任务计划，当前目标尚未完成。可以补充要求或重新开始。",
                    "planning_summary": {"status": "failed", "error_code": code},
                    "citations": [], "grounded": False}

    async def plan_side_lookup(state):
        decision=state.get("semantic_goal_decision") or {}
        if decision.get("action")!="start" or (decision.get("goal") or {}).get("kind")!="evidence_lookup":
            return {"current_task":"plan_side_lookup","intent":"clarify","task_result":"资料侧问未通过只读任务校验，原草稿已保留。"}
        # A side question gets its own read-only checkpoint/budget. The main
        # owner-bound run, pending draft and collection state keep their identity.
        result=await plan_task({**state,"planning_run_id":"","planning_confirmation":None})
        summary=result.get("planning_summary",{})
        summary.update(scope="read_only_side_lookup",parent_run_id=state.get("planning_run_id") or "")
        return {**result,"current_task":"plan_side_lookup","planning_run_id":state.get("planning_run_id") or "",
                "pending_action":state.get("pending_action"),"conversation_context":state.get("conversation_context",{}),
                "dialog_state":state.get("dialog_state",{})}

    return {"plan_task": plan_task,"plan_side_lookup":plan_side_lookup}

