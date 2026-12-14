"""对话 Agent 工作流主图。"""
import asyncio
import logging

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.constants import END
from langgraph.graph import StateGraph

from agent.app.core.config import get_settings, thinking_extra_body, llm_client_options
from agent.app.database.connection import get_async_redis_client
from agent.app.workflows.chat_nodes_factory import create_all_nodes
from agent.app.workflows.chat_state import ChatState

logger = logging.getLogger(__name__)

_chat_graph = None
_graph_lock = asyncio.Lock()

TASK_TO_NODE = {
    "submit_application": "submit_leave",
    "approve_application": "approve",
    "query": "query",
    "application_progress": "application_progress",
    "query_pending": "query_pending",
    "policy_qa": "retrieve",
    "delete_application": "delete",
    "suggestion": "suggestion",
    "general_chat": "general_chat",
    "confirm_action": "execute_pending",
    "cancel_action": "clear_pending",
    "clarify": "clarify",
    "record_unsupported": "record_unsupported",
}


def build_chat_graph(llm, checkpointer, *, recognition_prompt_builder=None, semantic_interpreter=None, semantic_enabled=None):
    """网页、终端和评测共用业务图；只注入模型、会话存储和可选意图提示词。"""
    nodes = create_all_nodes(llm, recognition_prompt_builder=recognition_prompt_builder)
    from agent.app.workflows.chat_nodes.planning import create_planning_nodes
    nodes.update(create_planning_nodes())
    enabled = get_settings().semantic_enabled if semantic_enabled is None else semantic_enabled
    if enabled:
        from agent.app.workflows.chat_nodes.semantic import create_semantic_nodes
        nodes.update(create_semantic_nodes(nodes, interpreter=semantic_interpreter))
    builder = StateGraph(ChatState)

    for node_name, node_func in nodes.items():
        if node_name != "route_task_execution":
            builder.add_node(node_name, node_func)

    if enabled:
        builder.set_entry_point("semantic_understanding")
        builder.add_conditional_edges("semantic_understanding", lambda s: s["semantic_route"],
            {name: name for name in ("plan_task", "plan_side_lookup", "draft_status", "task_executor", "semantic_reply", "semantic_read_batch")})
        builder.add_edge("semantic_reply", "response_generator")
        builder.add_edge("semantic_read_batch", "response_generator")
    else:
        builder.set_conditional_entry_point(
            lambda state: "plan_task" if state.get("planning_mode") else "intent_recognition",
            {"plan_task": "plan_task", "intent_recognition": "intent_recognition"},
        )
    builder.add_edge("plan_task", "response_generator")
    builder.add_edge("plan_side_lookup", "response_generator")
    builder.add_edge('draft_status','response_generator')
    builder.add_edge("intent_recognition", "task_router")
    builder.add_edge("task_router", "task_executor")
    builder.add_conditional_edges(
        "task_executor",
        nodes["route_task_execution"],
        TASK_TO_NODE,
    )

    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", "response_generator")
    for target in TASK_TO_NODE.values():
        if target != "retrieve":
            builder.add_edge(target, "response_generator")
    builder.add_edge("response_generator", "summarize")
    builder.add_edge("summarize", END)

    return builder.compile(checkpointer=checkpointer)


async def create_chat_graph():
    settings = get_settings()
    logger.info("创建对话工作流图，模型=%s", settings.openai_model)
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_api_base or None,
        temperature=0.2,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        max_tokens=settings.llm_max_tokens,
        extra_body=thinking_extra_body(),
        **llm_client_options(include_async=True),
    )

    from agent.app.workflows.retention import CHECKPOINT_RETENTION_DAYS

    checkpointer = AsyncRedisSaver(
        redis_client=get_async_redis_client(),
        ttl={"default_ttl": CHECKPOINT_RETENTION_DAYS * 24 * 60},
    )
    await checkpointer.setup()

    return build_chat_graph(llm, checkpointer)


async def get_chat_graph():
    global _chat_graph
    if _chat_graph is None:
        async with _graph_lock:
            if _chat_graph is None:
                _chat_graph = await create_chat_graph()
    return _chat_graph
