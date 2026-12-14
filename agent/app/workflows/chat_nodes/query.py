"""查询节点：结构化服务 + 模板文案，不做字符串反解析。"""
import logging

from agent.app.services.leave_service import leave_service
from agent.app.workflows.chat_nodes.common import actor_from_state
from agent.app.workflows.chat_state import ChatState

logger = logging.getLogger(__name__)


def create_query_nodes():
    nodes = {}

    def query_node(state: ChatState):
        result = leave_service.mine(actor_from_state(state), limit=20)
        return {"task_result": result.message, "last_result": result.to_dict(),
                "pending_action": state.get("pending_action") if state.get("semantic_decision") else None}

    nodes["query"] = query_node

    def query_pending_node(state: ChatState):
        result = leave_service.pending(actor_from_state(state), limit=20)
        return {"task_result": result.message, "last_result": result.to_dict(),
                "pending_action": state.get("pending_action") if state.get("semantic_decision") else None}

    nodes["query_pending"] = query_pending_node

    def application_progress(state: ChatState):
        result = leave_service.progress(actor_from_state(state), state["extracted_info"]["app_id"])
        return {"task_result": result.message, "last_result": result.to_dict()}

    nodes["application_progress"] = application_progress
    return nodes
