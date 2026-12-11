"""Bounded conversational evidence, excluding actor identity and model-generated receipts."""
from datetime import datetime
from zoneinfo import ZoneInfo


def clip(text,limit=600):
    text=str(text)
    return text if len(text)<=limit else text[:limit//2-2]+"\n…\n"+text[-limit//2+1:]


def assistant_context(text):
    # The intent model needs the last question/state, not repeated full evidence.
    # Original messages and retrieval receipts remain in their existing stores.
    text=str(text)
    for marker in ['\n\n已读取的资料原文：','\n\n以下是检索到的原文片段']:
        if marker in text:text=text.partition(marker)[0]+'\n[资料原文保留在会话记录中]'
    return clip(text,240)


def semantic_context(message, *, history=(), active_task=None, last_question="", today=None, summary=""):
    recent = [{"role": m["role"], "content": assistant_context(m.get('content','')) if m['role']=='assistant' else clip(m.get("content", ""))}
              for m in history if m.get("role") in {"user", "assistant"}][-8:]
    # ChatState already appends this turn. Do not feed it twice.
    if recent and recent[-1] == {"role": "user", "content": clip(message)}:
        recent.pop()
    if not last_question:
        last_question = next((m["content"] for m in reversed(recent) if m["role"] == "assistant"), "")
    result={"today": today or datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
            "message": message, "history": recent, "active_task": active_task,
            "last_question": clip(last_question)}
    if summary:result["summary"]=clip(summary,800)
    return result


def context_from_state(state, *, today=None):
    active = None
    if state.get("planning_run_id"):
        from pathlib import Path
        from agent.app.planning.checkpoint import FileCheckpoints
        root = Path(__file__).resolve().parents[3]
        # Ownership is checked before any saved goal can enter a prompt.
        from pydantic import ValidationError
        try:
            saved = FileCheckpoints(root / "runs/planning_chat").load(state["planning_run_id"], state["user"]["user_id"])
        except (ValidationError, FileNotFoundError):
            raise ValueError("SEMANTIC_CHECKPOINT_RESTART_REQUIRED") from None
        if saved.status != "cancelled":
            active = {"kind": "leave" if saved.goal.kind == "leave_preparation" else "lookup",
                      "slots": {k: v for k, v in saved.goal.inputs.model_dump().items() if v},
                      "topics": saved.goal.evidence_requirements if saved.goal.kind == "evidence_lookup" else [],
                      "as_of": saved.goal.as_of, "status": saved.status,
                      "missing": list(dict.fromkeys(saved.goal.missing_inputs()+saved.missing_inputs)), "confirmation": saved.submission.phase == "prepared"}
    pending = state.get("pending_action")
    accumulated = (state.get("conversation_context") or {}).get("accumulated_extracted_info") or {}
    collecting=(state.get("dialog_state") or {}).get("active_collection")=="leave"
    if active is None and (pending or accumulated or collecting):
        kind = {"approve": "approve", "cancel_leave": "withdraw"}.get((pending or {}).get("action_type"), "leave")
        slots = (pending or {}).get("draft") or accumulated
        from .schema import SLOTS
        active = {"kind": kind, "slots": {k: str(v) for k, v in slots.items() if k in SLOTS[kind] and v},
                  "topics": [], "as_of": None, "status": "awaiting_confirmation" if pending else "waiting_input",
                  "missing": [k for k in ("leave_type", "start_date", "end_date", "reason") if kind == "leave" and not slots.get(k)],
                  "confirmation": bool(pending)}
    return semantic_context(state["user_message"], history=state.get("messages", []), active_task=active, today=today,summary=state.get("summary",""))
