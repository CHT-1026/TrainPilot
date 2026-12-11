"""One transport request per attempt, strict structure and conservative user-text checks."""
import re
import time

from agent.app.planning.planner import PlannerFailure
from .protocol import SEMANTIC_SYSTEM
from .schema import SemanticDecision


def explicit_leave_obligation(text):
    """A precise positive draft/own-assistance clause, never an execution grant."""
    from .obligations import personal_leave_request
    if re.search(r'[“”"《》「」]|翻译|改写|润色|怎么|如何|步骤|流程|什么意思|含义|定义|举例|不(?:要|想|用|是)|别|无需|他人|同事|他(?:的)?申请|她(?:的)?申请',text):return personal_leave_request(text)
    return personal_leave_request(text) or bool(re.search(r'(?:准备|生成|创建|做一份|起草).{0,24}(?:请假|年假|病假|事假).{0,10}(?:草稿|申请)|(?:请假|年假|病假|事假)草稿|(?:帮我|替我|为我|协助我|麻烦你|请你)(?:办理|办|处理|填写|填|起草|准备).{0,12}(?:请假|休假).{0,10}(?:申请|草稿|单|手续)|我(?:想|要|需要)(?:把|将)(?:本人|我的)?(?:请假|休假)(?:申请|草稿|单).{0,8}(?:办理|办|填写)',text))


def validate_context(decision, context):
    active = context.get("active_task")
    if decision.act in {"answer", "revise", "resume", "confirm", "cancel"} and not active:
        raise ValueError("NO_ACTIVE_TASK")
    if decision.act in {"answer", "revise"} and active["kind"] != "leave":
        raise ValueError("UPDATE_TASK_MISMATCH")
    if decision.act == "confirm" and not active.get("confirmation"):
        raise ValueError("NO_PENDING_CONFIRMATION")
    if decision.act == "confirm":
        from .routing import explicit_confirmation
        if not explicit_confirmation(context["message"]):
            raise ValueError("CONFIRMATION_NOT_EXPLICIT")
    if decision.act=='cancel':
        from .routing import explicit_cancellation
        if not explicit_cancellation(context['message']):raise ValueError('CANCELLATION_NOT_EXPLICIT')
    # This is a precision-focused contradiction guard, not a replacement classifier.
    # Only an explicit positive draft clause creates this obligation; quotations,
    # negations and text-transformation requests are deliberately outside it.
    text = context["message"]
    from agent.app.capabilities.retrieval.catalog import is_catalog_question
    for item in decision.tasks:
        if item.kind=="lookup" and not is_catalog_question(text) and any(all(t in {"资料","制度","规定","信息","原文","正文","文档"} for t in group) for group in item.topics):
            raise ValueError("LOOKUP_NEEDS_SPECIFIC_SUBJECT")
    if explicit_leave_obligation(text) and decision.act in {"request","chat","clarify"} and "leave" not in {t.kind for t in decision.tasks}:
        raise ValueError("EXPLICIT_DRAFT_OBLIGATION_MISSING")
    from .obligations import lookup_topics
    if lookup_topics(text) and decision.act in {'request','chat','clarify'} and 'lookup' not in {t.kind for t in decision.tasks}:
        raise ValueError('EXPLICIT_DOCUMENT_OBLIGATION_MISSING')
    # A factual slot must be grounded in user messages, never copied from a bot.
    user_text = text
    for task in decision.tasks:
        if task.kind=="leave":
            from agent.app.planning.input_grounding import ground_leave_inputs
            prior=(active or {}).get("slots") if decision.act in {"answer","revise"} else None
            grounded,_=ground_leave_inputs(task.slots,text,previous=prior,today=context.get("today"))
            if any(grounded.get(k)!=v for k,v in task.slots.items() if k in {"start_date","end_date","leave_type"}):
                raise ValueError("UNGROUNDED_LEAVE_SLOT")
        for key in ("reason", "app_id", "comments"):
            if key in task.slots and task.slots[key] not in user_text:
                raise ValueError("UNGROUNDED_USER_SLOT")
    return decision


class SemanticInterpreter:
    def __init__(self, client, *, max_attempts=2):
        if max_attempts not in {1, 2}:
            raise ValueError("SEMANTIC_ATTEMPTS_MUST_BE_ONE_OR_TWO")
        self.client, self.max_attempts = client, max_attempts

    def interpret(self, context):
        trace, tokens, started = [], 0, time.monotonic()
        candidate=None
        prompt = context
        for attempt in range(self.max_attempts):
            reply = None
            try:
                remaining = 90 - (time.monotonic() - started)
                if remaining <= 0:
                    break
                reply = self.client.request_json(SEMANTIC_SYSTEM, prompt, timeout=remaining, max_tokens=768)
                tokens += reply.reported_tokens
                from .slots import canonicalize_slots
                candidate=canonicalize_slots(SemanticDecision.model_validate(reply.proposal),context)
                decision = validate_context(candidate, context)
                trace.append({"attempt": attempt + 1, "accepted": True})
                return decision, {"requests": attempt + 1, "reported_tokens": tokens, "attempts": trace,
                                  "seconds": time.monotonic() - started}
            except (ValueError, PlannerFailure) as exc:
                if reply is None:
                    tokens += getattr(exc, "reported_tokens", 0)
                code = getattr(exc, "code", "SEMANTIC_CONTRACT_INVALID")
                # Bounded codes only; do not expose Pydantic's raw input values.
                if type(exc) is ValueError and re.fullmatch(r'[A-Z_]{3,80}', str(exc)):
                    code = str(exc)
                trace.append({"attempt": attempt + 1, "accepted": False, "code": code})
                if not getattr(exc, "retryable", True):
                    break
                instruction="重新检查原始需求和上下文，保留全部任务，字段只取用户提供的信息；只输出符合契约的JSON。"
                if code=="CONFIRMATION_NOT_EXPLICIT":
                    instruction="用户没有明确确认，不可返回confirm。若本轮修改已有草稿字段，用revise并只填明确修改项；不要提交。"
                elif code=="NO_ACTIVE_TASK":
                    instruction="当前没有进行中的任务，不可修改、继续、确认或取消未知对象。需求或指代不明时用clarify。"
                elif code=="EXPLICIT_DRAFT_OBLIGATION_MISSING":
                    instruction="原话明确要求协助办理本人请假申请或草稿，必须保留leave任务；如同时查资料或本人申请也保留相应任务。缺字段留空交由程序询问，不可仅闲聊或只查资料。"
                elif code=='EXPLICIT_DOCUMENT_OBLIGATION_MISSING':
                    instruction='用户明确要求查资料，必须保留lookup及原文主题；如果同时请假，也保留leave。两件事都要处理，不能只保留第一项。'
                elif code=='CANCELLATION_NOT_EXPLICIT':
                    instruction='用户没有取消当前任务，不可返回cancel。问草稿或进度不等于取消；保留原任务。请按原话解释查看、继续或修改。'
                prompt = {**context, "feedback": {"code": code, "instruction": instruction}}
        from .slots import literal_revision
        if any(r.get('code') in {'EXPLICIT_DRAFT_OBLIGATION_MISSING','EXPLICIT_DOCUMENT_OBLIGATION_MISSING'} for r in trace):
            from .obligations import compound_request_recovery
            repair=compound_request_recovery(context,candidate)
            if repair is not None:
                validate_context(repair,context)
                return repair,{'requests':len(trace),'reported_tokens':tokens,'attempts':trace,
                               'source':'program_explicit_compound_after_rejected_model','seconds':time.monotonic()-started}
        if any(r.get("code")=="CONFIRMATION_NOT_EXPLICIT" for r in trace):
            repair=literal_revision(context)
            if repair is not None:
                validate_context(repair,context)
                return repair,{"requests":len(trace),"reported_tokens":tokens,"attempts":trace,
                               "source":"program_literal_revision_after_rejected_confirmation","seconds":time.monotonic()-started}
        from .slots import literal_type_answer
        repair=literal_type_answer(context)
        if repair is not None:
            validate_context(repair,context)
            return repair,{"requests":len(trace),"reported_tokens":tokens,"attempts":trace,
                           "source":"program_literal_type_answer_after_rejected_model","seconds":time.monotonic()-started}
        if any(r.get('code')=='EXPLICIT_DRAFT_OBLIGATION_MISSING' for r in trace):
            from .slots import literal_new_leave_request
            repair=literal_new_leave_request(context)
            if repair is not None:
                validate_context(repair,context)
                return repair,{'requests':len(trace),'reported_tokens':tokens,'attempts':trace,
                               'source':'program_explicit_single_leave_after_rejected_model','seconds':time.monotonic()-started}
        raise PlannerFailure("SEMANTIC_CONTRACT_INVALID", reported_tokens=tokens, retryable=False)
