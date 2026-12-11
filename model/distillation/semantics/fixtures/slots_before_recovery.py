"""Canonicalize literal user fields after task classification, never infer new intent."""
import re

from agent.app.planning.input_grounding import ground_leave_inputs,literal_slots


def canonicalize_slots(decision, context):
    text=context["message"]
    for task in decision.tasks:
        if task.kind=="leave":
            prior=(context.get("active_task") or {}).get("slots") if decision.act in {"answer","revise"} else None
            fields,audit=ground_leave_inputs(task.slots,text,previous=prior,today=context.get("today"))
            keys=set(task.slots)|set(audit["literal_fields"])
            task.slots={k:v for k,v in fields.items() if k in keys and v}
        if task.kind=="approve" and task.slots.get("comments") and not re.search(r'[“”"「」]',text):
            # Only a syntactically separate display/confirmation instruction is
            # removed. A business comment containing "暂时无法批准" is retained.
            value=task.slots["comments"]
            match=re.search(r'[，,；;]\s*(?:请)?(?:先(?:显示|展示|给我核对|让我核对)|等我(?:核对|确认)|提交前(?:让我|等我)|暂时(?:不要|别)(?:操作|提交|执行)).*$',value)
            if match and re.search(r'(?:审批意见|意见)[:：是]',text) and value[:match.start()].strip():
                task.slots["comments"]=value[:match.start()].strip()
    return decision


def literal_revision(context):
    """Narrow recovery after rejected model outputs, on an explicit current-draft edit."""
    active=context.get("active_task") or {}
    text=context["message"].strip()
    if active.get("kind")!="leave" or active.get("status") in {"verified","executing"}:return None
    if re.search(r'[“”"《》「」？?]|翻译|改写|怎么|如何|查|检索|审批|撤销|提交|顺便|另外|然后|(?:不|不要|不用|别)(?:再)?(?:改|换|调整)',text):return None
    pattern=r'^(?:把)?(?:(?:这份|当前|原来)?(?:草稿|申请)(?:里|中|上)?的?)?(?:请假)?(?:类型|假别|原因|开始(?:日期)?|结束(?:日期)?|日期).{0,12}(?:改成|改为|换成|换为|调整为|应该是|应为|应写|是|[:：])'
    if not re.search(pattern,text):return None
    values,_=literal_slots(text,today=context.get("today"),previous=active.get("slots"))
    changes={k:v for k,v in values.items() if v and v!=active.get("slots",{}).get(k)}
    if not changes:return None
    from .schema import SemanticDecision
    return SemanticDecision.model_validate({"act":"revise","tasks":[{"kind":"leave","slots":changes}],"question":""})
