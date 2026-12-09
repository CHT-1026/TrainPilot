"""Compile known business acceptance rules separately from the model's free-form topic labels."""
import re
from .schema import Goal


LEAVE_TYPES=("陪产假","年假","事假","病假","调休","婚假","产假","丧假")
FIELD_TERMS={"日期","开始日期","结束日期","原因","请假原因","假别","请假类型","日期冲突","时间冲突"}


def compile_user_goal(goal, message):
    if goal.kind!="leave_preparation":return goal,None
    payload=goal.model_dump();inputs=payload["inputs"];filled=[]
    if not inputs["leave_type"]:
        candidates=[]
        for kind in LEAVE_TYPES:
            positive=any(s in message for s in (f"{kind}草稿",f"{kind}申请",f"请{kind}",f"还是{kind}",f"假别：{kind}",f"类型：{kind}"))
            negative=re.search(r"(?:不|不要|不用|别)(?:申请|请|休)?"+re.escape(kind),message)
            if positive and not negative:candidates.append(kind)
        if len(candidates)==1:
            inputs["leave_type"]=candidates[0];filled=["leave_type"]
    if not inputs["reason"] and not re.search(r"(?:不要|别|不用).{0,3}(?:请假)?原因",message):
        matches=list(re.finditer(r"(?:请假原因|原因)\s*(?:改成|改为|调整为|是|为|[:：])\s*([^。；;\n]+)",message))
        if len(matches)==1:
            candidate=matches[0].group(1).strip()
            pieces=re.split(r"[，,]",candidate,maxsplit=1)
            # A comma may be part of the reason. Only cut a recognized following field/control clause.
            if len(pieces)==1 or re.match(r"\s*(?:还是|假别|类型|开始|结束|其他不变|不要提交|先别提交)",pieces[1]):
                literal=pieces[0].strip()
                if 2<=len(literal)<=512:
                    inputs["reason"]=literal;filled.append("reason")
    policy=inputs["leave_type"] or "请假"
    def business_condition(term):
        term=term.strip()
        return (term in FIELD_TERMS or term in {"制度","请假制度","请假申请","申请记录","本人申请","我的申请"}
                or bool(re.search(r"(?:本人|我的|自己).*(?:申请|记录|冲突)",term))
                or term in {v for k,v in inputs.items() if k!="leave_type" and v})
    # Policy evidence and business observations are different obligations. Preserve other
    # requested document subjects; only remove labels already checked by business tools.
    requirements=[[policy]]
    for group in payload["evidence_requirements"]:
        remaining=[t for t in group if not business_condition(t)]
        if not remaining or remaining==[policy]:continue
        if remaining not in requirements:requirements.append(remaining)
    if len(requirements)>4:raise ValueError("too_many_independent_document_requirements")
    payload["evidence_requirements"]=requirements
    compiled=Goal.model_validate(payload)
    audit={"compiler":"leave-policy-and-own-records-v1","model_evidence_requirements":goal.evidence_requirements,
           "compiled_evidence_requirements":compiled.evidence_requirements,
           "literal_user_fields_filled":filled,
           "field_source":"explicit user wording only; dates and reasons are never invented"}
    return compiled,audit

