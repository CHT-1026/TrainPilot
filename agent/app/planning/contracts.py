"""Compile known business acceptance rules separately from the model's free-form topic labels."""
import re
from .schema import Goal


LEAVE_TYPES=("陪产假","年假","事假","病假","调休","婚假","产假","丧假")
FIELD_TERMS={"日期","开始日期","结束日期","原因","请假原因","假别","请假类型","日期冲突","时间冲突"}
DOCUMENT_CONTROL_TERMS={"制度","规定","原文","正文","资料","文档","相关正文","相关原文","请假规定","请假制度","管理规定"}


def retain_semantic_documents(goal, provenance):
    """Input edits do not revoke independent document requests from the same user turn."""
    groups=[list(g) for g in goal.evidence_requirements]
    for task in provenance.get("semantic_contract",{}).get("tasks",[]):
        if task["kind"]=="lookup":
            for group in task["topics"]:
                if group not in groups:groups.append(list(group))
    if len(groups)>4:raise ValueError("too_many_independent_document_requirements")
    return Goal.model_validate({**goal.model_dump(),"evidence_requirements":groups})


def compile_evidence_goal(goal,message):
    """Separate literal user subjects from delivery instructions; never create factual content."""
    payload=goal.model_dump();groups=[]
    quoted=lambda term:any(left+term+right in message for left,right in [('《','》'),('“','”'),('"','"'),("'","'"),('‘','’')])
    wants_duration=bool(re.search(r"时限|期限|多久|多长|几天|工作日|时间|时效|何时|什么时候|多快",message))
    for group in goal.evidence_requirements:
        terms=[]
        for term in group:
            if not quoted(term):
                if term in DOCUMENT_CONTROL_TERMS:continue
                if term=="办理时限" and not wants_duration:continue
                for suffix in ("制度","规定"):
                    base=term[:-len(suffix)] if term.endswith(suffix) else ""
                    if base and len(base)>=2 and base in message:
                        term=base;break
                for kind in LEAVE_TYPES:
                    if term in {kind+"制度",kind+"规定"}:term=kind;break
            if term not in terms:terms.append(term)
        groups.append(terms or group)
    literal_ids=list(dict.fromkeys(re.findall(r'编号\s*[0-9A-Za-z][0-9A-Za-z_-]*',message)))
    for identifier in literal_ids:
        identifier=re.sub(r'\s+','',identifier)
        if not any(identifier in group for group in groups):
            if len(groups)==1 and len(groups[0])<4:groups[0]=[*groups[0],identifier]
            elif len(groups)<4:groups.append([identifier])
    # Split only a directly enumerated list of literal subjects, never a year/topic conjunction.
    if len(groups)==1 and len(groups[0])==goal.min_documents and goal.min_documents>1:
        positioned=sorted((message.find(term),term) for term in groups[0])
        if all(p>=0 for p,t in positioned):
            joined=True
            for (pos,a),(next_pos,b) in zip(positioned,positioned[1:]):
                between=message[pos+len(a):next_pos]
                joined &= bool(re.fullmatch(r"(?:制度|规定|资料|原文|正文)?\s*(?:和|与|、|以及|及|，|,)\s*",between))
            if joined:groups=[[term] for pos,term in positioned]
    if groups==goal.evidence_requirements:return goal,None
    payload['evidence_requirements']=groups;compiled=Goal.model_validate(payload)
    return compiled,{'compiler':'explicit-document-subjects-v2','model_evidence_requirements':goal.evidence_requirements,
        'compiled_evidence_requirements':groups,'field_source':'Literal user subjects and explicit list separators; no facts or dates invented',
        'duration_intent_detected':wants_duration,'literal_identifiers':literal_ids}


def compile_user_goal(goal, message, *, literal_repairs=True):
    if goal.kind!="leave_preparation":return compile_evidence_goal(goal,message)
    payload=goal.model_dump();inputs=payload["inputs"];filled=[]
    if literal_repairs and not inputs["leave_type"]:
        candidates=[]
        for kind in LEAVE_TYPES:
            positive=any(s in message for s in (f"{kind}草稿",f"{kind}申请",f"请{kind}",f"还是{kind}",f"假别：{kind}",f"类型：{kind}"))
            negative=re.search(r"(?:不|不要|不用|(?<!假)别)(?:申请|请|休)?"+re.escape(kind),message)
            if positive and not negative:candidates.append(kind)
        if len(candidates)==1:
            inputs["leave_type"]=candidates[0];filled=["leave_type"]
    if literal_repairs and not inputs["reason"] and not re.search(r"(?:不要|别|不用).{0,3}(?:请假)?原因",message):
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
        return (term in FIELD_TERMS or term in DOCUMENT_CONTROL_TERMS or term in {"请假申请","申请记录","本人申请","我的申请"}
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

