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
    return type(decision).model_validate(decision.model_dump())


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


def literal_type_answer(context):
    """A pure type value can fill an explicitly missing field of an owned task.

    This is program recovery after rejected model calls, not task classification.
    Other operations, mixed clauses and new tasks cannot pass the closed grammar.
    """
    active=context.get("active_task") or {}
    if active.get("kind")!="leave" or active.get("status")!="waiting_input" or "leave_type" not in active.get("missing",[]):return None
    text=context['message'].strip()
    from agent.app.planning.input_grounding import positive_leave_types
    types=positive_leave_types(text)
    if len(types)!=1:return None
    rest=text.replace(types[0],'')
    tokens=r'我|本次|这次|这回|选择|选|的|是|填写|填|假别|请假类型|类型|假期类别|类别|申请|本回|就|按|用|这个|算|请|了|[\s：:，,。！!]'
    if not re.fullmatch(r'(?:'+tokens+r')*',rest):return None
    from .schema import SemanticDecision
    return SemanticDecision.model_validate({"act":"answer","tasks":[{"kind":"leave","slots":{"leave_type":types[0]}}],"question":""})


def literal_new_leave_request(context):
    """After rejected model decisions, recover only a single fresh draft request."""
    if context.get('active_task'):return None
    text=context['message'].strip()
    from .interpreter import explicit_leave_obligation
    if len(text)>150 or not explicit_leave_obligation(text):return None
    if re.search(r'查|检索|读|审批|撤销|删除|顺便|另外|然后|同时|以及|并|余额|考勤|别人|帮他|帮她|给他|给她|或者|还是|这句话|这段话',text):return None
    values,_=literal_slots(text,today=context.get('today'))
    from .schema import SemanticDecision
    return SemanticDecision.model_validate({'act':'request','tasks':[{'kind':'leave','slots':{k:v for k,v in values.items() if v}}],'question':''})


def labeled_leave_update(context):
    """Closed, labeled form edits on an owned current draft; no inferred task."""
    active=context.get('active_task') or {};text=context['message'].strip()
    if active.get('kind')!='leave' or (active.get('status') not in {'waiting_input','blocked'} and not active.get('confirmation')):return None
    if len(text)>600 or re.search(r'[“”"《》「」？?]|翻译|改写|怎么|如何|查|检索|审批|撤销|提交|取消|顺便|另外|然后|并且|同时|或者|发送|删除|订酒店',text):return None
    aliases={'假别':'leave_type','类型':'leave_type','请假类型':'leave_type','开始日期':'start_date','开始':'start_date','起始日期':'start_date',
             '结束日期':'end_date','结束':'end_date','终止日期':'end_date','原因':'reason','理由':'reason','事由':'reason'}
    keep=r'(?:(?:其余|其他)(?:信息|字段|内容)?|(?:假别|类型|日期|时间|原因|理由)(?:(?:和|与|及|、)(?:假别|类型|日期|时间|原因|理由))?)(?:都|也)?(?:不变|照旧|保留|保持不变|不用修改)'
    values={}
    from agent.app.planning.input_grounding import TYPES,date_mentions
    for part in re.split(r'[，,；;。\n]',text):
        part=part.strip()
        if not part:continue
        if re.fullmatch(keep,part):continue
        reaffirm=re.fullmatch(r'还是('+'|'.join(TYPES)+r')',part)
        if reaffirm:
            if values.get('leave_type') and values['leave_type']!=reaffirm.group(1):return None
            values['leave_type']=reaffirm.group(1);continue
        match=re.fullmatch(r'(?:把)?(?:(?:这份|当前|原来)?(?:草稿|申请)(?:里|中|上)?的?)?(?:请假)?('+ '|'.join(sorted(aliases,key=len,reverse=True))+r')\s*(?:改成|改为|换成|换为|调整为|应该是|应为|应写|也是|是|为|[:：])?\s*(.+)',part)
        if not match:return None
        label,value=match.groups();key=aliases[label];value=value.strip()
        if re.fullmatch(r'(?:都|也)?(?:不变|照旧|保留|保持不变|不用修改)',value):continue
        if key=='leave_type':
            if value not in TYPES:return None
            if values.get(key) and values[key]!=value:return None
            values[key]=value
        elif key in {'start_date','end_date'}:
            if not re.fullmatch(r'(?:20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}|(?:20\d{2}年)?\d{1,2}月\d{1,2}(?:日|号)?|大后天|后天|明天|今天|[下本]周[一二三四五六日天])',value):return None
            dates=date_mentions(value,today=context.get('today'),previous=active.get('slots'))
            if dates:values[key]=dates[0][2]
            elif re.fullmatch(r'20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}',value):values[key]=''
            else:return None
        else:
            literal,_=literal_slots('原因：'+value,today=context.get('today'))
            if 'reason' not in literal:return None
            values[key]=literal['reason']
    return values or None
