"""Literal user-slot grounding; never invent leave dates or summarize a user's reason."""
from datetime import date, datetime, timedelta
import re
from zoneinfo import ZoneInfo

TYPES=("陪产假","年假","事假","病假","调休","婚假","产假","丧假")
GENERIC_LEAVE_TYPES={"请假","休假","假期","假","未知","未提供","未指定","未填写","未确定","待定"}
FIELDS=("leave_type","start_date","end_date","reason")
FIELD_ONLY=re.compile(r"^\s*(?:补充[：:]?|开始|结束|起始|终止|日期|原因|原因为|假别|类型|改为|改成|把(?:开始|结束|原因))")
NEW_GOAL=re.compile(r"新(?:的)?(?:申请|任务|目标|计划)|另(?:一个|一项|一份)|重新(?:开始|申请)")
NEGATIVE_TYPE=r"(?:不要|不用|不想|不打算|不是|不|(?<!假)别)(?:申请|请|休)?\s*$"


def business_slot_text(message):
    """A queried policy's type/date is not an application field.

    Retain explicit field clauses and actual requests; skip only standalone
    document-search clauses. This never classifies the overall user task.
    """
    parts=re.split(r'[，,；;。\n]|并且|同时|然后|顺便',message)
    kept=[]
    for part in parts:
        field=bool(re.search(r'原因|理由|事由|(?:开始|结束|起始|终止)日期|假别|请假类型',part))
        docs=bool(re.search(r'查(?:询|阅|看)?|检索|搜索|阅读|翻阅|先读',part) and re.search(r'制度|规定|政策|条款|资料|文档|原文|正文|公司简介',part))
        own_request=bool(re.search(r'(?:我(?:想|要|需要|打算)?|帮我|替我).{0,8}(?:申请|请|准备|起草).{0,10}(?:假|草稿|申请)',part))
        if not docs or field or own_request:kept.append(part)
    return '，'.join(kept)


def positive_leave_types(message):
    # Longest lexical match distinguishes 陪产假 from its suffix 产假;
    # the label 假别 is not a negation of the following leave type.
    pattern="|".join(re.escape(t) for t in sorted(TYPES,key=len,reverse=True))
    return list(dict.fromkeys(m.group() for m in re.finditer(pattern,message)
        if not re.search(NEGATIVE_TYPE,message[max(0,m.start()-12):m.start()])))


def is_field_continuation(message):
    return bool(FIELD_ONLY.search(message) and not NEW_GOAL.search(message))


def date_mentions(message, today=None, previous=None):
    anchor=date.fromisoformat(today) if today else datetime.now(ZoneInfo("Asia/Shanghai")).date()
    raw=[]
    for match in re.finditer(r"(?<!\d)(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)",message):
        raw.append((match.start(),match.end(),*map(int,match.groups())))
    for match in re.finditer(r"(?:(20\d{2})年)?(\d{1,2})月(\d{1,2})(?:日|号)?",message):
        year,month,day=match.groups();raw.append((match.start(),match.end(),int(year) if year else None,int(month),int(day)))
    resolved=[];inherited_year=None
    for match in re.finditer(r"明后两天", message):
        resolved.extend([(match.start(), match.end(), (anchor+timedelta(days=1)).isoformat()),
                         (match.start(), match.end(), (anchor+timedelta(days=2)).isoformat())])
    if previous:
        try:inherited_year=date.fromisoformat(previous.get("start_date","")).year
        except ValueError:pass
    for start,end,year,month,day in sorted(raw):
        year=year or inherited_year
        if year is None:
            if "今年" in message:year=anchor.year
            elif "明年" in message:year=anchor.year+1
        if year is None:continue
        try:value=date(year,month,day)
        except ValueError:continue
        resolved.append((start,end,value.isoformat()));inherited_year=year
    weekdays={c:i for i,c in enumerate("一二三四五六日")};weekdays['天']=6
    for match in re.finditer(r"大后天|后天|明天|今天|下周[一二三四五六日天]|本周[一二三四五六日天]",message):
        text=match.group()
        if text in {'今天','明天','后天','大后天'}:value=anchor+timedelta(days={'今天':0,'明天':1,'后天':2,'大后天':3}[text])
        else:value=anchor-timedelta(days=anchor.weekday())+timedelta(days=(7 if text.startswith('下周') else 0)+weekdays[text[-1]])
        resolved.append((match.start(),match.end(),value.isoformat()))
    return sorted(resolved)


def literal_slots(message, *, today=None, previous=None):
    message=business_slot_text(message)
    slots={};mentions=date_mentions(message,today,previous)
    positives=positive_leave_types(message)
    if len(positives)==1:slots['leave_type']=positives[0]
    for start,end,value in mentions:
        before=message[max(0,start-12):start]
        if re.search(r"(?:开始|起始)(?:日期)?(?:改成|改为|调整为|是|为|[:：])?\s*$",before):slots['start_date']=value
        if re.search(r"(?:结束|终止)(?:日期)?(?:改成|改为|调整为|是|为|[:：])?\s*$",before):slots['end_date']=value
    if len(mentions)==2:
        first,second=mentions;between=message[first[1]:second[0]]
        if re.fullmatch(r"\s*(?:到|至|—|－|–|~|～|-)\s*",between):
            slots.setdefault('start_date',first[2]);slots.setdefault('end_date',second[2])
    if len(mentions)==1 and not ({'start_date','end_date'}&set(slots)):
        if re.search(r'请(?:一?个|一天|\d+天|[两三四五六七八九十]+天)?(?:年假|病假|事假|婚假|产假|丧假|假)',message):
            slots['start_date']=mentions[0][2]
        if re.search(r'一天|单日|当天|一日',message):
            slots['start_date']=mentions[0][2];slots['end_date']=mentions[0][2]
    deferred=bool(re.search(r"(?:原因|理由|事由).{0,12}(?:稍后|之后|以后|等会|待会|补充|没想好|再说)",message))
    if deferred:slots['reason']=''
    elif not re.search(r"(?:不要|别|不用).{0,3}(?:请假)?(?:原因|理由|事由)",message):
        matches=list(re.finditer(r"(?:请假原因|具体事由|请假事由|请假理由|原因|理由|事由)\s*(?:改成|改为|换成|换为|调整为|应该是|应为|应写|是|为|[:：])?\s*([^。；;\n]+)|(?:主要为了|为了|因为|由于)\s*([^。；;\n]+)",message))
        if len(matches)==1:
            candidate=next(x for x in matches[0].groups() if x).strip();pieces=re.split(r"[，,]",candidate,maxsplit=1)
            if len(pieces)==1 or re.match(r"\s*(?:还是|假别|类型|开始|结束|(?:其他|其余)(?:信息|字段|内容)?(?:都|先)?(?:不变|照旧|保留|不用(?:改|修改))|不要提交|先别提交|提交前|先查|请先)",pieces[1]):
                reason=pieces[0].strip()
                reason=re.sub(r'^(?:主要为了|为了|因为|由于)\s*','',reason)
                retain_only=bool(re.fullmatch(r'(?:和|与|及|、)?(?:日期|时间)?(?:都|也)?(?:照旧|不变|保持不变|先保持|先保留|保留|不用修改|无需修改|不需要修改|暂时不改)',reason))
                if 2<=len(reason)<=512 and reason not in {'什么','是什么','啥','为什么'} and not retain_only and not re.search(r'[？?]',reason):slots['reason']=reason
    # An explicitly invalid edit invalidates the old draft rather than silently keeping its old date.
    for key,label in [('start_date','(?:开始|起始)'),('end_date','(?:结束|终止)')]:
        requested=re.search(label+r'(?:日期)?(?:改成|改为|调整为|是|为|[:：])?\s*([0-9][0-9年月日号/.-]{4,24})',message)
        if requested and key not in slots:slots[key]=''
    return slots,mentions


def ground_leave_inputs(proposed, message, *, previous=None, today=None):
    """Keep previous trusted slots, apply literal labels, reject unsupported model additions."""
    result={key:(previous or {}).get(key,'') for key in FIELDS}
    if result['leave_type'] in GENERIC_LEAVE_TYPES:result['leave_type']=''
    message=business_slot_text(message)
    literals,mentions=literal_slots(message,today=today,previous=previous);dates={x[2] for x in mentions};rejected=[]
    deferred_reason='reason' in literals and literals['reason']==''
    for key,value in proposed.items():
        if key not in FIELDS or not isinstance(value,str):continue
        value=value.strip()
        if not value:continue
        if previous and value==previous.get(key):continue
        valid=False
        if key in {'start_date','end_date'}:valid=value in dates
        elif key=='leave_type':
            valid=value not in GENERIC_LEAVE_TYPES and (value in positive_leave_types(message) if value in TYPES else value in message and
                not re.search(r"(?:不|不要|不用|(?<!假)别)(?:申请|请|休)?"+re.escape(value),message))
        elif key=='reason':valid=value in message and value not in {'请假','申请请假','准备请假'} and not deferred_reason
        if valid:result[key]=value
        else:rejected.append(key)
    result.update(literals)
    return result,{'validator':'literal-user-slots-v1','rejected_unbound_model_fields':sorted(set(rejected)),
        'literal_fields':sorted(literals),'retained_prior_fields':[k for k in FIELDS if previous and result[k]==previous.get(k) and k not in literals],
        'values_bound_to_user_text_or_prior_fields':True,'binding_scope':'Literal values and explicit calendar references; semantic intent still requires checking'}
