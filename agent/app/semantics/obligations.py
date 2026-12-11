"""Precision obligations from user clauses, independent of a model's task list.

These checks recover only a closed combination of explicit document lookup and
an own leave-draft request. Unknown extra operations must remain unresolved.
"""
import re

from agent.app.planning.input_grounding import ground_leave_inputs,positive_leave_types


def unquoted(text):
    return re.sub(r'“[^”]*”|「[^」]*」|《[^》]*》|"[^"\n]*"|‘[^’]*’', '',text)


def clauses(text):
    return [p.strip() for p in re.split(r'[，,；;。\n]|并且|同时|然后|顺便',unquoted(text)) if p.strip()]


def text_operation(text):
    return bool(re.search(r'翻译|改写|润色|复述|引用|造句|他说|她说',text))


def personal_leave_request(text):
    if text_operation(text):return False
    kind=r'(?:年假|病假|事假|婚假|产假|丧假|假)'
    verb=r'(?:请|休)(?:一?个|一天|几天|半天|[两三四五六七八九十\d]+天)?'+kind+r'(?!的?(?:制度|规定|政策|流程|理由|原因|事由))'
    day=r'(?:明天|后天|今天|下周[一二三四五六日天]|20\d{2}[-/.]\d{1,2}[-/.]\d{1,2})'
    for part in clauses(text):
        if re.search(r'(?:不想|不打算|不要|不用|不需要|别)(?:再)?(?:申请|请|休)|怎么|如何|怎样|需要什么|哪些材料|能请几天|可以请几天|能否请|能不能请|他人|同事|别人',part):continue
        if re.search(r'我(?:想|要|需要|打算|准备|计划)?(?:'+day+r')?(?:想|要|需要)?'+verb,part):return True
        if re.search(day+r'(?:我)?(?:想|要|需要)?'+verb,part):return True
    return False


def lookup_topics(text):
    if text_operation(text):return []
    topics=[]
    for part in clauses(text):
        if re.search(r'原因|理由|事由|因为|由于|为了|(?:不|不用|不要|别)(?:再)?查',part):continue
        if not re.search(r'查(?:询|阅|看)?|检索|阅读|翻阅|先读|找(?:一下|出)?',part):continue
        if re.search(r'公司(?:的)?简介',part):
            if ['公司简介'] not in topics:topics.append(['公司简介'])
        if re.search(r'制度|规定|政策|条款|原文|正文',part):
            for typ in positive_leave_types(part):
                if [typ] not in topics:topics.append([typ])
    return topics


def compound_request_recovery(context,candidate):
    """Complete a fully covered literal combination after bounded model rejection."""
    if context.get('active_task'):return None
    text=context['message'];topics=lookup_topics(text)
    from .interpreter import explicit_leave_obligation
    if len(text)>600 or not topics or not explicit_leave_obligation(text):return None
    if re.search(r'他人|同事|别人|审批|撤销|删除|报销|余额|考勤|发邮件|发送|外网|或者|还是',unquoted(text)):return None
    wants_mine=False
    for part in clauses(text):
        if lookup_topics(part) or personal_leave_request(part) or explicit_leave_obligation(part):continue
        if re.search(r'原因|理由|事由|因为|由于|为了|开始|结束|起始|终止|假别|请假类型',part):continue
        if re.fullmatch(r'(?:能|可以)?(?:给我|帮我|请给我).{0,6}请假(?:申请)?(?:模板|草稿)(?:吗|么|吧)?[？?]?',part):continue
        if re.fullmatch(r'(?:请|先)?(?:查(?:询|看)?|看看)(?:一下)?(?:我|本人|我自己)(?:的)?(?:已有|已提交的|提交过的)?(?:请假)?申请(?:记录|列表)?',part):
            wants_mine=True;continue
        return None
    if candidate is not None:
        kinds={t.kind for t in candidate.tasks}
        if not kinds<={'lookup','leave','mine'} or candidate.act!='request':return None
        for task in candidate.tasks:
            if task.kind=='lookup' and any(group not in topics for group in task.topics):return None
            if task.kind=='mine' and not wants_mine:return None
    proposed=next((t.slots for t in candidate.tasks if t.kind=='leave'),{}) if candidate else {}
    fields,_=ground_leave_inputs(proposed,text,today=context.get('today'))
    from .schema import SemanticDecision
    tasks=[{'kind':'lookup','topics':topics}]
    if wants_mine:tasks.append({'kind':'mine'})
    tasks.append({'kind':'leave','slots':{k:v for k,v in fields.items() if v}})
    return SemanticDecision.model_validate({'act':'request','tasks':tasks,'question':''})
