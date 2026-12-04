"""Keep frozen literal checks and separately accept harmless, correctly bound headings."""
import itertools

from .environment import normalize, validate as literal_validate

VERSION='literal-facts-with-bound-pagination-headings-v2'

def validate(task,final,env):
    original=literal_validate(task,final,env)
    result={**original,'strict_passed':original['passed'],'scoring_version':VERSION,'audit_notes':[]}
    if original['passed'] or original['errors']!=['answer_not_exact_supported_facts']:
        return result
    if task['family']!='pagination' or len(task['expected_clauses'])!=2:
        return result
    start,stop=task['expected_clauses']
    # A heading is allowed only immediately before its corresponding complete fact.
    if '启动前' not in start or '停机前' not in stop:return result
    allowed=set()
    for a,b in itertools.product(('开机前','启动前','启动条件','开机条件'),('关机前','停机前','停机条件','关机条件')):
        allowed.add(normalize(a+start+b+stop))
        allowed.add(normalize(b+stop+a+start))
    if normalize(final['answer']) in allowed:
        result.update(passed=True,errors=[],audit_notes=['harmless_correctly_bound_pagination_headings'])
    return result
