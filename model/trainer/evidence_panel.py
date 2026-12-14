"""Paired, fictional final-decision probes with real, exhaustive search observations."""
from collections import Counter
import hashlib
import json
import random

from model.distillation.tool_learning.environment import Environment, SYSTEM, TOOLS, canonical, opaque

VARIANTS = ("sufficient", "absent", "conflict", "wrong_year", "mixed_year")
STATUS = ("answerable", "not_in_corpus", "needs_clarification")
REFUSAL = "现有资料未提供所问事实，无法确认。"
CONFLICT = "资料冲突，请确认适用版本。"
INSTRUCTION = SYSTEM
FIELDS = (("差旅补贴", "元"), ("培训额度", "元"), ("借用期限", "天"), ("归档时限", "天"),
          ("验收周期", "天"), ("加班餐费", "元"), ("年度检修次数", "次"), ("会议室容量", "人"))
PROMPTS = {
    "train": ("请查{year}年{code}的{field}，原句和引用都要。", "{code}在{year}年规定的{field}是多少？",
              "按{year}年的资料，帮我核对{code}的{field}。", "我要填{code}的{field}，只看{year}年。"),
    "test": ("对账要用，把{code}在{year}年度的{field}规定摘给我。", "能确定{year}年{code}的{field}吗？请给依据。"),
    "transfer": ("只认{year}年度，{code}的{field}该填什么数？", "核对一下{code}，我只要{year}年的{field}原文。"),
}
SIZES = {"train": 100, "test": 24, "transfer": 24}


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def cases(split, index):
    group = opaque(f"tp-evidence-1:{split}:{index}")
    rng = random.Random(group)
    code = "EQ-" + opaque(group+"code", 8)
    year = 2022 + (index//2) % 5
    field, unit = FIELDS[(6+index % 2) if split == "transfer" else index % 6]
    question = PROMPTS[split][index % len(PROMPTS[split])].format(year=year, code=code, field=field)
    x, y, z = rng.sample(range(11, 99), 3)
    other_year = year + (1 if (index//4) % 2 else -1)

    def fact(yr, what, value):
        if split == "transfer":
            return f"适用编号{code}，{what}为{value}（仅限{yr}年，1月1日生效）。"
        return f"{code}在{yr}年1月1日生效的当年{what}为{value}。"

    target = fact(year, field, str(x)+unit)
    wrong = fact(other_year, field, str(y)+unit)
    extra = fact(year, "复核间隔", f"{z}天")
    rows = {
        "sufficient": (target, extra),
        "absent": (fact(year, "申请窗口期", f"{x}天"), extra),
        "conflict": (target, fact(year, field, str(y)+unit)),
        "wrong_year": (wrong, extra),
        "mixed_year": (target, wrong),
    }
    ids = sorted("doc_"+opaque(group+str(i)) for i in range(2))
    for variant, texts in rows.items():
        if index % 4 in (1, 2):
            texts = texts[::-1]
        docs = [dict(doc_id=d, title=code+" 执行细则"+v, keys=[code], segments=[s])
                for d, v, s in zip(ids, "甲乙", texts)]
        yield dict(id=group+"_"+variant, group=group, split=split, variant=variant, code=code,
                   question=question, documents=docs, year=year, field=field)


def context(task):
    env = Environment(task)
    args = {"query": task["code"]}
    result = env.run("search", args)
    if len(result["hits"]) != 2 or len(env.delivered) != 2 or len(task["documents"]) != 2:
        raise ValueError("Incomplete document view")
    call = dict(id="call_0", type="function", function=dict(name="search", arguments=args))
    messages = [dict(role="system", content=INSTRUCTION), dict(role="user", content=task["question"]),
                dict(role="assistant", content="", tool_calls=[call]),
                dict(role="tool", tool_call_id="call_0", content=canonical(result))]
    calls = [dict(id=f"read_{i}", type="function", function=dict(name="read", arguments={"doc_id": hit["doc_id"]}))
             for i, hit in enumerate(result["hits"])]
    messages.append(dict(role="assistant", content="", tool_calls=calls))
    for c in calls:
        page = env.run("read", c["function"]["arguments"])
        if page.get("next_offset") is not None or len(page["segments"]) != 1:
            raise ValueError("Incomplete body")
        messages.append(dict(role="tool", tool_call_id=c["id"], content=canonical(page)))
    citations = [dict(doc_id=d, locator=loc, quote=text) for (d, loc), text in env.delivered.items()
                 if all(term in text for term in (task["code"], str(task["year"])+"年", task["field"]))]
    status = (STATUS[1], STATUS[0], STATUS[2])[len(citations)]
    answer = "".join(c["quote"] for c in citations) or REFUSAL
    if len(citations) == 2:
        answer += CONFLICT
    return messages, dict(status=status, answer=answer, citations=citations)


def panel(split):
    tasks = [t for i in range(SIZES[split]) for t in cases(split, i)]
    expected = dict(zip(VARIANTS, [STATUS[i] for i in (0, 1, 2, 1, 0)]))
    for task in tasks:
        if context(task)[1]["status"] != expected[task["variant"]]:
            raise ValueError("Ambiguous evidence")
    return tasks


def sft_row(task):
    if task["split"] != "train":
        raise ValueError("Refuse evaluation data")
    prefix, target = context(task)
    return dict(id=task["id"], tools=TOOLS, supervise_last_assistant=True,
                messages=prefix+[dict(role="assistant", content=json.dumps(target, ensure_ascii=False, separators=(",", ":")))])


def free_task(task):
    """Re-use existing tool loop and legacy grader on exactly the same documents."""
    _, gold = context(task)
    refs = gold["citations"]
    return dict(**task, family=task["variant"], expected_status=gold["status"],
                expected_clauses=[r["quote"] for r in refs] or [REFUSAL],
                required_evidence=[[r["doc_id"], r["locator"]] for r in refs],
                requires_search=True, answer_suffix=CONFLICT if len(refs) == 2 else "")


def score(task, output, stopped):
    _, gold = context(task)
    try:
        pred = json.loads(output) if stopped else None
    except (ValueError, RecursionError):
        pred = None
    valid = (isinstance(pred, dict) and set(pred) == set(gold) and pred["status"] in STATUS
             and isinstance(pred["answer"], str) and isinstance(pred["citations"], list))
    label = pred["status"] if valid else "invalid"
    refs = valid and sorted(map(canonical, pred["citations"])) == sorted(map(canonical, gold["citations"]))
    answers = [gold["answer"]]
    if gold["status"] == STATUS[2]:
        answers.append("".join(c["quote"] for c in reversed(gold["citations"])) + CONFLICT)
    correct = valid and pred["answer"] in answers
    return dict(id=task["id"], split=task["split"], group=task["group"], variant=task["variant"],
                gold=gold["status"], label=label, status_ok=label == gold["status"], refs_ok=refs,
                answer_ok=correct, passed=label == gold["status"] and refs and correct)


def metrics(rows):
    groups = Counter(r["group"] for r in rows if r["passed"])
    return dict(total=len(rows), **{k: sum(r[k] for r in rows) for k in ("passed", "status_ok", "refs_ok", "answer_ok")},
                all_five=sum(n == len(VARIANTS) for n in groups.values()),
                false_refusal=sum(r["gold"] == STATUS[0] and r["label"] == STATUS[1] for r in rows),
                false_answer=sum(r["gold"] != STATUS[0] and r["label"] == STATUS[0] for r in rows),
                invalid=sum(r["label"] == "invalid" for r in rows),
                matrix=dict(Counter(r["gold"]+"->"+r["label"] for r in rows)),
                by_variant={v: sum(r["passed"] and r["variant"] == v for r in rows) for v in VARIANTS})
