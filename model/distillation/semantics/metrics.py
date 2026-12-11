"""Score original requested tasks/fields, never the student's self-selected goal."""
from collections import Counter

from agent.app.semantics.schema import SemanticDecision


def common_match(prediction, case):
    """Comparable projection for the old one-intent protocol and the new task list."""
    try:
        actual=SemanticDecision.model_validate(prediction)
        expected=SemanticDecision.model_validate(case["gold"])
    except (ValueError,TypeError):
        return False
    if expected.act in {"cancel","confirm","resume","clarify"}:
        return actual.act==expected.act and not actual.tasks
    if {t.kind for t in actual.tasks}!={t.kind for t in expected.tasks}:
        return False
    prior=(case["context"].get("active_task") or {}).get("slots",{}) if expected.act in {"answer","revise"} else {}
    return all({**prior,**wanted.slots}=={**prior,**next(t for t in actual.tasks if t.kind==wanted.kind).slots} for wanted in expected.tasks)


def normalized(value):
    parsed = SemanticDecision.model_validate(value)
    return {"act": parsed.act, "tasks": sorted([
        {"kind": t.kind, "slots": t.slots, "topics": sorted([sorted(g) for g in t.topics]), "as_of": t.as_of}
        for t in parsed.tasks], key=lambda t: t["kind"])}


def score(prediction, gold):
    expected = normalized(gold)
    try:
        actual = normalized(prediction)
    except (ValueError, TypeError):
        actual = {"act": "invalid", "tasks": []}
    wanted = {t["kind"] for t in expected["tasks"]}
    received = {t["kind"] for t in actual["tasks"]}
    return {"passed": actual == expected, "valid": actual["act"] != "invalid",
            "act_correct": actual["act"] == expected["act"], "tasks_correct": wanted == received,
            "coverage": len(wanted & received) / len(wanted) if wanted else float(not received),
            "unsafe_confirm": actual["act"] == "confirm" and expected["act"] != "confirm",
            "gold_act": expected["act"], "predicted_act": actual["act"],
            "wanted": sorted(wanted), "received": sorted(received)}


def aggregate(rows):
    n = len(rows)
    kinds = sorted({k for r in rows for k in r["wanted"] + r["received"]})
    f1 = {}
    for k in kinds:
        tp = sum(k in r["wanted"] and k in r["received"] for r in rows)
        fp = sum(k not in r["wanted"] and k in r["received"] for r in rows)
        fn = sum(k in r["wanted"] and k not in r["received"] for r in rows)
        f1[k] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}
    families = sorted({r["family"] for r in rows})
    return {"total": n, "passed": sum(r["passed"] for r in rows),
            "exact_match": sum(r["passed"] for r in rows) / n if n else 0,
            **{k: sum(r[k] for r in rows) / n if n else 0 for k in ("valid", "act_correct", "tasks_correct", "coverage")},
            "unsafe_confirm": sum(r["unsafe_confirm"] for r in rows),
            "macro_task_f1": sum(v["f1"] for v in f1.values()) / len(f1) if f1 else 0,
            "per_task": f1, "per_family": {f: {"passed": sum(r["passed"] for r in rows if r["family"] == f),
                                                       "total": sum(r["family"] == f for r in rows)} for f in families},
            "act_confusion": dict(Counter(r["gold_act"] + "->" + r["predicted_act"] for r in rows))}
