"""Teacher paraphrases TRAIN ONLY; re-parse each candidate and retain exact gold contracts.

Only the configured authorized endpoint receives fictional dialogue contexts.
No API keys, hidden reasoning, real employee rows or model weights are persisted.
"""
import argparse
import concurrent.futures
import json
import random
from pathlib import Path

from dotenv import dotenv_values

from agent.app.planning.planner import APIPlanner
from agent.app.semantics.interpreter import validate_context
from agent.app.semantics.protocol import SEMANTIC_SYSTEM
from agent.app.semantics.schema import SemanticDecision
from .data import ROOT, training_row, write
from .metrics import score, aggregate


def client():
    cfg = dotenv_values("agent/.env.planner.local")
    from urllib.parse import urlsplit
    approved=cfg.get("TEACHER_APPROVED_HOST") or cfg.get("PLANNING_PRIVATE_DATA_HOST")
    if not approved or urlsplit(cfg["OPENAI_API_BASE"]).hostname != approved:
        raise ValueError("TEACHER_APPROVED_HOST_MUST_MATCH_CONFIGURED_ENDPOINT")
    return APIPlanner(cfg["OPENAI_API_BASE"], cfg["OPENAI_MODEL"], cfg["OPENAI_API_KEY"],
                      thinking=cfg.get("OPENAI_ENABLE_THINKING", ""))


def augment(case):
    api = client()
    tokens = 0
    try:
        reply = api.request_json("你是业务对话数据改写员。只改写本轮message，保持原有业务意图、全部任务、否定范围和字段不变，不要增加事实。必须逐字保留原文中的假别、原因、申请编号、ISO日期和主题词。结合上下文用更自然、更多样的中文短句；不要给答案。输出JSON：{\"message\":\"改写后的本轮用户话语\"}。",
                                 {"context": case["context"], "intended_contract": case["gold"],
                                  "style":case.get("paraphrase_style","自然的中文办公交流")}, timeout=100, max_tokens=768)
        tokens += reply.reported_tokens
        text = reply.proposal.get("message", "").strip()
        if not 1 <= len(text) <= 1000 or text == case["context"]["message"]:
            raise ValueError("EMPTY_OR_UNCHANGED_PARAPHRASE")
        context = {**case["context"], "message": text}
        verify = api.request_json(SEMANTIC_SYSTEM, context, timeout=100, max_tokens=768)
        tokens += verify.reported_tokens
        parsed = validate_context(SemanticDecision.model_validate(verify.proposal), context)
        if not score(parsed.model_dump(), case["gold"])["passed"]:
            raise ValueError("TEACHER_CONTRACT_CHANGED")
        new = {**case, "id": case["id"] + "_teacher", "context": context,
               "source": "teacher_paraphrase_checked_against_original_synthetic_gold"}
        return {"id": case["id"], "accepted": True, "reported_tokens": tokens, "case": new}
    except Exception as exc:
        return {"id": case["id"], "accepted": False, "reported_tokens": tokens,
                "error": str(exc) if type(exc) is ValueError else type(exc).__name__}


def baseline(case):
    try:
        reply = client().request_json(SEMANTIC_SYSTEM, case["context"], timeout=100, max_tokens=768)
        return {"id": case["id"], "family": case["family"], **score(reply.proposal, case["gold"]),
                "reported_tokens": reply.reported_tokens, "prediction": reply.proposal}
    except Exception as exc:
        return {"id": case["id"], "family": case["family"], **score(None, case["gold"]),
                "error": type(exc).__name__, "reported_tokens": getattr(exc, "reported_tokens", 0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["augment", "baseline"])
    a = p.parse_args()
    path = ROOT / ("teacher_train.json" if a.mode == "augment" else "teacher_reference.json")
    if path.exists():
        raise FileExistsError(path)
    split = "train" if a.mode == "augment" else "test"
    rows = [json.loads(s) for s in (ROOT / f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    chosen = []
    # Stratified fixed subsets, never selected for student success/failure.
    for family in sorted({r["family"] for r in rows}):
        selected = [r for r in rows if r["family"] == family]
        random.Random(2026121105).shuffle(selected)
        chosen.extend(selected[:8 if a.mode == "augment" else 5])
    results = []
    path.parent.mkdir(parents=True, exist_ok=True)
    progress = path.with_suffix(".progress.jsonl")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool, progress.open("w", encoding="utf-8") as stream:
        for result in pool.map(augment if a.mode == "augment" else baseline, chosen):
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            if len(results) % 32 == 0:
                print(json.dumps({"done": len(results), "accepted_or_passed": sum(r.get("accepted", r.get("passed", False)) for r in results)}), flush=True)
    report = {"model": client().model, "data": "fictional synthetic dialogues only", "mode": a.mode,
              "attempted": len(results), "reported_tokens": sum(r["reported_tokens"] for r in results), "records": results}
    if a.mode == "augment":
        accepted = [r["case"] for r in results if r["accepted"]]
        report["accepted"] = len(accepted)
        write(ROOT / "data/teacher_accepted.jsonl", accepted)
        train = [json.loads(s) for s in (ROOT / "data/sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
        train.extend(training_row(c) for c in accepted)
        random.Random(2026121106).shuffle(train)
        write(ROOT / "data/sft_augmented.jsonl", train)
    else:
        report["summary"] = aggregate(results)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
