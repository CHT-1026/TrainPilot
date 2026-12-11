"""Original V4 intent prompt + injection guard + source router, no business writes.

Compare the common task/slot projection, not incompatible protocol exact match.
The original recognizer has one intent, so multi-task coverage is measured as-is.
"""
import argparse
import concurrent.futures
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from agent.app.semantics.schema import SemanticDecision
from agent.app.workflows.chat_nodes.recognition import create_recognition_nodes, _looks_like_injection
from agent.app.workflows.chat_nodes.routing import create_routing_nodes
from agent.app.workflows.intent_prompt import build_intent_prompt
from .batched_model import BatchBroker
from .data import ROOT, task, decision
from .metrics import aggregate, score, common_match

TASKS = {"submit_application":"leave","query":"mine","query_pending":"pending","policy_qa":"lookup",
         "approve_application":"approve","delete_application":"withdraw","suggestion":"suggest","general_chat":"chat",
         "record_unsupported":"unsupported"}


def run(case,broker):
    context=case["context"];active=context["active_task"]
    state={"user_message":context["message"],"messages":context["history"],"conversation_context":{},"dialog_state":{},"pending_action":None}
    if active and active["kind"]=="leave":
        state["conversation_context"]["accumulated_extracted_info"]=active["slots"]
        if active.get("confirmation"):
            state["pending_action"]={"action_type":"submit_leave","draft":active["slots"],"draft_version":1}
    try:
        if _looks_like_injection(context["message"]):
            raw={"intent":"clarify","extracted_info":{}}
            requests,tokens=0,0
        else:
            prompt=build_intent_prompt(state,datetime.fromisoformat(context["today"]))
            reply=broker.request_messages("ordinary",[{"role":"user","content":prompt}],512)
            raw=reply.proposal;requests,tokens=1,reply.reported_tokens
        class LLM:
            def invoke(self,*a,**k):return SimpleNamespace(content=json.dumps(raw,ensure_ascii=False))
        state.update(create_recognition_nodes(LLM())["intent_recognition"](state))
        state.update(create_routing_nodes()["task_router"](state))
        target=state["current_task"]
        if target in {"confirm_action","cancel_action","clarify"}:
            value=decision(act={"confirm_action":"confirm","cancel_action":"cancel","clarify":"clarify"}[target])
        else:
            kind=TASKS.get(target,"chat")
            from agent.app.semantics.schema import SLOTS
            slots={k:str(v) for k,v in (state.get("extracted_info") or {}).items() if k in SLOTS.get(kind,set()) and v}
            if "decision" in slots:
                from agent.app.domain.leave.state_machine import normalize_decision
                slots["decision"]={"approved":"通过","rejected":"驳回"}.get(normalize_decision(slots["decision"]),slots["decision"])
            # Ordinary recognizer does not expose topics; common metric excludes them.
            value=decision(kind,slots,topics=[["未提取主题"]] if kind=="lookup" else [],act="chat" if kind=="chat" else "request")
        result={"id":case["id"],"family":case["family"],"prediction":value,
                **score(value,case["gold"]),"common_task_slot_match":common_match(value,case),"requests":requests,"tokens":tokens,
                "legacy_intent":state["intent"],"legacy_task":target}
    except Exception as exc:
        result={"id":case["id"],"family":case["family"],"prediction":None,**score(None,case["gold"]),
                "common_task_slot_match":False,"error":type(exc).__name__}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=ROOT/"legacy_original_prompt.json");a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    cases=[json.loads(s) for s in (ROOT/"data/test.jsonl").read_text(encoding="utf-8").splitlines()]
    broker=BatchBroker({"ordinary":"runs/frozen/student-tool-distill-v4-20261205/adapter"})
    rows=[]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for row in pool.map(lambda c:run(c,broker),cases):
                rows.append(row)
                if len(rows)%80==0:print(json.dumps({"done":len(rows),"common_match":sum(r["common_task_slot_match"] for r in rows)}),flush=True)
    finally:broker.close()
    report={"scope":"Original ordinary entry only; proper V4 prompt and production recognition/source guards, greedy batch decode. Planning entry is a different baseline.",
            "identity":broker.hashes,"total":len(rows),"common_task_slot_match":sum(r["common_task_slot_match"] for r in rows),
            "summary":aggregate(rows),"records":rows}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="records"},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
