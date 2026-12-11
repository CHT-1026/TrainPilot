"""Retrospective production-guard replay; raw held-out model score is immutable.

First predictions come from the frozen primary test. Retry only when program
contract checks fail, never because the gold label disagrees. No training or
checkpoint selection uses these repairs. This is not a fresh blind test.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

from agent.app.planning.planner import PlannerReply
from agent.app.semantics.interpreter import SemanticInterpreter
from .batched_model import BatchBroker
from .data import ROOT
from .metrics import score,aggregate,common_match


class ReplayClient:
    def __init__(self,first,broker):self.first,self.broker,self.calls=first,broker,0
    def request_json(self,system,context,*,timeout,max_tokens):
        self.calls+=1
        if self.calls==1:
            return PlannerReply(self.first["prediction"] or {},self.first["prompt_tokens"]+self.first["completion_tokens"])
        return self.broker.request("semantic",system,context,max_tokens)


def main():
    p=argparse.ArgumentParser();p.add_argument("--adapter",required=True);p.add_argument("--output",type=Path,default=ROOT/"guarded.json");a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    primary=json.loads((ROOT/"test.json").read_text());raw={r["id"]:r for r in primary["records"]}
    cases=[json.loads(s) for s in (ROOT/"data/test.jsonl").read_text(encoding="utf-8").splitlines()]
    broker=BatchBroker({"semantic":a.adapter})
    assert broker.hashes["semantic"]==primary["adapter_sha256"]
    def run(case):
        client=ReplayClient(raw[case["id"]],broker)
        try:
            parsed,usage=SemanticInterpreter(client).interpret(case["context"])
            prediction=parsed.model_dump();error=None
        except Exception as exc:
            prediction=None;usage={"requests":client.calls};error=getattr(exc,"code",type(exc).__name__)
        return {"id":case["id"],"family":case["family"],**score(prediction,case["gold"]),
                "common_task_slot_match":common_match(prediction,case),"requests":client.calls,"error":error,"prediction":prediction,
                "source":usage.get("source","model")}
    records=[]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for row in pool.map(run,cases):
                records.append(row)
                if len(records)%160==0:print(json.dumps({"done":len(records),"passed":sum(r["passed"] for r in records)}),flush=True)
    finally:broker.close()
    report={"scope":__doc__,"summary":aggregate(records),"common_task_slot_match":sum(r["common_task_slot_match"] for r in records),
            "extra_retry_requests":sum(r["requests"]-1 for r in records),"adapter_sha256":broker.hashes["semantic"],"records":records}
    report["program_literal_fallbacks"]=sum(r["source"].startswith("program_literal") for r in records)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="records"},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
