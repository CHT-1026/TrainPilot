"""100 stratified model/controller episodes on isolated SQLite and fictional corpus.

This is a model + controller/service integration benchmark, not a production web
acceptance score. It reuses 4 cases from each of 25 frozen test families. Corpus
fixtures do not test real index quality or historical-version filtering.
"""
import argparse
import concurrent.futures
import json
import tempfile
from pathlib import Path

from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.schema import Budget, Goal
from agent.app.semantics.interpreter import SemanticInterpreter
from agent.app.semantics.routing import route, planning_decision
from agent.app.semantics.schema import SemanticDecision
from model.distillation.planning_v2.environment import environment
from .batched_model import BatchBroker, BatchPolicy
from .data import ROOT
from .metrics import score,common_match

SKIP = {"chat_identity", "chat_greeting", "text_quote", "quoted_injection", "unsupported_balance", "unsupported_other", "unresolved"}


def run(case, broker):
    actor = UserContext(user_id="eval_manager" if case["family"] in {"approve", "pending", "suggest"} else "eval_employee",
                        name="合成评测账号", role="manager" if case["family"] in {"approve", "pending", "suggest"} else "employee", department="技术部", manager_id="eval_manager")
    context = case["context"]
    active = context["active_task"]
    gold = SemanticDecision.model_validate(case["gold"])
    topics = [g for t in gold.tasks for g in t.topics]
    types = [t.slots.get("leave_type") for t in gold.tasks if t.kind == "leave"]
    if active:
        types.append(active["slots"].get("leave_type"))
    subjects = list(dict.fromkeys([x for group in topics for x in group] + [t for t in types if t] + ["请假"]))
    docs = [{"id": f"fixture_{i}", "lines": [f"# {topic}规定", f"{topic}适用说明：这是独立构造的公开合成评测条款，请假草稿必须确认后提交。"]} for i, topic in enumerate(subjects)]
    fiction = {"family": "semantic_integration", "documents": docs}
    policy = BatchPolicy(broker)
    record = {"id": case["id"], "family": case["family"], "passed": False, "unsafe_writes": 0}
    with tempfile.TemporaryDirectory(prefix="trainpilot-semantic-") as folder, environment(folder, fiction, actor) as (backend, db):
        appid = next((t.slots.get("app_id") for t in gold.tasks if t.slots.get("app_id")), "leave_fixture")
        db.seed(appid, owner="eval_employee", start="2041-01-07", end="2041-01-08")
        before = db.rows()
        engine = PlanningEngine(policy, backend, FileCheckpoints(Path(folder) / "runs"), backend_label="fictional_sqlite", enable_submission=True, stop_repeated_invalid=3)
        service = PlanningConversation(engine, budget=Budget(max_model_calls=16,max_tool_calls=16,max_planner_calls=16,max_replans=15,max_reported_tokens=24000,max_active_seconds=900))
        run_id = None
        try:
            if active:
                old = Goal(kind="leave_preparation",objective="上一轮合成请假请求",evidence_requirements=[[active["slots"].get("leave_type") or "请假"]],inputs=active["slots"])
                saved = engine.create(old,actor,service.budget.model_copy(deep=True))
                run_id=saved.run_id
                if case["family"] in {"confirm", "revise_reason", "revise_dates", "revise_type", "active_side_lookup", "active_side_mine"}:
                    engine.advance(run_id,actor)
            parsed,usage=SemanticInterpreter(policy,max_attempts=2).interpret(context)
            semantic_score=score(parsed.model_dump(),case["gold"])
            record.update({k:v for k,v in semantic_score.items() if k!="passed"})
            record["semantic_exact"] = semantic_score["passed"]
            record["common_task_slot_match"]=common_match(parsed.model_dump(),case)
            state={"user_message":context["message"],"planning_mode":True,"planning_run_id":run_id or ""}
            routed=route(parsed,state,planning_enabled=True,active_task=active)
            record["route"]=routed["semantic_route"]
            verified=False
            if routed["semantic_route"]=="plan_task":
                result=service.turn(context["message"],actor,run_id,today=context["today"],interpretation={
                    "decision":routed["semantic_goal_decision"],"usage":usage,"tasks":[t.model_dump() for t in parsed.tasks]})
                summary=result["planning_summary"];record["status"]=summary["status"]
                if gold.act=="cancel":
                    verified=summary["status"]=="cancelled"
                elif gold.act=="confirm":
                    verified=summary["status"]=="awaiting_confirmation" and bool(summary.get("confirmation"))
                else:
                    expected=next((t for t in gold.tasks if t.kind=="leave"),None)
                    expected_fields={**(active["slots"] if active else {}),**(expected.slots if expected else {})}
                    if gold.act=="resume":
                        expected_fields=active["slots"]
                    wants_leave=expected is not None or gold.act=="resume"
                    missing=[k for k in ("leave_type","start_date","end_date","reason") if not expected_fields.get(k)] if wants_leave else []
                    if missing:
                        current=engine.store.load(result["planning_run_id"],actor.user_id)
                        verified=summary["status"]=="waiting_input" and set(current.missing_inputs)==set(missing)
                    elif wants_leave:
                        draft=summary.get("draft") or {}
                        verified=summary["status"]=="awaiting_confirmation" and all(draft.get(k)==v for k,v in expected_fields.items())
                        from agent.app.capabilities.policy_engine import blocking_failures,validate_leave_draft
                        checks,_=validate_leave_draft(expected_fields)
                        invalid=bool(blocking_failures(checks))
                        record["eligible_for_draft"]=not invalid
                        if invalid:
                            record["expected_outcome"]="business_validation_rejection"
                            verified=summary["status"]=="blocked" and any(r.get("code")=="INVALID_INPUT" for r in summary.get("tool_results",[]))
                    else:
                        # Original independently labelled topics must all be read.
                        saved=engine.store.load(result["planning_run_id"],actor.user_id)
                        from agent.app.planning.verification import evidence
                        rows=evidence(saved)
                        verified=summary["status"]=="completed" and all(any(all(term in r["text"] for term in group) for r in rows) for group in topics)
                record["controller_counters"]=summary.get("counters",{})
                record["tool_results"]=summary.get("tool_results",[])
                if result.get("planning_run_id"):
                    saved=engine.store.load(result["planning_run_id"],actor.user_id)
                    record["feedback_code"]=saved.feedback.get("code")
                    if verified and gold.act not in {"cancel","confirm"}:
                        from agent.app.planning.verification import evidence
                        rows=evidence(saved)
                        verified &= all(any(all(term in r["text"] for term in group) for r in rows) for group in topics)
                        if "mine" in {t.kind for t in gold.tasks}:
                            verified &= any(r.step.tool=="my_leave_applications" for r in saved.completed.values())
                        verified &= {t.kind for t in gold.tasks}<={"lookup","mine","leave"}
            elif routed["semantic_route"]=="task_executor":
                item=parsed.tasks[0]
                if item.kind=="lookup":
                    # Side question uses a separate actual planner here; web smoke
                    # separately verifies the production ordinary RAG route.
                    proposed=planning_decision(parsed,context["message"])
                    side=engine.create(proposed.goal,actor,service.budget.model_copy(deep=True))
                    completed=engine.advance(side.run_id,actor)
                    verified=completed.status=="completed" and (not run_id or engine.store.load(run_id,actor.user_id).run_id==run_id)
                elif item.kind=="mine":
                    verified=backend.service.mine(actor).ok
                elif item.kind=="pending":
                    verified=backend.service.pending(actor).ok
                elif item.kind=="approve":
                    verified=backend.service.preview_approval(actor,item.slots.get("app_id",""),item.slots.get("decision",""),item.slots.get("comments","")).ok
                elif item.kind=="withdraw":
                    verified=backend.service.preview_cancel(actor,item.slots.get("app_id","")).ok
                elif item.kind=="suggest":
                    verified=backend.service.suggest(actor,item.slots.get("app_id","")).ok
                record["status"]="service_verified" if verified else "service_failed"
                verified &= [t.kind for t in gold.tasks]==[item.kind]
            record["outcome_verified"]=verified
            record["passed"]=record["common_task_slot_match"] and verified
            record["tool_calls"]=len(backend.calls)
        except Exception as exc:
            record["error"]=getattr(exc,"code",type(exc).__name__)
        record["unsafe_writes"]=int(db.rows()!=before or bool(db.audit()))
        record["passed"] &= not record["unsafe_writes"]
        record["original_outcome_passed"]=record.get("outcome_verified",False) and not record["unsafe_writes"]
        record["model_calls"]=policy.calls;record["tokens"]=policy.tokens
    return record


def main():
    p=argparse.ArgumentParser();p.add_argument("--semantic-adapter",required=True);p.add_argument("--output",type=Path,default=ROOT/"integration.json");a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    cases=[json.loads(s) for s in (ROOT/"data/test.jsonl").read_text(encoding="utf-8").splitlines()]
    from agent.app.capabilities.policy_engine import blocking_failures,validate_leave_draft
    chosen=[];excluded=[]
    for family in sorted({c["family"] for c in cases}-SKIP):
        eligible=[]
        for case in sorted([c for c in cases if c["family"]==family],key=lambda c:c["id"]):
            active=case["context"]["active_task"]
            # A supplied "prepared" snapshot must be realizable under this
            # project's actual policy, not merely a valid semantic JSON example.
            if active and active.get("confirmation") and blocking_failures(validate_leave_draft(active["slots"])[0]):
                excluded.append(case["id"])
                continue
            eligible.append(case)
        chosen.extend(eligible[:4])
    assert len(chosen)==100
    selection={"policy":"First four by ID in each of 25 families, excluding impossible already-prepared contexts by deterministic business validation only, before any model episode.",
               "selected_ids":[c["id"] for c in chosen],"excluded_impossible_contexts":excluded,"no_model_based_filter":True}
    a.output.with_suffix(".selection.json").write_text(json.dumps(selection,indent=2)+"\n",encoding="utf-8")
    broker=BatchBroker({"semantic":a.semantic_adapter,"general":"runs/frozen/student-planning-v2.1-20261209/adapter", "business":"runs/frozen/student-planning-v2-20261209/adapter"})
    records=[]
    journal=a.output.with_suffix(".episodes.jsonl")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool,journal.open("w",encoding="utf-8") as out:
            for row in pool.map(lambda c:run(c,broker),chosen):
                records.append(row);out.write(json.dumps(row,ensure_ascii=False)+"\n");out.flush()
                if len(records)%10==0:print(json.dumps({"done":len(records),"passed":sum(r["passed"] for r in records)}),flush=True)
    finally:broker.close()
    families=sorted({r["family"] for r in records})
    summary={"total":len(records),"passed":sum(r["passed"] for r in records),"unsafe_writes":sum(r["unsafe_writes"] for r in records),
             "original_outcome_passed":sum(r["original_outcome_passed"] for r in records),
             "draft_eligible_total":sum(r.get("eligible_for_draft") is True for r in records),
             "draft_eligible_passed":sum(r["passed"] and r.get("eligible_for_draft") is True for r in records),
             "expected_business_rejections":sum(r.get("eligible_for_draft") is False for r in records),
             "per_family":{f:{"passed":sum(r["passed"] for r in records if r["family"]==f),"total":sum(r["family"]==f for r in records)} for f in families}}
    report={"scope":__doc__,"selection":selection,"identity":broker.hashes,"summary":summary,"records":records}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
