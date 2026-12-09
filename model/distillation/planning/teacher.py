"""Collect bounded API-teacher decisions on executed synthetic states; no logit claims."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile
import threading

from dotenv import dotenv_values

from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.compact import CompactPlanner, PLAN_SYSTEM, compact_context
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.natural import GOAL_SYSTEM, NaturalGoalInterpreter
from agent.app.planning.schema import Budget, Goal
from .data import RUN, canonical, read, sha, write
from .environment import scenario_backend


def decision_matches(decision, scenario):
    if decision.action != scenario["expected_action"]: return False
    if decision.action == "update": return decision.changes == scenario["expected_changes"]
    if decision.action != "start": return True
    actual, gold = decision.goal, Goal.model_validate(scenario["goal"])
    terms = "".join(t for group in actual.evidence_requirements for t in group)
    return (actual.kind == gold.kind and actual.inputs == gold.inputs and actual.as_of == gold.as_of
            and actual.min_documents >= gold.min_documents
            and all(term in terms for group in gold.evidence_requirements for term in group))


class Recorder(CompactPlanner):
    lock = threading.Lock(); attempts = 0; tokens = 0
    def __init__(self, *a, **kw): super().__init__(*a, **kw); self.records = []
    def request_json(self, system, context, **kwargs):
        with self.lock:
            if Recorder.attempts >= 650 or Recorder.tokens >= 1500000:
                raise RuntimeError("TEACHER_EXPERIMENT_BUDGET")
            Recorder.attempts += 1
        reply = super().request_json(system, context, **kwargs)
        with self.lock: Recorder.tokens += reply.reported_tokens
        self.records.append({"system": system, "context": context, "proposal": reply.proposal,
                             "reported_tokens": reply.reported_tokens})
        return reply


def collect_one(scenario, settings, folder):
    output = folder/(scenario["id"]+".json")
    if output.exists(): return json.loads(output.read_text(encoding="utf-8"))
    planner = Recorder(settings["OPENAI_API_BASE"], settings["OPENAI_MODEL"], settings["OPENAI_API_KEY"],
                       thinking=settings.get("OPENAI_ENABLE_THINKING", ""))
    actor = UserContext(user_id="synthetic_employee", name="虚构员工", role="employee")
    record = {"id": scenario["id"], "family": scenario["family"], "goal_passed": False,
              "status": "not_run", "rows": [], "errors": []}
    try:
        active = Goal.model_validate(scenario["active_goal"]) if scenario["active_goal"] else None
        decision, used = NaturalGoalInterpreter(planner).interpret(scenario["message"], active, today=scenario["today"])
        record["goal_passed"] = decision_matches(decision, scenario)
        if record["goal_passed"]:
            record["rows"].append(planner.records[-1])
        if scenario["expected_action"] == "unsupported":
            record["status"] = "unsupported"
        else:
            # Gold user inputs are explicit task contracts. No answer/document IDs are supplied to the planner.
            goal = Goal.model_validate(scenario["goal"])
            with tempfile.TemporaryDirectory() as root, scenario_backend(root, scenario, actor) as (backend, db):
                before = db.rows()
                engine = PlanningEngine(planner, backend, FileCheckpoints(Path(root)/"checkpoints"), backend_label="synthetic_training")
                state = engine.create(goal, actor, Budget(max_tool_calls=12, max_planner_calls=5, max_replans=4, max_active_seconds=300))
                state = engine.advance(state.run_id, actor)
                assert before == db.rows() and not db.audit(), "unexpected_business_write"
                record.update(status=state.status, counters=state.counters.model_dump(), events=state.events)
                accepted = [e["proposal"] for e in state.events if e["kind"] == "plan_accepted"]
                if state.status in {"completed", "waiting_input"}:
                    from agent.app.planning.schema import Proposal
                    for r in planner.records:
                        if r["system"] == PLAN_SYSTEM and Proposal.model_validate(r["proposal"]).model_dump() in accepted:
                            record["rows"].append(r)
    except Exception as exc:
        record["errors"].append(type(exc).__name__)
    record["all_responses"] = planner.records
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return record


def main():
    p = argparse.ArgumentParser(); p.add_argument("--env", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3); a = p.parse_args()
    data = RUN/"data"; manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    for n, h in manifest["files"].items(): assert sha(data/n) == h
    settings = dotenv_values(a.env); results = []
    folder = RUN/"teacher_v2"; folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(collect_one, s, settings, folder) for s in read(data/"scenarios_train.jsonl")]
        for f in as_completed(futures):
            r = f.result(); results.append(r)
            print(canonical({"done": len(results), "total": len(futures), "id": r["id"],
                             "goal": r["goal_passed"], "status": r["status"], "rows": len(r["rows"]),
                             "api_attempts": Recorder.attempts, "reported_tokens": Recorder.tokens}), flush=True)
    rows = []
    for r in sorted(results, key=lambda x: x["id"]):
        for i, item in enumerate(r["rows"]):
            rows.append({"id": f"{r['id']}_{i}", "group_id": r["id"], "family": r["family"],
                         "messages": [{"role": "system", "content": item["system"]},
                                      {"role": "user", "content": json.dumps(item["context"], ensure_ascii=False, separators=(",", ":"))},
                                      {"role": "assistant", "content": json.dumps(item["proposal"], ensure_ascii=False, separators=(",", ":"))}],
                         "supervise_last_assistant": True, "retention_reference": False})
    write(data/"teacher_train.jsonl", rows)
    summary = {"tasks": len(results), "goal_passed": sum(r["goal_passed"] for r in results),
               "statuses": {s: sum(r["status"] == s for r in results) for s in {r["status"] for r in results}},
               "decision_rows": len(rows), "api_attempts_this_process": Recorder.attempts,
               "reported_tokens_this_process": Recorder.tokens, "teacher_train_sha256": sha(data/"teacher_train.jsonl")}
    (data/"teacher_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(canonical(summary), flush=True)

if __name__ == "__main__": main()
