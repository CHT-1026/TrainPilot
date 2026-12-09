"""Greedy student-only evaluation: natural goal correctness plus executed goal completion."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import time

from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.compact import CompactPlanner
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.natural import NaturalGoalInterpreter
from agent.app.planning.planner import PlannerFailure, PlannerReply
from agent.app.planning.schema import Budget, Goal
from agent.app.planning.verification import assess
from .data import RUN, canonical, read, sha
from .environment import scenario_backend
from .teacher import decision_matches


class StudentPlanner(CompactPlanner):
    def __init__(self, base, adapter):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16,
                                                   attn_implementation="sdpa").to("cuda")
        self.lm = PeftModel.from_pretrained(model, adapter).eval()
        self.adapter_hash = sha(Path(adapter)/"adapter_model.safetensors"); self.records = []
        super().__init__("http://127.0.0.1/student-only", "student-1.7b", "")
        self.adapter_name="default"

    @property
    def identity(self):
        return {**super().identity, "mode": "local_student", "adapter_sha256": self.adapter_hash,
                "context_limit": 4096, "decode": "greedy_bfloat16_base_fp32_adapter"}

    def request_json(self, system, context, *, timeout, max_tokens=None):
        import torch
        from model.serving.weights import generate
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))}]
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        limit = max_tokens or 1280
        if len(ids) + limit > 4096: raise PlannerFailure("PLANNER_CONTEXT_BUDGET", retryable=False)
        with torch.inference_mode():
            previous=self.lm.active_adapter
            try:
                self.lm.set_adapter(self.adapter_name)
                result = generate(self.lm, self.tokenizer, ids, "cuda", limit)
            finally:self.lm.set_adapter(previous)
        self.records.append({"messages": messages, **result})
        used = len(ids) + result["generated_tokens"]
        if result["stop_reason"] != "eos": raise PlannerFailure("PLANNER_TRUNCATED", reported_tokens=used)
        try:
            proposal = json.loads(result["text"])
            if not isinstance(proposal, dict): raise ValueError()
        except ValueError: raise PlannerFailure("PLANNER_INVALID_JSON", reported_tokens=used) from None
        return PlannerReply(proposal=proposal, reported_tokens=used)


def evaluate_one(planner, scenario):
    planner.records = []
    record = {"id": scenario["id"], "family": scenario["family"], "passed": False,
              "goal_passed": False, "status": "not_run"}
    actor = UserContext(user_id="synthetic_employee", name="虚构员工", role="employee")
    try:
        active = Goal.model_validate(scenario["active_goal"]) if scenario["active_goal"] else None
        decision, used = NaturalGoalInterpreter(planner).interpret(scenario["message"], active, today=scenario["today"])
        record["decision"] = decision.model_dump()
        record["goal_passed"] = decision_matches(decision, scenario)
        if not record["goal_passed"]:
            record["status"] = "goal_mismatch"
        elif decision.action == "unsupported":
            record.update(status="unsupported", passed=True)
        else:
            goal = decision.goal or active
            if decision.action == "update":
                goal = Goal.model_validate({**goal.model_dump(), "inputs": {**goal.inputs.model_dump(), **decision.changes}})
            with tempfile.TemporaryDirectory() as root, scenario_backend(root, scenario, actor) as (backend, db):
                before = db.rows()
                engine = PlanningEngine(planner, backend, FileCheckpoints(Path(root)/"checkpoints"), backend_label="student_evaluation")
                state = engine.create(goal, actor, Budget(max_tool_calls=12, max_planner_calls=4, max_replans=3, max_active_seconds=300))
                state = engine.advance(state.run_id, actor)
                # Acceptance uses the frozen user goal, never only the model's self-selected requirements.
                gold_state = state.model_copy(deep=True); gold_state.goal = Goal.model_validate(scenario["goal"])
                checks = assess(gold_state)
                expected = "waiting_input" if scenario["family"] == "missing" else "completed"
                accepted = state.status == expected and (expected == "waiting_input" or all(checks.values()))
                record.update(status=state.status, passed=accepted, checks=checks,
                              counters=state.counters.model_dump(), events=state.events,
                              no_business_writes=before == db.rows() and not db.audit())
                assert record["no_business_writes"]
    except Exception as exc:
        record.update(status=getattr(exc, "code", type(exc).__name__), error_type=type(exc).__name__)
    record["responses"] = planner.records
    return record


def main():
    p=argparse.ArgumentParser(); p.add_argument("--base", default="runs/distill_fullsft_base")
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter"); source.add_argument("--llm-env", type=Path, help="API reference, kept separate from student results")
    p.add_argument("--business-adapter", help="Explicit task-routed comparison, on the same base")
    p.add_argument("--tasks-file", type=Path)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--limit", type=int, default=0); p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError("evaluation_already_exists")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    task_file=a.tasks_file or RUN/"data"/f"scenarios_{a.split}.jsonl"; rows=read(task_file)
    manifest_name="routing_manifest.json" if a.tasks_file else "manifest.json"
    manifest=json.loads((task_file.parent/manifest_name).read_text(encoding="utf-8"))
    assert sha(task_file)==manifest["files"][task_file.name]
    if a.limit: rows=rows[:a.limit]
    if a.llm_env:
        from dotenv import dotenv_values
        from .teacher import Recorder
        profile=dotenv_values(a.llm_env)
        planner=Recorder(profile["OPENAI_API_BASE"],profile["OPENAI_MODEL"],profile["OPENAI_API_KEY"],
                         thinking=profile.get("OPENAI_ENABLE_THINKING", ""))
    else:
        planner=StudentPlanner(a.base, a.adapter)
        if a.business_adapter:
            import copy
            from agent.app.planning.model_router import TaskRoutedPlanner
            business=copy.copy(planner)
            planner.lm.load_adapter(a.business_adapter,adapter_name="business",is_trainable=False)
            planner.lm.set_adapter("default");planner.lm.eval()
            business.adapter_name="business";business.records=[]
            business.adapter_hash=sha(Path(a.business_adapter)/"adapter_model.safetensors")
            planner=TaskRoutedPlanner(planner,business)
    results=[]; start=time.monotonic()
    journal=a.output.with_suffix(".episodes.jsonl")
    if journal.exists(): raise FileExistsError("evaluation_journal_already_exists")
    for task in rows:
        r=evaluate_one(planner, task); results.append(r)
        with journal.open("a", encoding="utf-8") as f: f.write(canonical(r)+"\n")
        print(canonical({"done":len(results),"total":len(rows),"id":r["id"],"status":r["status"],
                         "passed":sum(x["passed"] for x in results)}),flush=True)
    groups=defaultdict(lambda:{"passed":0,"total":0,"goal_passed":0})
    for r in results:
        g=groups[r["family"]];g["total"]+=1;g["passed"]+=int(r["passed"]);g["goal_passed"]+=int(r["goal_passed"])
    report={"planner":planner.identity,"task_sha256":sha(task_file),"split":a.split,"total":len(results),
            "passed":sum(x["passed"] for x in results),"goal_passed":sum(x["goal_passed"] for x in results),
            "by_family":dict(groups),"statuses":dict(Counter(x["status"] for x in results)),
            "seconds":time.monotonic()-start,"records":results,
            "scope":"Frozen fictional planning tasks; goal and actual observations checked against independent contracts; not general semantic accuracy."}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(canonical({k:v for k,v in report.items() if k!="records"}),flush=True)

if __name__=="__main__":main()
