"""Run and resume M1 without changing the live web model or business chat graph."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", type=Path, help="Trusted goal contract JSON; needed for a new run")
    parser.add_argument("--message", help="Natural-language goal or update, interpreted by the selected model")
    parser.add_argument("--compact", action="store_true", help="Use the compact planner shared with student distillation")
    parser.add_argument("--resume", help="Resume an existing run ID")
    parser.add_argument("--inputs", type=Path, help="User-provided leave input updates; invalidates old artifacts")
    parser.add_argument("--backend", choices=["sandbox", "real"], default="sandbox")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/planning_m1"))
    parser.add_argument("--user", help="Existing username for real backend; sandbox defaults to eval_employee")
    parser.add_argument("--scripted-plan", type=Path, help="Explicit offline control; not model-generated planning")
    parser.add_argument("--llm-env", type=Path, help="Private API profile; only model configuration is read")
    parser.add_argument("--private-data-host", help="Explicitly authorized API hostname for real-backend observations")
    parser.add_argument("--max-tool-calls", type=int, default=16)
    parser.add_argument("--max-planner-calls", type=int, default=5)
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=180)
    args = parser.parse_args()
    if (args.goal and (args.resume or args.message)) or not (args.goal or args.resume or args.message):
        parser.error("Specify --goal, --resume, or --message (optionally with --resume)")
    if args.message and (args.scripted_plan or args.inputs):
        parser.error("--message uses model interpretation; cannot combine with scripted plan or JSON input edits")
    if args.inputs and not args.resume:
        parser.error("--inputs requires --resume")
    if args.backend == "real" and not args.scripted_plan and not args.private_data_host:
        parser.error("Real-data API planning requires an explicitly authorized --private-data-host")
    from dotenv import dotenv_values, load_dotenv
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env.local", override=True)
    from agent.app.domain.user.models import UserContext
    from .backend import RuntimeBackend
    from .checkpoint import FileCheckpoints
    from .engine import PlanningEngine
    from .planner import APIPlanner, ScriptedPlanner
    from .schema import Budget, Goal
    from .verification import evidence
    if args.backend == "real":
        if not args.user:
            parser.error("--backend real requires an existing --user")
        from agent.app.services.user_service import get_user_by_username
        user = get_user_by_username(args.user)
        if not user:
            parser.error("User does not exist")
        actor = UserContext.from_dict(user)
        context = nullcontext((RuntimeBackend(), None))
    else:
        from .sandbox import sandbox_backend
        actor = UserContext(user_id=args.user or "eval_employee", name="隔离测试员工", role="employee")
        context = sandbox_backend(args.runs_dir, actor)
    if args.scripted_plan:
        planner = ScriptedPlanner(json.loads(args.scripted_plan.read_text(encoding="utf-8")))
    else:
        from agent.app.core.config import get_settings
        settings = get_settings()
        values = dotenv_values(args.llm_env) if args.llm_env else {}
        endpoint = values.get("OPENAI_API_BASE") or settings.openai_api_base
        model = values.get("OPENAI_MODEL") or settings.openai_model
        key = values.get("OPENAI_API_KEY") or settings.openai_api_key
        thinking = values.get("OPENAI_ENABLE_THINKING", settings.openai_enable_thinking)
        if not endpoint or not key:
            parser.error("An API endpoint and key are required; keep credentials in the private env file")
        from .compact import CompactPlanner
        factory = CompactPlanner if args.compact or args.message else APIPlanner
        planner = factory(endpoint, model, key, thinking=thinking)
    private_endpoint = None
    if args.private_data_host:
        if args.scripted_plan or args.backend != "real":
            parser.error("--private-data-host is only for real-backend API planning")
        if (urlsplit(planner.base_url).hostname or "").lower() != args.private_data_host.lower():
            parser.error("Configured API host does not match the authorized host")
        private_endpoint = planner.identity["endpoint_sha256"]
    store = FileCheckpoints(args.runs_dir)
    with context as (backend, database):
        before = database.rows() if database else None
        engine = PlanningEngine(planner, backend, store, backend_label=args.backend,
                                private_endpoint_sha256=private_endpoint)
        if args.message:
            from .conversation import PlanningConversation
            result = PlanningConversation(engine, budget=Budget(max_tool_calls=args.max_tool_calls,
                max_planner_calls=args.max_planner_calls, max_replans=args.max_replans,
                max_active_seconds=args.max_seconds)).turn(args.message, actor, args.resume)
            if database:
                assert before == database.rows(), "Planning must not modify application records"
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            return 0 if result["planning_summary"]["status"] in {"completed", "waiting_input", "cancelled", "unsupported"} else 2
        if args.resume:
            state = store.load(args.resume, actor.user_id)
            if args.inputs:
                state = engine.update_inputs(state.run_id, actor,
                    json.loads(args.inputs.read_text(encoding="utf-8")), expected_revision=state.input_revision)
        else:
            goal = Goal.model_validate_json(args.goal.read_text(encoding="utf-8"))
            state = engine.create(goal, actor, Budget(max_tool_calls=args.max_tool_calls,
                max_planner_calls=args.max_planner_calls, max_replans=args.max_replans,
                max_active_seconds=args.max_seconds))
        print(json.dumps({"run_id": state.run_id, "backend": args.backend,
                          "planner": planner.identity["mode"], "checkpoint": str(store.path(state.run_id))}), flush=True)
        state = engine.advance(state.run_id, actor)
        if database:
            assert before == database.rows(), "M1 must not modify application records"
        print(json.dumps({"run_id": state.run_id, "status": state.status, "checks": state.checks,
                          "counters": state.counters.model_dump(), "feedback": state.feedback,
                          "evidence": [{"doc_id": s["doc_id"], "locator": s["locator"], "text": s["text"]} for s in evidence(state)],
                          "drafts": [r.data for r in state.completed.values() if r.step.tool == "prepare_leave_draft"]},
                         ensure_ascii=False, indent=2), flush=True)
        return 0 if state.status in {"completed", "waiting_input"} else 2
