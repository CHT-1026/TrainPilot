"""Natural goals and user edits over the same persistent, owner-bound controller."""
from .natural import NaturalGoalInterpreter
from .schema import Budget
from .verification import evidence
import time


FIELD_LABELS = {"leave_type": "假别", "start_date": "开始日期", "end_date": "结束日期", "reason": "请假原因"}


def present(state):
    rows = evidence(state)
    drafts = [r.data for r in state.completed.values() if r.step.tool == "prepare_leave_draft"]
    summary = {"run_id": state.run_id, "status": state.status, "goal": state.goal.model_dump(),
               "checks": state.checks, "counters": state.counters.model_dump(),
               "input_revision": state.input_revision, "planner": state.provenance.get("planner", {}),
               "goal_interpretation_trace": state.provenance.get("goal_interpretations", []),
               "steps": [{"id": r.step.id, "tool": r.step.tool, "status": "completed"}
                         for r in state.completed.values()],
               "plans": [{"revision": e["revision"], **e["proposal"]}
                         for e in state.events if e["kind"] == "plan_accepted"],
               "tool_results": [{"id": e["step"]["id"], "tool": e["step"]["tool"],
                                  "ok": e["observation"]["ok"], "code": e["observation"]["code"]}
                                 for e in state.events if e["kind"] == "tool_result"],
               "events": [{k: e[k] for k in ("seq", "kind", "revision", "code") if k in e}
                          for e in state.events],
               "draft": drafts[-1].get("pending_action", {}).get("draft") if drafts else None}
    citations = [{"doc_id": r["doc_id"], "locator": r["locator"], "quote": r["text"]} for r in rows]
    if state.status == "completed":
        text = "已按计划完成资料读取" + ("和草稿准备。" if drafts else "。")
    elif state.status == "waiting_input":
        text = (state.feedback.get("question") if state.feedback.get("code") in {"DATE_CONFLICT", "NEEDS_USER_INPUT"}
                else "请补充：" + "、".join(FIELD_LABELS.get(k, k) for k in state.missing_inputs))
    else:
        text = "计划尚未完成，已保留执行记录。" + {
            "budget_exhausted": "本次执行已达到预算上限，请缩小目标后重新开始。",
            "blocked": "当前步骤未通过校验，请调整目标。"}.get(state.status, "")
    if rows:
        text += "\n\n已读取的资料原文：\n" + "\n\n".join(
            f"[{i}] {r['doc_id']} · {r['locator']}\n{r['text'][:1400]}" for i, r in enumerate(rows[:6], 1))
    if drafts:
        text += "\n\n" + drafts[-1]["draft_text"]
    if rows:
        text += "\n\n以上为实际读取的片段；关键词检查通过不代表制度适用性已经核实。"
    return {"planning_run_id": state.run_id, "planning_summary": summary,
            "task_result": text, "citations": citations, "grounded": bool(rows)}


class PlanningConversation:
    def __init__(self, engine, *, interpreter=None, budget=None):
        self.engine = engine
        self.interpreter = interpreter or NaturalGoalInterpreter(engine.planner,max_attempts=2)
        self.budget = budget or Budget()

    def turn(self, message, actor, run_id=None, *, today=None):
        self.engine._check_data_scope()
        state = self.engine.store.load(run_id, actor.user_id) if run_id else None
        started = time.monotonic()
        if state:
            self.engine.check_compatibility(state)
            with self.engine.store.lock(state.run_id):
                state = self.engine.store.load(state.run_id, actor.user_id)
                if (state.counters.goal_calls >= state.budget.max_goal_calls
                        or state.counters.reported_tokens >= state.budget.max_reported_tokens
                        or state.counters.active_seconds >= state.budget.max_active_seconds):
                    raise ValueError("NATURAL_GOAL_BUDGET_EXHAUSTED_START_NEW_SESSION")
                state.counters.goal_calls += 1
                self.engine.store.save(state)
        try:
            decision, used = self.interpreter.interpret(message, state.goal if state else None, today=today)
        except Exception as exc:
            if state:
                with self.engine.store.lock(state.run_id):
                    saved = self.engine.store.load(state.run_id, actor.user_id)
                    saved.counters.active_seconds += time.monotonic() - started
                    saved.counters.reported_tokens += getattr(exc, "reported_tokens", 0)
                    self.engine.store.save(saved)
            raise
        if state and decision.action != "start":
            with self.engine.store.lock(state.run_id):
                state = self.engine.store.load(state.run_id, actor.user_id)
                state.counters.reported_tokens += used
                state.counters.active_seconds += time.monotonic() - started
                self.engine.store.save(state)
        if decision.action == "cancel":
            return {"planning_run_id": "", "planning_summary": {"status": "cancelled"},
                    "task_result": "已停止当前计划，未提交申请。", "citations": [], "grounded": False}
        if decision.action == "unsupported":
            return {"planning_run_id": run_id or "", "planning_summary": {"status": "unsupported"},
                    "task_result": decision.question or "规划目前支持资料读取和本人请假草稿准备。",
                    "citations": [], "grounded": False}
        if decision.action == "start":
            from .contracts import compile_user_goal
            goal,contract_audit=compile_user_goal(decision.goal,message)
            state = self.engine.create(goal, actor, self.budget.model_copy(deep=True))
        elif decision.action == "update":
            state = self.engine.update_inputs(state.run_id, actor, decision.changes,
                                              expected_revision=state.input_revision)
            from .contracts import compile_user_goal
            # Rebind a changed leave type to its policy requirement without treating dates/reason as documents.
            with self.engine.store.lock(state.run_id):
                state=self.engine.store.load(state.run_id,actor.user_id)
                previous=state.provenance.get("compiled_user_contract",{})
                if previous:
                    old_policy=previous.get("compiled_evidence_requirements",[[""]])[0]
                    state.goal.evidence_requirements=[g for g in state.goal.evidence_requirements if g!=old_policy] or [[state.goal.inputs.leave_type or "请假"]]
                state.goal,contract_audit=compile_user_goal(state.goal,message)
                state.missing_inputs=state.goal.missing_inputs()
                state.status="waiting_input" if state.missing_inputs else "ready"
                state.provenance["compiled_user_contract"]=contract_audit
                self.engine.store.save(state)
        # New goals get their own budget. Updates and continuations retain the existing counters.
        if decision.action == "start":
            with self.engine.store.lock(state.run_id):
                state = self.engine.store.load(state.run_id, actor.user_id)
                state.counters.reported_tokens += used
                state.counters.active_seconds += time.monotonic() - started
                state.counters.goal_calls = 1
                state.provenance["natural_goal_policy"]={"max_attempts":getattr(self.interpreter,"max_attempts",1)}
                state.provenance["goal_interpretations"]=[getattr(self.interpreter,"last_trace",[])]
                if contract_audit:state.provenance["compiled_user_contract"]=contract_audit
                self.engine.store.save(state)
        elif hasattr(self.interpreter,"last_trace"):
            with self.engine.store.lock(state.run_id):
                state=self.engine.store.load(state.run_id,actor.user_id)
                state.provenance.setdefault("goal_interpretations",[]).append(self.interpreter.last_trace)
                self.engine.store.save(state)
        state = self.engine.advance(state.run_id, actor)
        return present(state)

